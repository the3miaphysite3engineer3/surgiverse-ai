# Trainable options on 2×T4 / 12 GB Ada — and the non-training levers

_Last measured: 2026-10-29. Baseline: v5 = 0.620 strict on the 50Q sample
(0.600 judge, 0.720 lenient). Every delta below is an ESTIMATE unless it is
explicitly marked MEASURED._

## 1. Hardware reality

| Machine | Measured / known | Consequence |
|---|---|---|
| Kaggle GPU | 2 × Tesla T4, 15 GB each (16 GB spec), **sm_75, no bf16** | fp16 + GradScaler, or fp32. Plain DDP — T4 pairs usually have no P2P. 12 h session cap (9 h on some accounts). |
| Local | **RTX 4000 Ada Generation _Laptop_ GPU, 12,282 MiB, sm_89** (measured with `nvidia-smi`) | bf16 works. Laptop TGP ≈ 60–80 W and 192 GB/s bandwidth, so it is *slower per step* than a T4 (320 GB/s) for 4-bit QLoRA, which is dequant-bound. Prototype locally, train for real on Kaggle. |

Practical rule that follows from the above:

- **≤ 3 B params** → comfortably trainable on either machine.
- **7 B with QLoRA (4-bit)** → fits both, ~1 image at 1024 px + ~2 k tokens.
- **7 B full fine-tune** → does not fit either machine. Not an option.
- **13 B+** → does not fit. Would need a rented A100/H100.

## 2. What the data can actually supervise

This constrains the option list more than the hardware does.

| Label source | Size | Labels | Boxes? |
|---|---|---|---|
| SSG-QA train split | 953,239 QA / 26,223 frames / 48 VIDs | `<question, answer>` in text | no |
| CholecT45 `instrument/`, `target/`, `verb/` per frame | 45 videos, 40 train / 5 test (79, 80, 51, 6, 1) | multi-label **presence** per frame | **no** |
| CholecTriplet2021 / Endoscapes | ~15 k frames instrument, ~2.2 k target | `<instrument, verb, target>` + **boxes** | **yes**, but on request / separate licence |
| Local SoM cache (`benchmarks/som/`) | 49 frames, VID79/80 only | detector boxes + `avg_rgb` | eval only |

Two consequences:

1. **A presence classifier is trainable today, for free.** No boxes needed.
2. **A real detector is not** — CholecT45 has no boxes. Training YOLO on this
   data requires obtaining CholecTriplet2021/Endoscapes first (request form,
   licence check). Do not plan around it until the data is in hand.

Also: VID79/80 are the official CholecT45 **test** videos. Any training run must
exclude them, or the whole benchmark becomes worthless.

## 3. Trainable options

### A1 — QLoRA on Qwen2.5-VL-7B (the endgame)

| | |
|---|---|
| Trains | ~40 M LoRA params (attn q/k/v/o + MLP), base frozen in NF4 |
| VRAM | 4.6 GB weights + ~0.6 GB optimiser + ~3–4 GB activations (grad ckpt, 1 img @1024 px, 2 k tok) ≈ **9–11 GB** |
| Batch | 1 + grad-accum 16 on 12 GB Ada; 2 on a T4 |
| Speed | ≈ 2.5 s/it per T4 (batch 1); ≈ 3.5–4 s/it on the laptop Ada |
| Time | 20 k samples, 1 epoch, 2×T4 ≈ **7 h**; 40 k ≈ 12 h (one session, checkpoint resume) |
| Expected | **0.70–0.80** strict (estimate) |
| Risk | Overfits template phrasing; answer distribution is 6 colours / 7 tools / 15 anatomies, so 20 k samples may suffice and 200 k may not help. Evaluate on VID79/80 only. |

### A2 — LoRA on a 2–3 B VLM (cheapest real fine-tune)

Qwen2.5-VL-3B, InternVL-2.5-2B, PaliGemma-2-3B, SmolVLM2-2.2B.

| | |
|---|---|
| VRAM | 6 GB bf16 base + ~3 GB ≈ **9 GB** at batch 1–2 |
| Time | 20 k samples ≈ **2–3 h** on 2×T4; full 100 k subset in one session |
| Expected | **0.68–0.75** strict (estimate) |
| Why do it | It is the cheapest way to prove the fine-tuning branch works before spending 7 B-scale GPU hours, and it is the only VLM option that fits a *laptop* for iteration. |

### A3 — Train the eyes: multi-label frame recogniser (no VLM fine-tune)

A ConvNeXt-T / ViT-S/16 trained on CholecT45 **presence** labels — 7 instruments
+ 15 targets + 10 verbs, 40 train videos, ~86 k frames.

| | |
|---|---|
| Trains | 22–28 M params, full supervision (BCE, multi-label) |
| VRAM | batch 32 @ 256–320 px fp16 ≈ **5–6 GB** |
| Time | **1–2 h for 20 epochs** on one T4 — by far the best GPU-hour ratio here |
| Expected | instrument mAP ≈ 0.90, target ≈ 0.80 (published CholecT45 numbers; verify on the 5 test VIDs, excluding 79/80 from training) |
| Baseline it replaces | Surgical SAM anatomy box AP: liver **0.270**, gallbladder **0.074** |
| Score impact | **+2–5 rows** (0.66–0.72), via deterministic presence votes for `anatomy`, `tool`, `bool` |
| Honest limit | Presence only, no boxes. It fixes *what is in the frame*, not *where*. It cannot fix colour, count or relation questions by itself. |
| Why it is attractive | The VLMs stay frozen — the paper keeps a clean "general VLM + trained perception module" story, and the classifier gets its own accuracy table. |

### A4 — Real detector with boxes (biggest structural lever, data-blocked)

YOLOv8s/m @ 640 px on CholecTriplet2021 boxes (~15 k frames, instrument; ~2.2 k,
target).

| | |
|---|---|
| VRAM | batch 16 @ 640 ≈ **7–8 GB** |
| Time | ~8–9 min/epoch → 100 epochs ≈ **14 h**, i.e. 2 Kaggle sessions with resume |
| Expected | instrument mAP@50 ≈ 0.85–0.92; anatomy far better than SAM's 0.27/0.07 |
| Score impact | **+4–8 rows** (0.70–0.78), estimate |
| Why it beats the old oracle ceiling | The 0.48 "oracle" experiment swapped in gold *labels* but kept SAM's bad *boxes*. A detector improves the geometry itself → better crops, better relation resolution, better colour reads, better counts. The 0.48 figure therefore *understates* this route; it is not a cap. |
| Blocker | Boxes are not in CholecT45. Get the annotations and check the licence before promising this. |

### A5 — Relation head over the SoM graph

Small transformer/GNN over object tokens (box geometry + frozen ROI features)
trained on SSG-QA relation QAs (`left of`, `below`, `within`, `inside`).

| | |
|---|---|
| VRAM | < 2 GB, trains in minutes |
| Prep | Run Surgical SAM over ~5 k **train** frames to build SoM metadata (≈1 h on the laptop Ada); the same pass also feeds A6 |
| Expected | **+1–3 rows**, concentrated in `anatomy` / `other` |

### A6 — Colour calibrator (measured: the naive version fails)

Colour is 12/50 of the sample and v5 gets 7/12. The obvious move is "read the
detector's `avg_rgb` and map to the colour vocabulary". **MEASURED — it does not
work as-is.** On the 12 colour rows:

```
False gold=white   final=red     rgb=[133,102,108]  h=348 s=0.23 v=0.52
True  gold=white   final=white   rgb=[159,111,112]  h=359 s=0.30 v=0.62
True  gold=red     final=red     rgb=[107, 81, 78]  h=  6 s=0.27 v=0.42
False gold=silver  final=yellow  rgb=[148,127,113]  h= 24 s=0.24 v=0.58
True  gold=yellow  final=yellow  rgb=[168,103, 82]  h= 15 s=0.51 v=0.66
False gold=brown   final=darkred rgb=[144,122, 98]  h= 31 s=0.32 v=0.56
```

White, silver, red and brown all land in the same desaturated warm cluster:
mask-bleed plus endoscope white balance destroys the separation. And 6 of the 12
rows have no name-matched object at all — they are relation questions whose
referent must be resolved geometrically first.

So colour needs a *trained* calibrator over better features, not a lookup table:

- feature: **median Lab/HSV of the mask core** (erode the mask by ~30 %), not the bbox average
- plus grey-world / percentile white balance before conversion
- fit on train frames: 6 train VIDs already give **26,569 colour QAs over 3,666 frames** (measured); the vocabulary is only `red, white, brown, silver, yellow, blue` (6 classes)
- resolve the referent with `spatial_graph.py` first, then read pixels in that box

Expected **+1–3 rows**; prep cost is one SAM pass (shared with A5) plus seconds
of fitting. Do not budget more than that without a measurement.

### A7 — Answer selector (stacking)

Learn to pick the correct vote from pipeline features (`qtype`, per-source
agreement, detector confidence, bank similarity, template entropy).

Trainable in minutes — but the training set has to be *generated* by running the
full pipeline on train rows: ~2 k rows × ~7 calls ≈ 14 k API calls, ~5–6 h and
real spend. Expected **+1–2 rows**. Low ROI; only worth it once everything else
is frozen.

### A8 — Distillation from gpt-6-luna (deployment, not accuracy)

Label ~100 k train frames with the current best voter, fine-tune a 3 B VLM on
those labels. Ceiling is the teacher (≈0.62–0.65). Buys **cost, latency,
offline reproducibility** — not score. Useful for the webapp, useless for the
benchmark table.

## 4. Non-fine-tuning levers (no GPU required)

All are pipeline changes to `eval_visual_ssgqa_v5.py`. Each needs a paired run to
verify; at n=50 the noise floor is ~±10 rows, so these only become measurable at
500Q (~13 h per run).

| # | Lever | Attacks | Est. |
|---|---|---|---|
| 1 | **500Q verification of v5 first** | nothing — it is the gate | 0 (gives the CI) |
| 2 | Multi-scale temporal: t±4 **and** t±16, plus a frame-difference overlay | occlusion beyond ±8, motion | +1–3 |
| 3 | Native-res 1280 crops, no downscale | thin clipper / hook shafts | +1–2 |
| 4 | Precision-first list answers (intersect answer set with detector ∩ template prior) | strict scoring is token-subset: extra structures silently fail a row | +1–3 |
| 5 | Self-consistency: 10 samples @ T=0.9, majority | `count`, `color` noise | +1–3 |
| 6 | 8-voter ensemble (+ 8 b model, + luna variant) | tie-breaking | +1–2 |
| 7 | Two-pass perception: second call zoomed on the objects pass 1 marked low-confidence | `anatomy`, relations | +1–2 |
| 8 | Question paraphrase voting (3 rewordings, majority) | wording sensitivity | +1–2 |
| 9 | Mask-core colour + white balance (the A6 feature, no fitting) | `color` | +1–2 |
| 10 | Geometric referent resolution before every `color`/`count` question | 6 of 12 colour rows had no matched object | +1–2 |

Stacked: plausibly **0.62 → 0.66–0.70**. Combined with A3, **0.68–0.74**.

**TESTED at 50Q (2026-11-03, all 9 stacked as v6): strict 0.620 — identical to
v5, paired +1/−1.** Judge 0.600→0.620, lenient 0.720→0.780. The stack churns
24% of answers (12/50) with net-zero strict effect: the per-lever estimates
above were optimistic, and at n=50 each is unverifiable anyway. Cost is ~2×
v5 per row (11.7 votes + self-consistency/two-pass/paraphrase calls).
Fire rates were healthy (temporal 50/50, paraphrase 50/50, selfcons 21/21,
two-pass 16, colour cores 8, geo referent 19; empty finals 5% after the
reduced-payload fallback). The single anatomy loss was a SAM mislabel
(`omentum` in the top-mid cell, gold `liver`) that all 11 voters repeated —
prompt levers cannot fix a wrong mask; that needs A3/A4.

**TESTED at 100Q (2026-11-03, v5 on the v4-100Q question set): strict 0.510 =
v4's 0.510, paired +7/−7; judge 0.510 (v4 0.530), lenient 0.710 (v4 0.740).**
This closes the question: the entire non-training lever programme (v5's six
levers, v6's nine) is **measured at zero absolute effect** — the 50Q gains were
sample ease plus ±3 run variance. The §4 estimates above are all refuted as a
stack; do not invest further in prompt-side levers. §5's recommendation is
revised: skip straight to **A3 (trained presence classifier)**, then 500Q on
whatever config results — one 500Q run, on the final config, not before.

## 5. Recommended sequence

1. **500Q v5** — 13 h, no GPU. Without it every number below is unverifiable.
2. **A3 (eyes classifier)** in parallel on Kaggle — 1–2 h GPU, no API cost,
   freezes the VLM story, and gives a defensible trained-component table.
3. **A2 (3B LoRA)** — 2–3 h GPU. Proves the fine-tuning branch for cheap.
4. **A1 (7B QLoRA)** — 7–12 h GPU. The headline number.
5. **A4 (detector)** only after the box annotations are actually in hand.
6. A5/A6 as a single prep pass (one SAM sweep over 5 k train frames) feeding both.

## 6. What is measured vs estimated

- MEASURED: v5 = 0.620 / 0.600 / 0.720 at 50Q; local GPU is a 12,282 MiB laptop
  Ada (sm_89); Surgical SAM anatomy AP 0.27/0.07; 26,569 colour QAs over 3,666
  frames in 6 train VIDs; colour vocabulary is 6 classes; `avg_rgb` does not
  separate white/silver/red/brown.
- ESTIMATED (do not put in a paper): every score delta in §3 and §4, all VRAM
  and wall-clock figures, and the claim that a detector beats the 0.48 oracle.
