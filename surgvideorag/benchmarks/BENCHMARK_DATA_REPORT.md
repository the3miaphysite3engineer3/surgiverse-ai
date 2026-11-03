# Benchmark Data Report: DB Inventory, Dataset Relations, Leakage & Evaluation Results

**Date:** 2026-10-21 (last full re-measure)  
**Scope:** SurgVideoRAG benchmark readiness - what data exists, what is provably
leak-free, what the retrieval stack actually does, and what the system scores
today on the primary visual benchmark.  
**Method:** every count below is a live query against Supabase or a local file
scan, re-measured on 2026-10-21. Nothing here is estimated. Where a number comes
from a previous session it is labelled with the date it was measured.

---

## 1. Executive summary

| Question | Answer |
|---|---|
| How much data is in the retrieval DB? | 5,215 clip rows / 203 videos / 5 corpora (measured 2026-10-21) |
| How much of it is benchmark-grade? | 252 rows (43 train VIDs) with SurgMotion-ViT-L vectors, vision captions and SSG-QA keyframes |
| Is the visual benchmark leakage-free? | Yes for the `cholect45-ssgqa` bank: 0 rows for VID79/80. The legacy `cholec80` corpus holds 81 VID79/80 rows and must be excluded from eval retrieval |
| What is the primary benchmark? | SSG-QA frame QA on held-out CholecT45 test videos VID79/VID80 (48,888 usable QAs over 1,266 frames) |
| Current system score | strict exact-match **0.510** [0.410-0.610], semantic judge **0.530**, lenient **0.740** [0.650-0.820] (100Q) |
| What moved the score | closed answer ontology + 6-vote ensemble (0.32 -> 0.42) + Set-of-Mark detector masks (0.42 -> 0.52) |
| What is still broken | anatomy questions: 7/24 strict at 100Q. Detector anatomy AP is low (liver 0.27, gallbladder 0.07) and the oracle test caps presence-perfect perception at 0.480 strict |
| Route to 0.8+ | supervised fine-tuning on the 953k-pair SSG-QA train split (NVIDIA `Qwen2.5-VL-7B-Surg-CholecT50` as the surgical base). No prompting-only lever gets past ~0.55 strict |

---

## 2. Retrieval DB inventory (`embeddings` table)

Measured 2026-10-21 by paginated Supabase REST reads (1000 rows/page).

| Corpus | Rows | Videos | Rows/vid | caption_detailed | SSG-QA keyframes | VID79/80 rows | Embeddings |
|---|---|---|---|---|---|---|---|
| cholec80 | 2,914 | 80 | 36.4 | 1 | 24,250 | **81** | 2,914 |
| m2cai16-workflow | 1,457 | 41 | 35.5 | 146 | 0 | 0 | 1,457 |
| cholect50 | 367 | 13 | 28.2 | 314 | 0 | 0 | 367 |
| ent-youtube | 225 | 37 | 6.1 | 225 | 0 | 0 | 225 |
| **cholect45-ssgqa** | **252** | **43** | 5.9 | 249 | 1,538 | **0** | 252 |
| **TOTAL** | **5,215** | **203** | 25.7 | 935 | 25,788 | **81** | 5,215 |

### 2.1 The benchmark-grade corpus (`cholect45-ssgqa`)

Built by `surgvideorag/scripts/ingest_cholect45_ssgqa.py` specifically for the
visual benchmark. Every row carries all four layers the webapp needs:

| Field | Content |
|---|---|
| `embedding` | SurgMotion-ViT-L, 1024-d, L2-normalised, computed locally on CUDA |
| `caption` / `caption_detailed` | glm-5.3-flash vision description of the clip (mean 379 chars in `caption_detailed`) |
| `ssgqa_keyframes` | 1,538 linked SSG-QA keyframes total, each with the gold QA string of the corresponding train frame |
| `start_s` / `end_s` | uniform 2.6 s clips (frame windows), 4-8 clips per video, 10.8 min of video total |

Train videos (43, all non-eval): VID01, VID02_clean, VID04, VID05, VID06, VID08,
VID10, VID12, VID13, VID14, VID15, VID18, VID22_clean, VID23, VID25, VID26, VID27,
VID29, VID31, VID32, VID35, VID36, VID40, VID42, VID43_clean, VID47, VID48, VID49,
VID50, VID51, VID52, VID56, VID57, VID60_clean, VID62, VID65, VID66, VID68, VID70,
VID73, VID74_clean, VID75, VID78.

**Leakage status: clean.** 0 rows for VID79/VID80 (verified by live query).
Junk-frame filter (middle-frame brightness < 12/255) removed 5 unusable clips
during ingest; 3 rows currently lack `caption_detailed` (captions failed on
3 clips) and are excluded from any caption-dependent claim.

### 2.2 Caption rewrite status (SovereignEG)

The `caption_detailed` field doubles as the rewrite target: it holds the
long-form, transcript-grounded description that the webapp injects into RAG
context. Rewrite was done with `deepseek-v4-flash-0731` via the SovereignEG
API (`surgvideorag/scripts/caption_rewrite_sovereigneg*.py`).

| Corpus | Rewritten | Remaining |
|---|---|---|
| ent-youtube | 225 / 225 (100%) | 0 |
| cholect50 | 314 / 367 | 53 |
| m2cai16-workflow | 146 / 1,457 | 1,311 |
| cholec80 | 1 / 2,914 | 2,913 |
| cholect45-ssgqa | 249 / 252 (vision captions) | 3 |
| **Total outstanding** | | **4,277 rows** |

---

## 3. Dataset relationships (verified against upstream READMEs)

| Dataset | Content | Relation to our data |
|---|---|---|
| **Cholec80** (Twinanda et al. 2016) | 80 laparoscopic cholecystectomy videos, 25 fps, tool-presence and phase annotations | Source of every frame used here |
| **CholecT45** (Nwoye & Padoy, MedIA 2022) | 45-video subset of Cholec80 with `<instrument, verb, target>` triplet labels; 40 train / 5 test split | Frame source for the benchmark (`CholecT45.zip` from `s3.unistra.fr/camma_public`) and the annotation source for the oracle test in section 7 |
| **SSG-QA / SSG-VQA** (Yuan et al., IPCAI 2024) | ~960k QA pairs over CholecT45 frames, from spatial, counting, action and object-relation templates | **The primary visual benchmark.** Locally we hold 26,223 frame files / 953,239 QA pairs over 48 train video dirs, and 48,888 usable eval QAs over 1,266 frames in VID79/80 |
| **Cholec80-VQA** (prior work) | separate ~43k-question set built directly on Cholec80 | Overlaps our frames; usable as a second benchmark, not yet ingested |
| **SurgCoT** (`wanggui/SurgCoT` on HF) | 19,797 cholecystectomy QA pairs (text-only) | Implemented as a text-only RAG pilot - see section 6.1, **non-discriminative** |
| **REAL-Colon-VQA** (via `madratak/SurgViVQA`) | 5,200 in-template + 5,200 out-template QAs over 6 colonoscopies | Different organ, fully absent from the DB - the cleanest OOD test we have (section 6.2) |
| **CholeVidQA-32K** | 32k curated VQA pairs from Cholec80 frames | **Not available** - upstream (CAMMA-public/SurgTEMP) has the checkboxes unset; the dataset is unreleased |
| **PitVQA / Kvasir-VQA / Endoscapes** | broader GI/ophthalmic VQA | Not downloaded yet |

### 3.1 The eval pool is small-answer and template-generated

Top gold answers in the VID79+VID80 pool (48,888 QAs, 160 distinct answers):

| gold | count | | gold | count |
|---|---|---|---|---|
| 0 | 4,550 | | anatomy | 2,688 |
| 1 | 3,948 | | red | 2,620 |
| False | 2,885 | | instrument | 2,592 |
| True | 2,729 | | white | 2,463 |

Consequences that shaped every design decision in section 5:
- the answer space is a **closed vocabulary** (counts, booleans, class labels,
  8 colours, instrument and anatomy names) - so a wrong *format* is a real and
  avoidable loss, and so the grader can be strict;
- questions are **template-generated** (one phrasing per relation type), so the
  train split can be mined for per-template answer distributions (section 7.2);
- the dominant golds (`0`, `1`, `True`, `False`) are exactly where perception
  ambiguity is worst, which is why lenient > strict by 23 points.

---

## 4. Leakage analysis

### 4.1 The one leak: `cholec80` corpus contains 81 eval-video rows

`cholec80` holds 2,914 rows over all 80 videos, and **81 of them come from
VID79/VID80** - the exact videos used for evaluation. Any retrieval or caption
path that touches the `cholec80` corpus can see the answer neighbourhood of a
test frame. Two mitigations are in place:

1. **Evaluation retrieval is hard-scoped** to `corpus = 'cholect45-ssgqa'`
   (0 eval rows) - enforced in `eval_visual_ssgqa*.py` and verified above.
2. The legacy `cholec80` corpus was left untouched so the webapp keeps serving
   its historical moments; a production deployment of the *benchmark* harness
   must keep the corpus filter.

### 4.2 Other covariate checks

| Check | Result |
|---|---|
| Eval frames in any corpus with SSG-QA keyframes | 0 (only `cholect45-ssgqa` carries keyframes, and it excludes VID79/80) |
| Eval videos in the NVIDIA surgical model's training data | No - `Qwen2.5-VL-7B-Surg-CholecT50` was fine-tuned on CholecT50 (VID01-50) |
| Train/eval video overlap in the bank | None by construction (43 train VIDs vs VID79/80) |
| Frame-level overlap | Eval frames are read directly from the CholecT45 zip; bank frames come from disjoint VIDs |
| Template mining leakage | Mined from the 48 **train** dirs only; VID79/80 excluded from mining |

---

## 5. The visual benchmark: protocol

### 5.1 Question sampling

- Pool: all usable QAs of VID79 + VID80 = 48,888 over 1,266 unique frames.
- Usable = question length > 8 chars, non-empty answer, answer <= 120 chars,
  answer != NA (loader: `load_qas` in the eval scripts).
- Sampling: `random.Random(seed).sample(pool, n)`. Seeds used: 7 (50Q and 100Q
  runs - note these are *different* samples, since `sample` with a different `k`
  is not a superset).
- Frame cache: 1,881 (VID79) + 1,132 (VID80) PNGs on disk, so reruns never
  re-download; frames are pulled from `CholecT45.zip` with `remotezip`.

### 5.2 Pipeline (v4, the current best)

```
question frame (1920x1080 PNG, cached)
  |-> SurgMotion-ViT-L on CUDA -> 1024-d vector
  |-> exact local cosine over the 252-clip bank   (server HNSW under-returns)
  |-> hybrid rerank: visual top-20 -> question-token overlap on captions+keyframes -> top-5
  |-> Set-of-Mark: surgical SAM 3.1 masks drawn on the frame, numbered 1..N
  |-> spatial graph: relation chains resolved against mask geometry (strict)
  |-> IMAGE 2: directed native-resolution crop of the referenced object/region
  |-> perception call (gpt-6-luna): structured JSON of visible objects
  |-> 6 answer votes: gpt-6-luna x3 + qwen3-vl-235b-a22b-instruct x3
  |     + deterministic votes: detector (tool), graph (tool/anatomy), region
  |       (spatial), enumeration (count), bank k-NN (tools/anatomy/actions)
  |-> majority vote over normalised answers, tie-break luna > detector >
  |   graph/region > 235b > enumeration > bank
  |-> grade: strict exact-match, semantic judge, template-top8 (lenient)
```

### 5.3 Grading (three metrics, deliberately separated)

| Metric | Definition | Why |
|---|---|---|
| **strict exact** | gold tokens subset of FINAL tokens, after boolean/number canonicalisation (`Yes`->`true`, `One`->`1`) | Conservative; the number you must not inflate |
| **semantic judge** | `deepseek-v4-flash-0731` grades semantic correctness with synonym tolerance (silver~gray/metallic, brown~reddish-brown), no grounding requirement | Separates *correctness* from *provenance* (the old strict judge conflated them and penalised correct answers for missing citations) |
| **lenient union** | strict OR judge OR "FINAL is in the top-8 train answers for this question template" | Upper bound / benchmark-style soft accuracy; can credit a lucky common answer, so it is never the headline |

### 5.4 Retrieval observations

- Scaling the bank from 62 to 252 clips (4x) raised top-1 cosine from **0.673 to
  0.773** but left accuracy flat - the bottleneck is not retrieval.
- The server-side HNSW index (`embeddings_vec_hnsw`) under-returns (k=100 -> 4
  rows on the new corpus), so the harness computes exact cosine locally. The
  production webapp still needs `REINDEX INDEX embeddings_vec_hnsw;` (manual
  step in the Supabase SQL editor).
- The bank k-NN classifier votes with **real train-split gold labels** parsed
  from `ssgqa_keyframes` ("Which tools are present? grasper, hook, clipper"),
  which is why it is a classifier and not just text context.

---

## 6. Text-only benchmark results

### 6.1 SurgCoT - non-discriminative (do not use as a headline)

19,797 QAs loaded (1,201 cholecystectomy-related). A 50Q pilot scored
**1.000 for both the RAG arm and the no-retrieval control** - the questions are
answerable from the model's parametric knowledge, so the benchmark cannot
separate a working RAG system from a closed-book model. Kept as a
non-discrimination check, not as evidence.

### 6.2 REAL-Colon-VQA - correct abstention on out-of-domain data

5,200 in-template + 5,200 out-template QAs (20 question types) pulled locally;
the 6 source colonoscopies (Figshare) are **not yet downloaded**, so the pilot
was text-only.

| Arm | Result |
|---|---|
| SurgVideoRAG (retrieval + augmentation) | abstained on **50/50** OOD questions |
| Closed-book control | hallucinated on **45/50** |

This is the cleanest OOD evidence we have: the system declines when the
retrieval bank has nothing relevant, instead of confabulating. The video
download is the remaining work item for a full run.

---

## 7. Visual benchmark results

### 7.1 Architecture progression (same 50Q sample, seed 7)

| Version | Pipeline change | strict | judge | lenient |
|---|---|---|---|---|
| v1 | gpt-6-luna, question asked directly on the frame | 0.320 | 0.380 | 0.440 |
| v2 | + grid overlay, structured perception, closed-vocab FINAL, 6-vote ensemble, bank k-NN, action verbs | 0.420 | 0.480 | 0.660 |
| v3 | + Set-of-Mark (Surgical SAM 3.1 numbered masks), detector vote, region vote | **0.520** | 0.540 | 0.660 |
| v4 | + strict spatial graph, directed native-resolution crops, graph vote | 0.500 | 0.540 | 0.660 |
| v5 | + temporal t±8 frames, 1536px main, CLAHE (raw pixels for colour), template exemplars, verify pass, reasoning boost, deterministic bool presence | **0.620** | 0.600 | 0.720 |
| v6 | + 9 non-fine-tuning levers: multi-scale temporal t±4/t±16 + motion map, 1280px crops, precision-first lists, 9-voter ensemble (+glm-5.3-flash, +minimax-m3, 4th 235b), self-consistency (count/colour), two-pass perception, paraphrase voting, colour core crops, geometric referent | **0.620** | 0.620 | 0.780 |
| **v5 scaled** | **100** | **0.510** [0.413-0.606] | **0.510** | **0.710** |
| v4 scaled | 100 | 0.510 [0.410-0.610] | 0.530 | 0.740 [0.650-0.820] |

**THE 100Q CORRECTION (2026-11-03).** v5 run on the identical 100 questions as
the v4-100Q baseline (verified 100/100 overlap) scores **exactly the same**:
strict 0.510 = 0.510, paired +7/−7, and slightly *behind* on judge (0.510 vs
0.530) and lenient (0.710 vs 0.740). The 50Q evolution table above is a valid
*relative* comparison — every version ran on the same fixed 50-question sample
— but the sample is easier than average and single runs swing ±3 rows (the
50Q-sample rows re-scored 28/50 inside the 100Q run vs 31/50 in the dedicated
run). The publishable number is **0.51 [0.41, 0.61] at n=100, and v4 = v5 = v6
within noise**. Prompt-side levers improved robustness and diagnostics but did
not move absolute accuracy. The one mechanism with measured headroom is the
trained-perception tier (A3/A4 in `docs/TRAINING_OPTIONS.md`): the SAM
mislabel row (11/11 voters repeating a wrong `omentum` label) and the
silver/white lightness cluster are both detector failures no prompt can fix.

### 7.2 Scaled run (100Q, v4 pipeline, seed 7)

| Metric | Score | 95% CI (with-replacement bootstrap, 4000 resamples) |
|---|---|---|
| **strict exact-match** | **51/100 = 0.510** | [0.410, 0.610] |
| semantic judge | 53/100 = 0.530 | [0.430, 0.630] |
| lenient union | 74/100 = 0.740 | [0.650, 0.820] |

Per-question-type at 100Q:

| type | n | strict | judge | lenient |
|---|---|---|---|---|
| class | 5 | 5 | 5 | 5 |
| count | 23 | 16 | 16 | 18 |
| color | 20 | 10 | 10 | 13 |
| bool | 8 | 4 | 4 | 8 |
| action | 6 | 3 | 3 | 6 |
| tool | 7 | 3 | 3 | 5 |
| other | 7 | 3 | 5 | 5 |
| **anatomy** | **24** | **7** | 7 | 14 |

**Reading the table.** v3-50Q (0.520), v4-50Q (0.500) and v4-100Q (0.510) all
sit inside the 100Q confidence interval, so the v3-vs-v4 gap is sampling noise,
not an architectural effect. The durable gains came from the *combination*
(ontology constraints + ensemble + detector masks + directed crops), and the
anatomy bucket - 24% of the sample - is the single structural deficit.

### 7.3 Oracle: how much is left if perception were perfect?

`CholecT45.zip` ships per-frame `instrument/` and `target/` annotations for the
eval videos. The column order was recovered empirically from train golds
(agreement scoring over VID01/06/51):

- instruments: `specimenbag, grasper, bipolar, hook, scissors, clipper, irrigator`
- targets (frequent classes): `gallbladder, cystic_plate, cystic_duct, liver, gut, abdominal_wall_cavity, omentum`

Feeding the gold annotation context to the answer step fixes only **3** of the
21 v3 failures: counterfactual strict = **24/50 = 0.480**. Two conclusions:
1. a detector or annotation oracle on this question mix caps out near 0.48
   strict - most residual failures are colour, count and relation questions
   that presence annotations cannot answer;
2. the NVIDIA surgical model as an extra voter is worth roughly +2-3 rows, not
   +15, so it is not the route to 0.8.

### 7.4 Template mining (train split only)

- 953,239 train QAs -> **249,833** distinct templates after entity masking
  (tools, anatomy, colours, verbs, regions, numbers).
- Coverage of the 50Q eval sample: **32/50** questions have >= 10 train siblings.
- Template-prior baseline (always answer the template's most common train
  answer): **0.300** - *below* the v2 ensemble (0.420), i.e. the VLMs genuinely
  perceive and are not just replaying priors.
- Using template answer sets as a lenient grader: 0.440 (50Q).
- Union of strict + judge + template-top8: 0.660 (50Q) / 0.740 (100Q).

### 7.5 Set-of-Mark generation details

- Model: `mehmetkeremturkcan/SAM3-Joint-Surgical` (Surgical SAM 3.1, AIDL Lab
  Columbia) - text-prompted, one vocabulary across CholecInstanceSeg,
  CholecSeg8k, Dresden Surgical Anatomy and Endoscapes.
- Prompts used (13): grasper, hook, clipper, irrigator, bipolar, scissors,
  specimen bag, liver, gallbladder, cystic plate, abdominal wall,
  gastrointestinal tract, fat.
- Published per-concept box AP: grasper 0.797, hook 0.901, irrigator 0.934,
  clipper 0.935, bipolar 0.878, scissors 0.729 (instrument macro 0.842);
  anatomy is weak: liver 0.270, gallbladder 0.074.
- 49 frames rendered (33 VID79 + 16 VID80) with 1-8 objects each, mask fills in
  distinct colours, numbered chips at bbox corners, and JSON metadata
  (id, concept, canonical name, score, bbox, centroid, area fraction, mean RGB).
- **Lesson learned:** the coloured mask fills distort perceived colour, so
  colour questions must run on the clean frame (with the object list given as
  text). With overlays the colour bucket fell 6/12 -> 2/12; with the clean
  frame it recovered to 7/12.

---

## 8. Model capability map (verified live on SovereignEG)

Base URL `https://backend.sovereigneg.com/v1`, OpenAI-compatible. All
behaviours below were observed during the benchmark runs, not read from docs.

| Model | Images | Text | Quirks that matter |
|---|---|---|---|
| `gpt-6-luna` | yes | yes | Requires `max_completion_tokens` (rejects `max_tokens`); rejects any `temperature`; hidden reasoning consumes the budget, so the floor is 2000 tokens or the visible answer comes back empty. Never empty in 100/100 benchmark calls |
| `qwen3-vl-235b-a22b-instruct` | yes | yes | Accepts temperature 0.2-0.7; slower; good with multiple images |
| `qwen3-vl-8b-instruct` | yes | yes | Works; weaker (0.22 strict on the v1 arm) |
| `deepseek-v4-flash-0731` | **no** (400) | yes | Zero empties; used as the answerer and as the judge |
| `claude-haiku-5.5` | yes (unreliable) | yes | Rejects `temperature` (400 "deprecated"); mass empty outputs mid-session (43/50 in one rerun) - abandoned |
| `glm-5.3-flash` | yes | yes | ~28-33% empty on short answers; fine for long descriptions (used for the bank captions) |
| `qwen3.8-flash` | route-dependent | yes | Worked once (0.36 vqa) then the route flipped to text-only ("does not accept image", 400) |
| `minimax-m3` | single image only | yes | Broke on 3-image prompts (33/50 empty) |
| `mimo-v2.6-flash` | - | hangs | Unusable |

**Operational note:** the backend can fail over between providers mid-day, so a
model's capability can change between runs. Every reported number therefore
records the model id and the date.

---

## 9. System integration status

| Component | State |
|---|---|
| Caption rewrite via SovereignEG | 935 rows have `caption_detailed`; 4,277 rows outstanding (section 2.2). ENT corpus complete (225/225) with a transcript-grounded prompt |
| Kaggle notebook | `georgtawadrous/surgvideorag-caption-rewrite-supabase` (GPU disabled, id fixed from the stale `georgejoseph2003/...` slug) |
| Webapp RAG augmentation | `web/src/pages/Validate.jsx`: context built from `caption_detailed` (fallback `caption`, 300 chars), moment search matches `caption_detailed`, result cards render `caption_detailed`. Deployed to production (Vercel) |
| Supabase HNSW index | **needs manual `REINDEX INDEX embeddings_vec_hnsw;`** - the harness bypasses it with exact local cosine |
| Retrieval RPC | `match_clips_by_vector` exists but under-returns; `match_clips_by_id` for moment lookup |

---

## 10. What counts as "new" for benchmarking

- **New frames, same procedures**: VID79/VID80 question frames - absent from the
  benchmark-grade bank (0 rows). Carries the `cholec80`-corpus asterisk above
  (81 legacy rows exist and must be filtered).
- **Truly new dataset**: REAL-Colon-VQA - 6 colonoscopies, different organ,
  fully absent from the DB, annotations already pulled. Video download pending.
- **Not yet in hand**: CholeVidQA-32K (upstream unreleased), PitVQA, Kvasir-VQA,
  Endoscapes, Cholec80-VQA (overlapping, not ingested).

---

## 11. Reproducibility

| Artefact | Path |
|---|---|
| Visual benchmark harness (v1 -> v5) | `surgvideorag/benchmarks/eval_visual_ssgqa.py`, `eval_visual_ssgqa_v2.py`, `eval_visual_ssgqa_v3.py`, `eval_visual_ssgqa_v4.py`, `eval_visual_ssgqa_v5.py` |
| Template exemplar index | `surgvideorag/benchmarks/template_index.py` (mines 7,771 templates with >=10 train siblings; cached `template_index.json`) |
| Set-of-Mark generator | `C:\Users\HPDRAG~1\AppData\Local\Temp\opencode\som_gen.py` (writes `benchmarks/som/`) |
| Spatial graph resolver | `surgvideorag/benchmarks/spatial_graph.py` |
| Judges | `surgvideorag/benchmarks/judge_reasoning.py` (strict, with grounding), `judge_semantic.py` (correctness only) |
| Template mining + oracle | `C:\Users\HPDRAG~1\AppData\Local\Temp\opencode\template_oracle.py` |
| Bank ingest | `surgvideorag/scripts/ingest_cholect45_ssgqa.py` |
| Result sets | `benchmarks/visual_ssgqa_gpt6.jsonl` (v1), `visual_ssgqa_v2.jsonl`, `visual_ssgqa_v3.jsonl`, `visual_ssgqa_v4.jsonl`, `visual_ssgqa_v5.jsonl`, `visual_ssgqa_100q.jsonl` + matching `judged_semantic_*.jsonl` |
| Oracle + template dump | `benchmarks/v2_template_oracle.json` |
| Annotations used by the oracle | `C:\Users\HPDRAG~1\AppData\Local\Temp\opencode\cholect45_ann\` (VID79/80 + VID01/06/51 instrument/target) |
| Session log | `memory/2026-10-21.md` |

Run command (100Q):

```powershell
$env:PYTHONIOENCODING='utf-8'
$env:SOVEREIGNEG_API_KEY='<key>'
$env:SUPABASE_SECRET_KEY='<key>'
for ($x = 0; $x -lt 8; $x++) {
  python3 -u surgvideorag/benchmarks/eval_visual_ssgqa_v4.py --n 100 --seed 7 `
    --out surgvideorag/benchmarks/visual_ssgqa_100q.jsonl 2>&1 |
    Out-File -FilePath $env:TEMP\q100.log -Encoding utf8
  if ($LASTEXITCODE -eq 0) { break }; Start-Sleep 30
}
```

**Environment notes (all hit during these runs)**
- Local GPU: NVIDIA RTX 4000 Ada (12.9 GB) - runs both SurgMotion-ViT-L and
  Surgical SAM 3.1.
- `sam3` install downgraded numpy to 1.26.4; torch/timm remain fine.
- `transformers` is unusable locally (installed 4.57.6 requires
  `huggingface-hub<1.0`, hub is 1.27.0). It is not on the critical path.
- SAM 3 on Windows needs three workarounds: stub the `triton` import in
  `sam3/model/sam3_tracker_utils.py` (tracker-loss only), install
  `pycocotools`, and pass `bpe_path` explicitly to `build_sam31_image_model`
  (`pkg_resources` cannot resolve an editable install).
- The CholecT45 zip download can break mid-stream (`IncompleteRead`); the
  retry-loop wrapper plus the on-disk frame cache make this survivable.
- Credentials used in these runs were pasted into chat and should be rotated.

---

## 12. Limitations and next steps

**Limitations**
1. Sample sizes are small: 50Q and 100Q give +/- 10-point CIs, so single
   architecture deltas are not resolvable. The 100Q run is the first
   CI-bearing measurement.
2. The lenient metric can credit a lucky common answer; it is an upper bound.
3. Only one visual benchmark is fully implemented; text-only benchmarks are
   non-discriminative (SurgCoT) or not yet video-complete (REAL-Colon-VQA).
4. The harness calls a third-party API for every vote, so results depend on
   backend routing stability (see section 8).

**Next steps, in expected-value order**
1. **Fine-tune** on the 953k-pair SSG-QA train split, starting from
   `nvidia/Qwen2.5-VL-7B-Surg-CholecT50` (leakage-clean, already surgical).
   This is the only credible route to 0.8+; a LoRA on a single template family
   (counts, relations) is the cheapest first experiment.
2. **Anatomy perception**: the detector's anatomy AP is the bottleneck
   (liver 0.27, gallbladder 0.07). Either a better surgical segmentation model
   or a per-template learned mapping would target the 24% of questions that
   carry the deficit.
3. **Scale the measurement** to 500Q with bootstrap CIs and a per-template
   breakdown, so routing and template-aware grading become publishable claims.
4. **Complete REAL-Colon-VQA** (download the 6 videos) for a video-level OOD
   result, and finish the caption rewrite backlog (4,277 rows).
5. **Reindex** the Supabase HNSW index so the production webapp retrieves with
   the same quality as the harness.
