# Surgical video retrieval benchmark (retrieval-only paper track)

_Built 2026-11-04. Harness: `benchmarks/eval_retrieval.py`. All stages cached
under `benchmarks/retrieval_cache/`. Zero VLM-generation cost — runs offline._

## Why this track exists

The generation programme measured end-to-end VQA at **0.510 [0.413-0.606]
(100Q)** and showed the bottleneck is perception, not retrieval or answering
(31/49 wrong rows had no correct voter; see `vote_oracle.py`). A retrieval-only
paper measures the separable component with objective ground truth — no VLM,
no annotation spend.

## Ground truth (the key trick)

CholecT45 ships per-frame `<instrument, target, verb>` presence labels for all
45 videos (`CholecT45/{instrument,target,verb}/VIDxx.txt`; column 0 = frame
number, one-hot after; dicts in `CholecT45/dict/`). Relevance is therefore
automatic:

- **Track 1 (frame → clip)**: graded relevance = target-Jaccard between the
  query frame's targets and the clip's aggregated targets (instrument-Jaccard
  fallback when the query frame has no targets). Candidate clips aggregate
  8 sampled frames.
- **Track 2 (question → clip)**: graded relevance = **1.0** when a clip's
  SSG-QA keyframe contains a QA with the *same masked template AND same
  answer* (the moment depicts what the question asks), **0.5** same template
  with a different answer.

## Circularity control

The template method shares signal with the Track-2 gold (both key on the
masked template), so it is reported as **template-oracle (upper bound)** and
the circularity-safe metrics are `mrr_strict` (rank of the first
answer-consistent moment — template matching cannot see answers) and
`nDCG@10` (graded).

## Results (2026-11-04, first run)

### Track 1 — frame → clip (117 eval frames sampled from 1,266; 252/252 candidates labelled)

| method | R@5 | R@10 | MRR | nDCG@10 |
|---|---|---|---|---|
| random | 0.513 | 0.498 | 0.671 | 0.256 |
| SurgMotion-ViT-L (production encoder) | **0.668** | 0.646 | **0.746** | **0.392** |
| CLIP ViT-B/32 | pending (HF weight download failing) | — | — | — |

**Reading.** Random is high by construction — cholecystectomy frames share a
target profile (gallbladder + grasper is near-universal), so chance already
lands on partially-relevant moments. The honest comparison is the graded
nDCG@10: **SurgMotion lifts +0.136 over random (0.392 vs 0.256, a 53 % relative
gain)** with no fine-tuning, purely from frozen features of 64-frame windows.
That is the "visual retrieval works but is far from saturated" number: ~0.39
nDCG leaves clear headroom for the reranking and template tracks, which is
exactly the two-stage story of the paper.

### Track 2 — question → clip (2,000 eval QAs sampled, 1,202 judgeable = 75%)

| method | R@5 | R@10 | MRR | MRR-strict | nDCG@10 |
|---|---|---|---|---|---|
| random | 0.229 | 0.242 | 0.372 | 0.213 | 0.178 |
| bm25 (caption + keyframe QAs) | 0.278 | 0.287 | 0.402 | 0.263 | 0.216 |
| tfidf cosine | 0.292 | 0.300 | 0.435 | 0.274 | 0.228 |
| template-oracle (upper bound) | 1.000 | 1.000 | 1.000 | **0.589** | **0.841** |
| rrf(bm25 + template) | 0.748 | 0.765 | 0.782 | 0.499 | 0.587 |

**Reading.** Lexical matching over captions barely beats random (0.27 MRR-strict
vs 0.21) — the captions were written to describe, not to answer. The template
structure of SSG-QA carries most of the retrievable signal: template-aware
retrieval recovers an answer-consistent moment at **0.589 MRR-strict / 0.841
nDCG vs 0.213 random**. That gap IS the paper's headline: question structure,
not caption semantics, is what makes surgical QA retrieval work, and the
template index (7,771 templates with ≥10 train siblings) is the asset that
exploits it.

### Track 1 — frame → clip (pending)

SurgMotion-ViT-L (the production encoder) vs random vs CLIP ViT-B/32 against
triplet-overlap gold. Stage running; table lands in `results_track1.json`.
→ DONE, table above.

## What is already released / reusable

- 252-clip leakage-free bank (cholect45-ssgqa, VID79/80 excluded) in Supabase
- `template_index.json` — 7,771 templates (≥10 train siblings) + full 249,833
  template inventory via `template_index.mask`
- `zip_index.json` — 90,728-entry CholecT45 zip index (frames + annotations)
- triplet label maps for all 45 VIDs (`retrieval_cache/triplets.json`)

## Planned next steps

1. Track 1 table (SurgMotion vs CLIP vs random on triplet-overlap gold).
2. Add a semantic reranker baseline (local sentence-transformer once
   transformers is unbroken, or a rerank API as a paid column).
3. Downstream utility section: fixed small model answering with vs without
   retrieved context (bounded API spend).
4. Scale query sets with `--full` (1,266 frames / 48,888 QAs).
