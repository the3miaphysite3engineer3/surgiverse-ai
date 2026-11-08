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

## Head-to-head + fusion (117 shared queries: frame + question both available)

| method | gold | R@5 | MRR-strict | nDCG@10 | n |
|---|---|---|---|---|---|
| rrf (question) | T2 | 0.952 | 0.604 | 0.760 | 21 |
| surgmotion (frame) | T2 | 0.686 | 0.484 | 0.553 | 21 |
| **fuse (both, equal)** | **T2** | 0.914 | **0.773** | **0.771** | 21 |
| rrf (question) | T1 | 0.336 | – | 0.222 | 103 |
| surgmotion (frame) | T1 | 0.668 | – | **0.392** | 103 |
| **fuse (both, equal)** | **T1** | 0.507 | – | 0.305 | 103 |

*(random on this subset: T2 nDCG 0.592 — saturated, see note; T1 nDCG 0.244)*

**Findings.**
1. Each specialist wins its own track: SurgMotion on visual matching
   (0.392 vs RRF's 0.222 — question-text matching is *worse than random* at
   finding triplet-similar moments), RRF on question routing (0.760 vs 0.553;
   SurgMotion cannot even run question-only queries).
2. **Equal-weight fusion is not a free win**: it *gains* on the question gold
   (MRR-strict 0.604 → **0.773** — the visual signal adds answer-discrimination
   that text cannot see) but *loses* on the visual gold (nDCG 0.392 → 0.305 —
   text signal injects noise into visual ranking).
3. Design conclusion: fusion must be **signal-weighted** (visual-dominated when
   a frame is present, text-dominated for text-only queries). Equal weights are
   the naive baseline; the weighted version is the system contribution. Any
   weight tuning must happen on train-split data, not this gold.
4. Caveat: T2 rows here are the saturated 21-query subset (random MRR-strict
   0.635 is an artifact); the authoritative T2 numbers are the 2,000-query
   table above. T1 rows (n=103) are solid.

4. Caveat: T2 rows here are the saturated 21-query subset (random MRR-strict
   0.635 is an artifact); the authoritative T2 numbers are the 2,000-query
   table above. T1 rows (n=103) are solid.

## Track 1 grading audit (2026-11-06): gold breadth was depressing the score

`audit_track1.py` recomputes Track 1 (same 103 eval frames, same SurgMotion
rankings) under three gold definitions. CholecT45 labels are per-frame and
bank clips carry second windows, so instead of the harness's 8-sampled-frame
aggregation we can also ask whether a clip **contains** the query's surgical
state at any single frame within its window (16,072 label frames scanned):

| gold | SurgMotion nDCG@10 | random nDCG@10 | R@5-perfect | random R@5-perfect | chance-normalized | spearman(cos, gold) |
|---|---|---|---|---|---|---|
| agg (harness, 8-frame avg) | 0.392 | 0.244 | 0.388 | 0.227 | 0.196 | 0.151 |
| needle (per-frame max) | 0.550 | 0.374 | 0.641 | 0.571 | 0.281 | 0.144 |
| **verb** (needle over targets ∪ verbs) | 0.546 | 0.335 | **0.524** | 0.321 | **0.317** | **0.196** |

Findings.

1. **The agg gold is broad to the point of near-saturation on weak metrics.**
   Median 7 clips sit at rel=1.0 per query (mean 15.2) and a query like
   `{gallbladder}` matches rel>0 against ~2/3 of the pool: hit-rate@5 is 0.844
   *for random*. The harness's "R@5 0.668" is recall-at-k (hits/min(|rel|,k),
   precision-flavored on this gold) and "MRR 0.746" is any-relevant MRR -
   both inflated by breadth. The correct paper metric for golds with tie mass
   is **R@5-perfect** (a rel=1.0 clip in top 5) and **chance-normalized
   nDCG** (`(m-r)/(1-r)`).
2. **A sharper gold RAISES SurgMotion's measured separation** - the grading
   was working against the method, not in its favour: chance-normalized nDCG
   goes 0.196 (agg) -> 0.281 (needle) -> **0.317 (verb)**; R@5-perfect vs
   random is +63% relative on the verb gold (0.524 vs 0.321), +71% on agg
   (0.388 vs 0.227). Primary T1 gold for the paper = verb-needle ("contains
   the same target AND same action somewhere in the clip"); keep agg as a
   consistency column.
3. **The coarse-feature ceiling is real and survives the audit.** Spearman
   between SurgMotion cosine and graded gold is only 0.15-0.20 under every
   gold variant, and the top-10 mean relevance exceeds the pool mean by just
   0.125-0.182. Visual similarity carries genuine but weak label-state
   information - A3 (trained presence classifier) remains the lever for the
   missing points, not further gold engineering.

## Regime B - the cross-operator benchmark (2026-11-08): first table

The original T1 regime is 94% duplicate lookup (94% of eval frames have an
exact-state twin in the bank). Regime B is the deployment-realistic reframe:

> **"You are in the middle of a cholecystectomy. Somewhere in the library
> there is another surgeon handling the exact same situation. Find it."**

Design (`stage_crossop.py`, pool `cross_operator_queries.json`):
- query = a labeled frame from a **dataset** surgery (train side, in the bank)
- bank = all 252 clips **minus the query's own video and its `_clean` twin**
  ("other operator" = other VIDxx session; CholecT45 publishes no surgeon/
  hospital IDs - stated honestly)
- gold = max per-frame relevance inside the candidate clip window:
  exact twin in another operation **1.0** · inclusive superset state **0.75** ·
  same targets+verb, other instruments **0.5** · else graded Jaccard over
  targets ∪ verbs
- chance normalization `(m-r)/(1-r)` on nDCG@10, random = 10 shuffles/query

Pool qualification (three filters, method-agnostic, frozen before any method
ran): state must be labeled (no trivial empty-state matches: unlabeled frames
'duplicate' everything), selective (≤ 200 bank twin frames - a state shared by
~every other operation is a haystack, not a needle), and **bank-reachable**
(the exact twin must fall inside a bank clip window; bank clips cover only
~18% of each video's time, so this cuts headline support from 96.6% to
87.2% of frames). 270 eligible queries (all 45/45 surgeries); graded n=152
(3/source stratified sample + earlier legacy overlap; every graded query has
an exact twin physically present in the bank).

| method | R@5-perfect | MRR-to-perfect | nDCG@10 | chance-normalized nDCG |
|---|---|---|---|---|
| random | 0.117 | 0.000 | 0.427 | 0 (by construction) |
| **SurgMotion (frozen)** | **0.237** | **0.180** | **0.540** | **0.197** |
| spearman(cos, gold) | | | | 0.055 |

Findings.
1. **First non-lookup table.** Random R@5-perfect is 0.117 (not saturated -
   the selectivity filter did its job). SurgMotion puts a truly correct clip
   (exact state, other operation) in the top 5 for ~24% of queries, **2.03x
   the random rate** (+103% relative).
2. **Regime B is harder than regime A.** Chance-normalized nDCG 0.197 vs
   0.317 under the T1 verb-gold (duplicate lookup). Which is the point: the
   94%-duplicate regime flattered appearance matching; asking for the same
   state *in different hands* costs ~0.12 normalized nDCG.
3. **The appearance-state gap is even sharper here.** Spearman drops from
   0.15-0.20 (T1) to 0.055: cosine similarity carries barely any signal for
   *cross-operator state equivalence*. Strongest evidence yet for A3 - state
   language, not pixels, is what regime B needs. 
4. **Per-source spread is huge**: 0.20 (VID02) to 0.94 (VID52). Some
   operations translate across surgeons almost perfectly, others collapse.
   Worth a qualitative pass: the failures should sit on visually common but
   semantically distinct states (same lesson as the VID79:3066 figure).

Files: `stage_crossop.py` (embed/grade), `cross_operator_queries.json`
(270-pool with bank-reachability audit), `surgmotion_xop.npz` (258 query
embeddings), `results_crossop.json` (n=152 table + per-source nDCG).

## Answer-set voting: the first real T2 gain (2026-11-05)

Each template's **train top-8 answers** (`template_index.json`, train split
only) define an answer prior. A candidate clip whose keyframe QAs — at the
same template — *give* one of those frequent train answers is likely
answer-consistent. This attacks the measured answer-blindness of text
matching with zero API cost and zero training.

Same 2,000-query eval set, same gold (deduplicated to 805 unique judgeable
question texts; index-covered: 741):

| method | R@5 | MRR-strict | nDCG@10 |
|---|---|---|---|
| random | 0.249 | 0.228 | 0.187 |
| bm25 | 0.278 | 0.263 | 0.216 |
| rrf2 (previous deployed) | 0.748 | 0.499 | 0.587 |
| **rrf3 (bm25+template+answerset)** | **0.795** | **0.586** | **0.686** |
| answerset alone (index-covered only) | 1.000 | 0.788 | 0.926 |
| template-oracle (upper bound) | 1.000 | 0.589 | 0.841 |

**Reading.** rrf3 is the new deployed method: **+17 % nDCG (0.587 → 0.686)
and +17 % MRR-strict (0.499 → 0.586)** over the previous best deployable
ranker, on every judgeable query (falls back to rrf2 for templates without a
train index entry). Answer-set alone exceeds the template-oracle because the
oracle is only an upper bound for *template-signal* methods — answer-prior
information is orthogonal and stronger.

**Honest framing for the paper.** The answer prior is train-side and fully
deployable, but its strength reflects SSG-QA's templated construction: for
most templates the train answer distribution is dominated by one answer, so
"answer-prior retrieval" partially performs answer *prediction*. Report it as
a property of templated surgical QA benchmarks — structure ≫ caption
semantics — which is the paper's central claim, now demonstrated at two
levels (template and answer granularity).

## Signal-weighted fusion: tuned on train, tested on eval

`tune_fusion.py` sweeps the visual/text weight w on **train-side queries only**
(222 bank keyframe QAs, self-clip excluded; weighted RRF). Result:

| w(visual) | T2 nDCG | T1 nDCG | mean |
|---|---|---|---|
| 0.0 (text) | **0.800** | 0.305 | **0.553** |
| 0.5 | 0.613 | 0.415 | 0.514 |
| 1.0 (visual) | 0.296 | **0.495** | 0.396 |

**No single weight helps both tasks** — the question task prefers pure text,
the visual task prefers pure visual, monotonically. So the train-tuned policy
is *routing* (task-conditional weights), not fusion. `tuned_eval.py` tests it
untouched on the 117 eval queries:

| policy | T2 nDCG | T2 MRR-s | T1 nDCG |
|---|---|---|---|
| text-only (w=0, train-tuned) | 0.760 | 0.604 | 0.222 |
| equal fusion (w=0.5) | 0.771 | **0.773** | 0.305 |
| visual-only (w=1, train-tuned) | 0.553 | 0.484 | **0.392** |
| **routed (task-conditional)** | 0.760 | 0.604 | **0.392** |

**Outcome.** Routing dominates naive fusion as a deployment policy: it keeps
the best visual-track number (0.392 vs 0.305, +29% relative) at no meaningful
question-track cost (0.760 vs 0.771 nDCG is a wash at n=21). The apparent
equal-fusion MRR-strict gain on T2 (0.773) rests on the saturated 21-query
subset and does not survive the tuning procedure — treat it as unproven.
The remaining T2 headroom (answer-discrimination that text cannot see) needs
a semantic cross-encoder or stronger visual features, not a better weight.

## What is already released / reusable

- 252-clip leakage-free bank (cholect45-ssgqa, VID79/80 excluded) in Supabase
- `template_index.json` — 7,771 templates (≥10 train siblings) + full 249,833
  template inventory via `template_index.mask`
- `zip_index.json` — 90,728-entry CholecT45 zip index (frames + annotations)
- triplet label maps for all 45 VIDs (`retrieval_cache/triplets.json`)
- `headtohead.py` - cross-evaluation + fusion of the two rankers on shared queries
- `audit_track1.py` + `retrieval_cache/audit_track1.json` - T1 gold audit (agg/needle/verb variants)

## Planned next steps

1. Track 1 table (SurgMotion vs CLIP vs random on triplet-overlap gold).
2. Add a semantic reranker baseline (local sentence-transformer once
   transformers is unbroken, or a rerank API as a paid column).
3. Downstream utility section: fixed small model answering with vs without
   retrieved context (bounded API spend).
4. Scale query sets with `--full` (1,266 frames / 48,888 QAs).
