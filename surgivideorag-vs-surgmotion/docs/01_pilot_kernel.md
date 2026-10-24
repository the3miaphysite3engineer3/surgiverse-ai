# Notebook guide: `surgrag_kaggle_pilot` (Strategy 1 vs 2 vs 3, surrogate encoders)

**Question it answers:** of the three ways to connect text queries to video clips,
which wins — and under what conditions? This is the paper's core ablation, run
 cheaply on CPU with *stand-in* encoders before spending on the real ones.

## Background you need
Embeddings, cosine similarity, frozen encoder, modality gap, Strategies 1/2/3,
Recall@K/MRR, case-level split, InfoNCE (see `00_glossary.md`).

## Data: SSG-QA question–clip pairs
Each file `VIDxx/<frame>.txt` holds question|answer lines about one video frame.
- **Clips:** one frame = one 1-second clip. Its *caption* is built ONLY from
  perception questions ("which tools are present…"). This deliberately starves S1.
- **Queries:** everything else (counting, colors, spatial relations like "left of").
- **Video-side signal:** built from ALL questions of the frame — so the frozen video
  vector "sees" details the caption omits. That asymmetry is the whole experiment.
- Queries are tagged **common** vs **subtle-or-rare** (spatial/compositional or
  low-frequency answers) because Strategy 2 should shine exactly where captions fail.

## The two surrogates (clearly labeled, swappable later)
- **Text:** TF-IDF word vectors (stand-in for Contriever).
- **Video:** `SurgMotionSurrogate` — keyword multi-hot of the frame's full QA text
  pushed through a FIXED random matrix (seed 7) to 128-dim. Different space from
  text (that's the point), richer than captions (that's the hypothesis).
- `encoders.load_real_embeddings()` swaps the real SurgMotion `.npz` in later —
  nothing downstream changes.

## Cell-by-cell
1. **Env check** — prints torch/CUDA. Fails fast if no GPU flag is set.
2. **Dataset locate/unzip** — finds `ssg-qa.zip` in inputs or an extracted `ssg-qa`
   dataset; sets `SSGQA_ROOT`. Fails loudly if neither is attached.
3. **Write package files (`%%writefile`)** — recreates `surgrag_pilot/` (data loader,
   encoders, strategies, alignment trainer, metrics) plus `run_pilot.py` with the
   SSG-QA path patched to the Kaggle discovery. Kernels ship code, not files.
4. **Run** — `run_pilot.py --train_vids … --test_vids …`: test videos are excluded
   from training AND the index (case-level split); trains S2 projections on train
   VIDs only; evaluates random/uniform/S1/S3/S2 identically.
5. **Results** — table (Recall@1/5/10, MRR, median rank, temporal IoU), common vs
   subtle strata, paired-bootstrap 95% CI for the S2−S1 Recall@5 gap, CSV/JSON saved.

## Reading the numbers
- S3 ≥ S1 > S2 cross-case + S2 winning in-distribution = the expected story:
  learned alignment works but needs stronger encoders/more pairs to generalize.
- S2−S1 gap with CI crossing zero (or negative) is a *finding*, not a failure —
  it scopes the paper's claim and motivates the real-embedding run.

## If it fails
- `No VID* dirs` → attach the `ssg-qa` dataset (Add Data).
- S2 Recall ≈ random → too few train pairs; add train VIDs (see `results_multi` run).
- Slow on CPU → lower `--max_frames`, it scales linearly.
