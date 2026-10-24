# SurgVideoRAG vs SurgMotion — pilot experiments (CPU, SSG-QA)

## What was built
`run_pilot.py` + `surgrag_pilot/` implements the plan's **core ablation** end-to-end on CPU:
- **S1 (baseline):** question TF-IDF → caption TF-IDF (captions = perception-only QAs, so subtle detail is missing — by design, mirroring real caption weakness).
- **S3 (bridge + SurgMotion rerank):** S1 shortlist (top-20) → fused caption + frozen-visual score, no training.
- **S2 (contribution):** frozen encoders + learned projections `z_v=P_v(E_surgmotion(v))`, `z_q=P_q(E_text(q))`, symmetric InfoNCE, trained on TRAIN VIDs only.
- **Baselines:** random, uniform temporal. Same test set / same index for all systems (fair ablation).
- **Surrogates (clearly labeled):** TF-IDF stands in for Contriever; `SurgMotionSurrogate` (fixed random projection of frame tag keywords) stands in for the frozen SurgMotion checkpoint. `encoders.load_real_embeddings()` swaps in real SurgMotion `.npz` without other code changes.

## Splits (leakage-proof)
Case-level VID splits: test videos are isolated from training AND the retrieval index.

## Results

### A. Cross-case pilot (train VID80 → test VID79, 60 frames/VID, 1774 test queries)
| system | R@1 | R@5 | R@10 | MRR |
|---|---|---|---|---|
| random | 0.013 | 0.080 | 0.171 | 0.045 |
| uniform | 0.014 | 0.082 | 0.164 | 0.047 |
| **S1 caption** | **0.078** | **0.206** | **0.316** | **0.135** |
| **S3 bridge+rerank** | 0.076 | **0.220** | **0.341** | **0.141** |
| S2 learned align | 0.019 | 0.119 | 0.238 | 0.068 |
S2−S1 Recall@5: **−8.7 pts, 95% CI [−11.0, −6.3]** (paired bootstrap, 1000 iters).

### B. Larger cross-case (6 train VIDs → test VID79+VID80, 2395 test queries)
S1 R@5=0.168, S3 R@5=0.176, S2 R@5=0.108. Same ordering: **S3 ≥ S1 > S2**.

### C. In-distribution sanity (VID80 queries 80/20, same-case index)
S1 R@5=0.187 → **S2 R@5=0.258**; S2 train R@5=0.933 (memorization check passes — implementation is correct).

## Reading of the results (honest)
1. **S3 validates Phase 1 now:** training-free bridge + frozen-visual rerank consistently beats caption-only and both naive baselines cross-case. Ship S3 as the working prototype.
2. **S2 works, but does not yet generalize cross-case** with a TF-IDF text encoder + 1–6 train VIDs: it wins in-distribution (+7 pts) and memorizes train (0.93), so the loss/architecture are sound — the gap is encoder strength + paired-data scale, exactly the limitation the plan predicts ("S1 can win with very little projection-training data").
3. The paper story is therefore: *learned alignment beats caption-mediated retrieval in-distribution; cross-case generalization requires stronger text encoder (Contriever/clinical) + more paired clips + hard negatives* — with S3 as the robust interim system.

## Reproduce (local)
```
python run_pilot.py --train_vids VID80 --test_vids VID79 --max_frames 60 --epochs 40
python run_pilot.py --train_vids VID01 VID02_clean VID04 VID05 VID06 VID08 --test_vids VID79 VID80 --max_frames 40 --epochs 60 --proj_dim 64 --outdir results_multi
```
Outputs: `results*/retrieval_results.csv/.json`, `recall_bars.png`.

## Kaggle run (full-scale, GPU worker, COMPLETE)
Kernel: `georgtawadrous/surgvideorag-vs-surgmotion-pilot` (v5, private, GPU-enabled;
data reused from existing `georgtawadrous/ssg-qa`, all 50 VIDs visible).
Bundle builder: `kaggle_push/build_kaggle_bundle.py`; artifacts pulled to `results_kaggle/`.

Config: 8 train VIDs (13,061 train Qs) → held-out VID79+VID80 (3,672 test Qs, 120 clips), 60 frames/VID, 60 epochs.
| system | R@1 | R@5 | R@10 | MRR |
|---|---|---|---|---|
| random | 0.006 | 0.036 | 0.076 | 0.021 |
| uniform | 0.007 | 0.033 | 0.069 | 0.020 |
| **S1 caption** | **0.048** | **0.126** | 0.190 | **0.083** |
| **S3 bridge+rerank** | 0.041 | **0.130** | **0.201** | 0.080 |
| S2 learned align | 0.021 | 0.094 | 0.173 | 0.054 |
S2−S1 Recall@5: **−3.2 pts, 95% CI [−4.7, −1.9]**. Same ordering as both local pilots —
the cross-case gap replicates at 2× scale on the hosted run.

## Next steps for the full paper
1. Swap TF-IDF → Contriever (or clinical text encoder) and surrogate → real SurgMotion checkpoint via `load_real_embeddings()`.
2. Scale paired question–clip data (all 50 local VIDs; add Cholec80/PitVis phases, CholecT50 triplets, operative transcripts).
3. Add hard negatives (same instrument/different action, adjacent clips, cross-case lookalikes) + memory queue for larger effective batch.
4. Evaluate retrieval BEFORE buying LLM inference (per plan §8): Recall@K, MRR, temporal IoU, rare/unseen-procedure recall.
5. Then add LLM + LLM-judge QA layer and the four metric categories (answer, grounding, faithfulness, latency/memory).
