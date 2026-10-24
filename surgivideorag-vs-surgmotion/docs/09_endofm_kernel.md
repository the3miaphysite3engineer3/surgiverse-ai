# Notebook guide: `endofm-pilot` (580 CholecT45 clips at scale)

**Question it answers:** what happens at 580 clips — the index-size ablation
(22 → 580) — and can the `nekocat123/endo-fm` mix (chole + colonoscopy + capsule
+ polyp, 3.28 GB) supply it? Status: pushed v1, awaiting a session run.

## Background you need
Index-size effects (absolute Recall falls as the index grows; gaps are the
signal), filename→VID mapping (bare `00001.mp4` needs the 1 txt file or
duration/order heuristics to join SSG-QA captions), sampling 64 frames across a
short clip with `linspace` (uniform coverage regardless of clip length).

## Cell-by-cell
1. **Env/deps/repo/ckpt** — standard resolve; prints input roots (mount here is
   nested: `/kaggle/input/nekocat123`-style — handled, not assumed).
2. **Inventory** — the single txt (mapping candidate) printed head-first; chole
   mp4 count + sampled durations/resolutions/sizes (expect ~1–3 MB shorts).
3. **Embeddings** — all 580 chole mp4s: 64 uniformly spaced frames → resize 256 →
   ImageNet norm → bf16 ViT-L → token-mean → L2 → `surgmotion_endofm_embs.npz`.
   Progress every 50; per-file try/except.
4. **Join + verdict** — mapping hunt reported honestly; S1/S2 runs *only* if the
   join resolves (else the embeddings still bank the scale ablation + coherence
   stats: mean top-1-excl-self similarity).

## Reading the numbers (once run)
- Compare R@5 gaps, not absolutes, against the 22-clip run (0.323 vs 0.241).
- Coherence sanity first: near-duplicate clips should neighbor each other.
- Colonoscopy/capsule mp4s are future OOD index material, untouched here.

## If it fails
- Mapping unresolvable → bank the embeddings anyway; join via Cholec80-video
  protocol later (same anatomy, known filenames).
- Short/corrupt mp4s → skipped with counts; coverage printed.
