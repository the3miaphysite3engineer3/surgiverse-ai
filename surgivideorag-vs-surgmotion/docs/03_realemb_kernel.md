# Notebook guide: `realemb-pilot` (S1 vs S2 with REAL SurgMotion vectors)

**Question it answers:** does the S1-vs-S2 story survive real 1024-dim SurgMotion
embeddings and a real text encoder (MiniLM)? (Yes: S1 R@5 0.323 vs S2 0.241,
n=12,535 — the gap is methodological, not a surrogate artifact.)

## Background you need
Everything in guide 01, plus: mean-pooling (average 8192 tokens → 1 vector, then
L2-normalize so cosine = dot product), HTTP range downloads (fetch pieces of a
huge remote zip without downloading all 54 GB), MiniLM (384-dim sentence vectors).

## Cell-by-cell
1. **Env/deps** — torch check; `remotezip` (range-downloads) + `sentence-transformers`.
2. **Repo + checkpoint** — clone if missing; ckpt from working path → secret → stop
   with instructions (no silent anonymous attempt here).
3. **SSG-QA discovery** — needs the `ssg-qa` dataset attached.
4. **Clip planner** — greedy 64-frame windows over question-bearing frames per VID
   (4 train VIDs × 4 clips, 2 test VIDs × 4 clips); every query keeps its gold clip id.
5. **Frame fetch** — builds the (VID, frame) request set, maps names into the remote
   CholecT45 zip index, downloads only those PNGs (`VID02_clean`→`VID02` normalized),
   skips cached files. Prints got/missing counts.
6. **Embedding extraction** — loads frozen ViT-L once; per clip: 64 frames → resize
   256 → normalize (ImageNet mean/std — a disclosed assumption) → bf16 forward →
   token-mean → L2 norm. Saves `surgmotion_embs.npz` (`ids` + `embs`); cached on re-run.
7. **S1 vs S2 eval** — MiniLM encodes queries and perception captions (TF-IDF fallback
   if the model won't download); S1 = cosine top-k; S2 = InfoNCE projections trained
   on TRAIN VIDs only (40 epochs); random + uniform baselines; table + bar plot +
   `real_results.csv`. Index = all 22 clips, hence random R@5 ≈ 5/22 ≈ 0.227 —
   check this math first if numbers look odd.

## Reading the numbers
- S2 ≈ random at R@1 with train recall high = memorization without generalization.
- Small index inflates absolute Recall; the *gaps* (S2−S1) are the finding.
- `missing` frames > 0 → some queries dropped; coverage printed, verify it.

## If it fails
- `No VID* dirs` → attach `ssg-qa`.
- Missing ckpt → secret or manual download (see guide 02).
- S3 `remotezip` stalls → internet toggle; reruns resume from cached PNGs.
