# Notebook guide: `endoscapes-qa` (CVS safety QA + anatomy grounding)

**Question it answers:** can the pipeline run a *safety-critical* known benchmark —
Critical View of Safety evidence retrieval over 58k frames with 3-expert tags —
plus anatomy grounding from bounding boxes? (Grounding: Recall 1.0 at n=6, a smoke
baseline; CVS-over-58k is the real test.)

## Background you need
COCO annotation format (images/categories/annotations tables joined by id),
CVS criteria C1/C2/C3 (three binary safety checks; all-3 = "CVS achieved"),
annotator averaging (decimal tags = expert disagreement — use ≥1 thresholds),
official video splits (train/val/test *videos*, never frames, for leakage-proofing).

## Cell-by-cell
1. **Deps** — `sentence-transformers` only (CPU kernel, no GPU needed).
2. **Download** — 6.29 GB S3 zip (CC BY-NC-SA 4.0, public), resumed with `wget -c`,
   unzipped, zip deleted. **Root auto-discovery**: the zip nests one folder down,
   so the kernel finds `train_vids.txt` recursively and records ROOT (v1 hardcoded
   the wrong depth — the log showed `top-level: ['endoscapes']`).
3. **Schema** — official splits (robust parse: any non-empty token, not just digits —
   v2's `isdigit` filter silently zeroed them), COCO classes
   (cystic_plate/calot_triangle/cystic_artery/cystic_duct/gallbladder/tool),
   metadata columns (`vid,frame,avg_cvs,C1,C2,C3,…`, 58,813 rows).
4. **Grounding benchmark** — per-frame captions from visible classes ("Visible:
   cystic artery, tool."); one templated query per class; saved `qa_bench.json`.
5. **S1 eval** — MiniLM query-vs-caption; reported per-K recall.
6. **CVS retrieval (v3+)** — per-frame CVS-state captions over all 58k frames;
   four safety queries (C1/C2/C3/CVS-achieved) × Recall@1/5/10/50 → `cvs_results.csv`.
   Positives counted explicitly (rare-event retrieval: denominators matter).

## Reading the numbers
- Grounding 1.0 = smoke test (6 distinctive queries), not a result. Quote the CVS
  table, not this one.
- CVS Recall@50 on rare positives is the honest metric; Recall@1 will be near zero
  and that's expected (needle-in-58k-haystack).
- **Stills only**: no contiguous video here, so SurgMotion-64f doesn't apply —
  the temporal extension needs Cholec80/CholecT45 video of the same anatomy.

## If it fails
- `No such file .../train/annotation_coco.json` → root-depth issue (fixed v2+).
- Split sizes 0 → token parse (fixed v3+).
- Re-downloads 6.3 GB every run → working dirs are ephemeral; attach-as-dataset
  if re-running often.
