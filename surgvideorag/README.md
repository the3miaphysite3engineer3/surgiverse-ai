# surgvideorag

Benchmark + data project for SurgVideoRAG: measures retrieval-augmented QA
quality over surgical video, and builds the data the retrieval bank needs.

```
surgvideorag/
  benchmarks/   benchmark harnesses + judges + results  -> README.md there
  scripts/      ingest + caption rewrite + migration tools
  supabase/     schema + cutover SQL + migration script
  ssg-qa/       local copy of the SSG-QA dataset (not in git)
  notebooks/    Kaggle/Colab notebooks (embedding, captioning, rewrite, probes)
  kaggle_push/  kernel metadata + notebooks for `kaggle kernels push`
  models/       ONNX probe heads (phase/surgery classification experiments)
  docs/         source papers + architecture deck
```

Key entry points:

- `scripts/ingest_cholect45_ssgqa.py` - builds the benchmark-grade retrieval
  bank (252 clips / 43 train videos) from the public CholecT45 zip: SurgMotion
  embeddings on CUDA, glm-5.3-flash vision captions, SSG-QA keyframe links.
- `scripts/caption_rewrite_sovereigneg_rest.py` - rewrites short template
  captions into long transcript-grounded `caption_detailed` text via the
  SovereignEG API (deepseek-v4-flash-0731) straight into Supabase.
- `benchmarks/BENCHMARK_DATA_REPORT.md` - the source-of-truth report: DB
  inventory, leakage analysis, protocol, results with confidence intervals.
- `benchmarks/eval_visual_ssgqa_v4.py` - the current best visual pipeline.

Data flow: CholecT45 zip (public, CAMMA) -> ingest -> Supabase `embeddings`
table -> retrieval by the webapp and the benchmarks alike.
