# SurgiVerse AI Workspace

Research workspace for **SurgVideoRAG**: retrieval-augmented question answering
over surgical video. A frame is embedded with a surgical video foundation model
(SurgMotion-ViT-L), retrieved against a Supabase vector store of captioned
clips, augmented with stored captions and QA context, and answered by a
frontier vision-language model.

**Headline result (2026-10-21):** on the SSG-QA visual benchmark (held-out
CholecT45 test videos VID79/80) the modular pipeline scores **0.51 strict
exact-match / 0.74 lenient** (100 questions, 95% CI in the report), up from
**0.32 strict** for a plain VLM call - a 60% relative improvement with zero
fine-tuning. Full analysis:
[`surgvideorag/benchmarks/BENCHMARK_DATA_REPORT.md`](surgvideorag/benchmarks/BENCHMARK_DATA_REPORT.md).

## Repository layout

| Path | What it is |
|---|---|
| [`surgvideorag/`](surgvideorag/README.md) | **The benchmark + data project.** Visual/text benchmark harnesses, ingest scripts, Supabase schema, notebooks, paper docs |
| [`surgvideorag/benchmarks/`](surgvideorag/benchmarks/README.md) | Benchmark harnesses (v1-v6), judges, result sets, oracle + template analyses. **Start here for the eval results** |
| [`surgvideorag/benchmarks/review-ablation/`](surgvideorag/benchmarks/review-ablation/README.md) | Frozen and shuffled-label Cholec80 review ablations, calculation-only controls, repeated-run results, cached responses, and a draft surgeon-rating protocol |
| [`surgivideorag-vs-surgmotion/paper/cholec80-m2cai16/`](surgivideorag-vs-surgmotion/paper/cholec80-m2cai16/README.md) | Updated Cholec80/M2CAI16 manuscript, ablation table and compiled PDF |
| `surgvideorag/scripts/` | Caption rewrite via SovereignEG, CholecT45 ingest, Supabase migration |
| `surgvideorag/supabase/` | Schema + cutover SQL for the `embeddings` vector store |
| `surgvideorag/ssg-qa/` | SSG-QA dataset (local copy; not in git - see README there) |
| `surgvideorag/notebooks/` | Kaggle/Colab notebooks: Firestore/Supabase embedding, captioning, caption rewrite, Whisper transcripts, ENT probes |
| `surgvideorag/kaggle_push/` | Kernel metadata + notebooks pushed to Kaggle (`georgtawadrous/...`) |
| `surgvideorag/models/` | ONNX probe heads (phase / surgery classification experiments) |
| `surgvideorag/docs/` | Source papers (PDFs) and architecture deck |
| [`surgivideorag-vs-surgmotion/`](surgivideorag-vs-surgmotion/README.md) | **The product project.** SurgVideoRAG vs SurgMotion comparison, pilot runs, and the deployed Firebase webapp |
| `surgivideorag-vs-surgmotion/surgVideoRAG-firebase/` | Firebase webapp (video upload, WebGPU inference, validation UI) - live on Vercel + Firebase. **Separate private repo:** `the3miaphysite3engineer3/surgvideorag-web` (has its own git history and Vercel wiring), referenced here but not vendored |
| `surgivideorag-vs-surgmotion/webgpu/` | SurgMotion checkpoint + third-party SurgMotion repo (not in git) |
| `surgimotion/` | Dataset-builder scripts for the SurgMotion finetune |
| `scratch/` | Archived one-off experiment scripts and intermediate data (kept for provenance) |
| `archive/` | Binary odds and ends (demo video, dataset zip, stray PDF) - not in git |
| `config/` | Runtime config. **`config/secrets/` is git-ignored and must stay that way** |
| `memory/` | Agent session notes (2026-10-21 benchmark sprint log) |

## The two pipelines

1. **Webapp path** (`surgVideoRAG-firebase`): user uploads a surgical video ->
   frames -> SurgMotion embeddings -> Firestore/Supabase clip store ->
   retrieval + caption augmentation -> VLM answers, rendered in the
   validation UI. Deployed: Vercel (web) + Firebase (functions/rules).
2. **Benchmark path** (`surgvideorag/benchmarks`): reimplements the same
   retrieval steps faithfully against the SSG-QA benchmark so the webapp's
   quality is measured, not assumed.

## Quickstart (benchmark)

```powershell
# needs: python 3.12, CUDA GPU, openai, supabase, remotezip, pillow, torch
$env:PYTHONIOENCODING='utf-8'
$env:SOVEREIGNEG_API_KEY='<your key>'
$env:SUPABASE_SECRET_KEY='<your key>'
python -u surgvideorag/benchmarks/eval_visual_ssgqa_v4.py --n 50 --seed 7
python -u surgvideorag/benchmarks/judge_semantic.py --infile surgvideorag/benchmarks/visual_ssgqa_v4.jsonl --out surgvideorag/benchmarks/judged_semantic_v4.jsonl
```

See `surgvideorag/benchmarks/README.md` for the full protocol, model map and
known pitfalls.

## What is deliberately NOT in git

Large or derivable artefacts are excluded by `.gitignore`:

- `benchmarks/frames/` (3,013 cached frame PNGs, ~6 GB) - re-downloadable from
  the public CholecT45 zip
- `ssg-qa/` dataset copies (104 MB each) - third-party dataset
- `webgpu/` checkpoints and the third-party SurgMotion repo (~4.8 GB)
- `node_modules/`, build output, Firebase cache
- `.openclaw/`, `.opencode/`, `.agents/` - agent runtime state
- **secrets**: `config/secrets/`, `*.kaggle/`, `serviceAccount*.json`,
  `*adminsdk*.json`, `.env*`, `cookies.txt`

## Credentials policy

Secrets live only in `config/secrets/` and env vars, never in code. If a key
was ever pasted into chat or committed by accident, rotate it.
