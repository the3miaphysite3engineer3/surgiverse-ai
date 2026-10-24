# scratch/

Archived one-off experiment scripts and intermediate data. These were the
working files of the model-selection and evaluation sprints before the
canonical harnesses settled in `surgvideorag/benchmarks/`. Kept for
provenance; nothing imports them.

- `experiments/` - model probes run directly against the SovereignEG API:
  `qwen38_*.py` (Qwen3.8-Flash 50-question runs - the user-run scripts behind
  the 0.36/0.34 baseline), `haiku_*.py` (claude-haiku probes),
  `vision_matrix_test.py` (vision-capability matrix), `count_fs_*.py`
  (Firestore counting), `w_jVm4TE.py` (one-off patch script).
  Originally run from the repo root with relative paths.
- `data/` - intermediate outputs: `caption_detailed.jsonl`, `ent_results.csv`,
  `firestore_counts.json`, SurgMotion embedding snapshots (`.npz`), fscount logs.
