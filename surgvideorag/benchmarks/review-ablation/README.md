# Cholec80 / M2CAI16 review ablation

Frozen four-condition review experiment for `SurgiVideoRAG_Cholec80_M2CAI16`. All conditions share the same eligible queries and selected top-five references:

| Condition | Query still | Reference labels | Reference stills |
|---|---:|---:|---:|
| `query_only` | yes | no | no |
| `labels_only` | yes | yes | no |
| `image_only` | yes | no | yes |
| `full` | yes | yes | yes |

The completed protocol (`d2a38ca75d2a`) uses reviewer `gpt-6-luna`, Codex CLI `0.167.0-alpha.4.1`, low reasoning, a fixed prompt/schema and three repeats (11, 22, 33). The CLI does not expose a temperature setting; it used and records its default. There were 385 eligible queries from all 40 held-out operations (400 sampled; 15 excluded for missing query or reference stills) and 240 successful calls.

## Results

| Condition | Accuracy | 95% video-bootstrap CI | Repeat spread |
|---|---:|---:|---:|
| Query only | 48.83% | 41.77–55.38% | 4.68 pp |
| Query + labels | 76.19% | 70.66–81.32% | 2.08 pp |
| Query + images | 46.49% | 41.42–51.39% | 1.56 pp |
| Full | 74.98% | 69.98–79.65% | 3.37 pp |
| Adapted DINOv3 top-1 retrieval | 79.74% | 75.07–84.31% | — |

The full condition was 4.76 pp below top-1 (paired 95% CI −7.09 to −2.41 pp). Full exceeded image-only by 28.48 pp (24.00 to 32.94), while full and labels-only differed by −1.21 pp (−3.87 to 1.36). See [`REPORT.md`](REPORT.md) for paired estimates and preregistered gates.

## Reproduction and audit

`ablation_manifest.json` records the sample, exact query IDs, protocol hash, model/CLI settings, decoding details, repeats and coverage. The cached call responses are under `responses/d2a38ca75d2a/`; `scores.json`, `per_query.csv`, and `REPORT.md` contain the analysis. `frames.json` records the frame metadata and hashes. No frame image pixels or underlying prediction dataset are included; those remain in the local data store and must be supplied to stage new reviewer calls.

From the repository root, score the committed cached responses (Python dependencies are listed by the runner; `codex` must be on PATH for its version stamp):

```sh
python surgvideorag/benchmarks/review-ablation/run_cholec80_review_ablation.py \
  --score --reps 20000 \
  --out surgvideorag/benchmarks/review-ablation
```

To stage a new run, supply the private/local `predictions.jsonl` and matching frame directory explicitly:

```sh
python surgvideorag/benchmarks/review-ablation/run_cholec80_review_ablation.py \
  --predictions /path/to/predictions.jsonl \
  --frames /path/to/frames \
  --out /path/to/run-artifacts \
  --dry-run --sample 400 --seed 20261128 --batch 20
```

Add `--run --allow-missing` to execute calls once staged. The eligible subset and protocol hash are frozen by the generated manifest. `stills_request.json` describes all required still IDs, while `missing_frames.json` records the unavailable stills for the completed run.
