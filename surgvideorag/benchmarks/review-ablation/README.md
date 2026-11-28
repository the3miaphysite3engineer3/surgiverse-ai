# Controlled Cholec80 review ablation

This run evaluates four matched conditions on a phase-stratified sample selected
with seed `20261128`. The manifest records the exact eligible query IDs and
protocol hash. Local still coverage leaves 385 of the 400 sampled queries,
spanning all 40 held-out operations; the same eligible set is used throughout.

| condition | query still | five reference labels | five reference stills |
| --- | --- | --- | --- |
| `query_only` | yes | no | no |
| `labels_only` | yes | yes | no |
| `image_only` | yes | no | yes |
| `full` | yes | yes | yes |

The reviewer request fixes the model identifier (`gpt-6-luna`), Codex CLI
version, low reasoning effort, condition-specific prompt, JSON schema, batch
size (20 queries, at most 120 image attachments), and three repeats. The CLI
does not expose a temperature override; its default decoding configuration is
recorded in the manifest. The script hashes its source, prompts, schema,
conditions, frame convention, batch plan, and sample IDs into the protocol
identifier. Calls are cached by condition, repeat, and batch for safe resume.

## Scoring

Exact seven-phase accuracy is averaged over the three repeats. The report gives
per-repeat accuracy and spread, agreement, and 95% video-cluster bootstrap
intervals. Every condition is paired against the frozen adapted-DINOv3 top-1
phase on the same query IDs, with the same video bootstrap. Paired differences
against the full condition and the preregistered evidence gates are also
reported.

## Completed run

Protocol `d2a38ca75d2a` completed all 240 calls without failed batches. Mean
accuracy across repeats was 48.83% for query-only, 76.19% for query plus
labels, 46.49% for query plus images, and 74.98% for full. Repeat spreads
were 4.68, 2.08, 1.56, and 3.37 percentage points, respectively. The matched
top-1 retrieval baseline was 79.74%. The report contains the paired 95%
video-bootstrap intervals for each condition versus top-1 and versus full.

The full-minus-image-only difference was +28.48 points (95% CI +24.00 to
+32.94), so the preregistered 2-point equivalence gate did not pass. Full and
labels-only differed by -1.21 points (95% CI -3.87 to +1.36), consistent with
reference labels carrying most of the gain in this closed-set task.

A follow-up shuffled-label control on the same 385 queries and reference images scored 40.35% (95% CI 36.38–44.37; 2.08 pp repeat spread), 34.63 pp below full (paired CI −39.37 to −29.60). Additional label-plurality, paired image-only/query-only, and excluded-query retrieval calculations are in [`ADDITIONAL_CONTROLS.md`](ADDITIONAL_CONTROLS.md). A blinded surgeon-rating protocol and blank data template are prepared in `surgeon-ratings/`; ratings have not been collected.

## Run

The run uses the locally staged frame set at the corrected, recorded
`source_frame_number = second + 1` convention. Some required stills are absent
from local exports, so this protocol explicitly allows missing frames and
freezes the eligible subset in the manifest.

```sh
python tools/run_cholec80_review_ablation.py --dry-run --sample 400 --seed 20261128 --batch 20 --frames results/paper-benchmark/review-ablation/frames
python tools/run_cholec80_review_ablation.py --run --allow-missing --sample 400 --seed 20261128 --batch 20 --frames results/paper-benchmark/review-ablation/frames
python tools/run_cholec80_review_ablation.py --score --reps 20000 --latex results/paper-benchmark/ssg-vqa/colour-box-head-kaggle/output/paper/review_ablation_table.tex
```

The final artifacts are `ablation_manifest.json`, cached JSON responses,
`scores.json`, `per_query.csv`, and `REPORT.md`. `stills_request.json` records
all query and reference IDs needed to stage the full 1,515-query population if
the missing source frames become available.
