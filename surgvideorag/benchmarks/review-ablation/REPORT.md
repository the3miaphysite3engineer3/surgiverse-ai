# Review ablation -- four-condition result

Protocol `d2a38ca75d2a`, model `gpt-6-luna` via `codex-cli 0.167.0-alpha.4.1`, decoding {"reasoning_effort": "low", "temperature": "Codex CLI default (not configurable)", "response_format": "JSON Schema constrained"}, batch 20, repeats [11, 22, 33].

Coverage: 385/1515 queries; missing stills 15 query, 4 reference; frame convention offset 1 s.
Top-1 baseline: 79.74% (95% video-bootstrap CI 75.07--84.31%).

## Conditions

| condition | accuracy | 95% CI | macro recall | repeat spread | agreement |
| --- | ---: | ---: | ---: | ---: | ---: |
| query_only | 48.83% | 41.77-55.38% | 45.95% | 4.68 pp | 63.12% |
| labels_only | 76.19% | 70.66-81.32% | 83.05% | 2.08 pp | 91.69% |
| image_only | 46.49% | 41.42-51.39% | 44.96% | 1.56 pp | 53.77% |
| full | 74.98% | 69.98-79.65% | 80.47% | 3.37 pp | 90.13% |

## Paired differences against top-1 retrieval

| comparison | delta | 95% CI |
| --- | ---: | ---: |
| full - top-1 | -4.76 pp | -7.09 to -2.41 pp |
| image_only - top-1 | -33.25 pp | -38.29 to -28.26 pp |
| labels_only - top-1 | -3.55 pp | -6.22 to -1.15 pp |
| query_only - top-1 | -30.91 pp | -37.11 to -25.11 pp |

## Paired differences against full

| comparison | delta | 95% CI | full wins | full losses |
| --- | ---: | ---: | ---: | ---: |
| full - image_only | 28.48 pp | 24.0 to 32.94 pp | 394 | 65 |
| full - labels_only | -1.21 pp | -3.87 to 1.36 pp | 42 | 56 |
| full - query_only | 26.15 pp | 20.7 to 32.01 pp | 386 | 84 |

## Preregistered gates

- **G1_evidence_adds_information**: PASS -- full - query_only > 0 and CI lower bound > 0 (delta 26.15 pp, CI 20.7 to 32.01 pp).
- **G2_full_equivalent_to_image_only**: FAIL -- |full - image_only| < margin and CI inside the margin (delta 28.48 pp, CI 24.0 to 32.94 pp).

## Reading

G1 asks whether retrieved evidence adds anything over the query frame alone.
G2 tests whether full and image-only are equivalent within the preregistered
2-point margin. A failure means the conditions differ; the paired estimates show
whether adding reference labels improves performance. The labels-only and image-only
conditions isolate each evidence type, while full combines both. Repeat spread
and agreement bound reviewer nondeterminism and are reported next to accuracy.
