# Additional controls on the frozen review-ablation sample

All calculations below use the 385 eligible cases or the corresponding excluded 15 IDs from the same phase-stratified sample.

| Analysis | Result |
|---|---|
| Top-five phase-label plurality, ties broken by the highest-ranked tied label | 308/385 = 80.0% (95% video-cluster bootstrap CI 75.36–84.50) |
| Image-only minus query-only reviewer accuracy, paired over cases and repeats | −2.34 pp (95% video-bootstrap CI −7.03 to +2.66) |
| Top-one retrieval on the 15 sample IDs excluded from reviewer calls for missing stills | 12/15 = 80.0% (descriptive only; n=15) |
| Shuffled reference labels, query + reference images, 3 repeats | 40.35% (95% CI 36.38–44.37), repeat spread 2.08 pp |
| Shuffled labels minus matched full condition | −34.63 pp (paired 95% CI −39.37 to −29.60) |

For the shuffled-label control, all 1,925 reference label slots were randomly permuted across the 385 cases, with fixed independent permutation seeds 731, 997, and 1301. The query stills and five reference images remained unchanged. It used the same reviewer model, prompt, schema, decoding configuration, and case set as the full condition. See `shuffled-labels/` for the protocol, response cache, scores, and runner.

The `surgeon-ratings/` folder contains a draft study protocol and blank rating template only. No surgeons have participated and no human ratings have been collected.
