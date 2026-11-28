# Shuffled-reference-label control

This control uses the same 385 queries and five retrieved reference images as the full condition. For each repeat, all 1,925 reference phase labels are permuted across reference slots using fixed seeds 731, 997, and 1301. The full-condition prompt, `gpt-6-luna` model, CLI version, low reasoning, and default CLI decoding remain fixed. There are 60 calls (20 batches per repeat); all completed successfully.

Accuracy is 40.35% (95% video-cluster bootstrap CI 36.38–44.37), with a 2.08-point repeat spread. The paired difference from full is −34.63 points (95% CI −39.37 to −29.60). Manifest and scores describe the exact protocol; response JSON is retained by repeat and batch.

The source still images and prediction dataset are stored outside this folder. See `../ADDITIONAL_CONTROLS.md` for the other calculation-only analyses.
