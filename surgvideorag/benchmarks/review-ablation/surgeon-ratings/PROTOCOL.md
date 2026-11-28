# Blinded surgeon review protocol (draft for investigator/ethics review)

## Aim

Measure whether retrieved visual references help a surgeon identify the operative phase from a query still, and whether the reference set is clinically relevant. This is a human-factors evaluation of a research prototype; it is not a clinical decision-support study.

## Cases and allocation

Use 100 query cases sampled from the frozen 385-case review-ablation population, stratified across the seven phases with a fixed seed. For each case, prepare two blinded views: (A) query still only and (B) the same query plus its five retrieved reference stills, with all machine phase labels, scores, filenames, and condition names hidden. Randomize case order independently per surgeon and counterbalance A/B exposure across the three surgeons so each case receives ratings in both views. Do not show a surgeon both views of the same query in the same sitting; if they see both, separate them into independently randomized sessions.

The sampling manifest, anonymized presentation IDs, and exact image deck should be generated only on the approved local machine. Keep the source identifiers and any key linking presentation IDs to videos in a restricted local file. Do not upload source video or stills to GitHub or an external survey service.

## Rating task

For every view, ask the surgeon to select one of the seven Cholec80 phases or “uncertain,” then record confidence (1–5). For reference-set views, additionally ask: “How useful were these references for identifying the query phase?” (1 not useful to 5 very useful) and “Did any reference appear misleading?” (yes/no/uncertain). Do not reveal the automated prediction, ground-truth phase, or retrieval score. Collect role/specialty and years of laparoscopic experience only in broad optional categories; do not collect names in the rating file.

## Analysis plan

Primary outcomes: exact phase agreement with the dataset annotation for query-only versus query-plus-reference views, and paired difference in accuracy on cases receiving both views. Secondary outcomes: inter-rater agreement, confidence, usefulness ratings, and misleading-reference frequency. Report case- and surgeon-clustered uncertainty; do not treat each rating as independent. Predefine handling of uncertain responses as incorrect for exact accuracy and report a sensitivity analysis excluding them. Preserve all raw ratings and the randomization key for audit.

## Governance and deployment

Before inviting participants, obtain the institution's determination on ethics/IRB review, confirm dataset terms permit this use and presentation, and agree on secure handling and retention with the participating surgeons. Participation is voluntary; no patient-care decisions are involved. These checks must be completed by the research team before the rating session.

## Files

- `rating_template.csv`: empty, de-identified response template.
- `README.md`: preparation and status notes.

This protocol is a draft and contains no surgeon ratings or claims of human validation.
