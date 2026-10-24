# Notebook guide: `knownbench-skills` (AutoLaparo known benchmark + skill layer)

**Question it answers two things:** (a) does S1-vs-S2 run on a *known* benchmark
(AutoLaparo workflow labels) with the identical protocol? (b) can the frozen
encoder drive the two skill-layer pieces from the SurgMotion platform — a
structured-analysis draft and a teaching pack?

## Background you need
Case-level split (here: first 70% videos train), majority-vote window labeling
(64 one-second votes → one window label), KMeans temporal clustering (group
similar clip vectors, smooth over time → segments), evidence citation (a learner
must cite timestamps — their platform scores this, and so do we).

## Cell-by-cell
1. **Env/deps/repo/ckpt** — standard resolve; needs the `autolaparo` input attached.
   Prints the input tree so layout surprises surface early.
2. **Label inspection** — prints raw `label_XX.txt` heads. Never assume formats.
3. **Video/label inventory** — pairs `01.mp4`-style videos with label files by number.
4. **Encoder + sampler** — loads ViT-L once; `embed_span()` decodes any (video,
   t0, t1) window via cv2 and returns a normalized clip vector. The reusable heart.
5. **A. Retrieval** — adaptive label parser (three formats: `frame phase`,
   int-per-line, `start end phase`; prints its assumption), 64 s majority windows,
   MiniLM phase-name queries, S1 vs S2 + CSV. S1 here is a *label-matching*
   baseline (disclosed) — the question is whether visual alignment beats it.
6. **B. Structured-analysis skill** — KMeans on window vectors + smoothing →
   segments table + key-findings paragraph (timestamps included) → JSON/MD export,
   scored ribbon-style vs ground truth. Mirrors their Report-1/Report-2 format.
7. **C. Teaching pack** — phase-labeling quiz with neighbor-phase distractors +
   auto-grading vs GT; copilot = S1/S2 retrieval with controlled answer release.

## Reading the numbers
- Compare S1/S2 Recall against their probing accuracy (AutoLaparo 86.37) only as
  *paradigm context* — probing is supervised classification, retrieval is not.
- Segment accuracy + boundary errors are the skill metric, not Recall.
- Quiz/grading outputs are artifacts for the paper's education section.

## If it fails
- `Attach the autolaparo dataset` → Add Data on YOUR copy (Copy & Edit drops inputs).
- Parser assumption wrong → the inspection printout shows the true format; one-line fix.
- `No label for <stem>` → numbering mismatch between videos and label files.
