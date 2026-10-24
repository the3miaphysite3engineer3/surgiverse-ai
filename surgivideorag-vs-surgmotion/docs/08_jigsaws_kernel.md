# Notebook guide: `jigsaws-pilot` (JIGSAWS gestures, same ENT protocol)

**Question it answers:** does the identical S1-vs-S2 protocol run on bench-top
surgical training videos with gesture transcripts? Status: blocked on data —
the attached working set appears annotations-only (0 videos in 7 container
formats). The kernel is ready the moment videos appear.

## Background you need
JIGSAWS tasks (Suturing/Knot_Tying/Needle_Passing), gesture transcripts
(`<start_frame> <end_frame> <gesture>` @30 fps), trial-level splits (the
leave-one-trial-out culture maps to our case-level rule), skill scores
(OSATS-style ratings — regression, not retrieval; kept as reference target
MAE 2.649 / rho 0.770, which needs a supervised head, not S2).

## Cell-by-cell
1. **Env/deps/repo/ckpt** — standard resolve; prints `/kaggle/input` roots.
2. **Tree + histogram (v3+)** — shallow tree plus a full **extension census**
   (`total files / extensions / archives`). This cell exists because guessing
   formats wasted two versions — instrument first, parse second.
3. **Collector** — videos across 7 extensions + transcript-likes with content
   samples. Finding so far: 16k hits are `Experimental_setup/.../Train.txt`
   *split listings* (`Suturing_B003_000008_000103.txt → G1`), i.e. labeled
   segment references, not timestamps.
4. **Planner** — sibling-`.txt` segment parse → ≤4 sixty-four-frame windows per
   video inside gesture spans → (clip, query, gold) plan + `plan.json`.
5. **Embeddings** — identical ViT-L call; cv2 decoding (JIGSAWS is .avi/MJPEG);
   cached npz.
6. **S1 vs S2** — trial-level 70/30 split, MiniLM captions from segment labels,
   InfoNCE, random baseline, `jigsaws_results.csv`.

## Reading the numbers (once unblocked)
- Same ordering test as ENT: S1-vs-S2 gap on gesture queries.
- Skill MAE stays a cited reference, not a target — retrieval doesn't predict scores.

## If it fails
- `planning over 0 videos` → check `input roots:` (attach dropped on Copy & Edit?)
  then the histogram (no video extensions = annotations-only copy; resolution is
  official-release videos, kinematics scoring, or drop JIGSAWS).
- `No gesture clips parsed` → paste the `V:`/`T:` samples; matcher is name-based.
