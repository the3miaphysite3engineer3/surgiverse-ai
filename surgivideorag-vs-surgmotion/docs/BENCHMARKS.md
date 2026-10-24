# SurgMotion benchmarks -> our runs (feasibility map)

Status: DONE = executed | READY = data/code in hand | NEXT = public, needs download | LATER = heavier

| Paper benchmark | SurgMotion number | Our status | Path |
|---|---|---|---|
| Cholec80 (workflow) | 91.05 acc | NEXT | Phase labels public+small; 80 videos public (~100-500MB ea). Same 64s-clip retrieval protocol as AutoLaparo kernel |
| AutoLaparo (workflow) | 86.37 acc | READY | /kaggle/input/autolaparo in-session; knownbench-skills kernel pushed, awaiting run |
| M2CAI-2016 (workflow) | 89.45 acc | NEXT | Labels public; same protocol as Cholec80 |
| CholecT50 (triplets) | 39.54 mAP-IVT | DONE (partial) | SSG-QA pairs + real ViT-L run (S1 0.323 / S2 0.241, n=12,535); full IVT probing needs supervised head (their paradigm) |
| JIGSAWS (skill) | MAE 2.649 / rho 0.770 | LATER | Needs kinematics+video + score regression head; retrieval framing unnatural here |
| PitVis (endonasal) | 75.53 F1 | NEXT | Challenge-gated; closest to ENT — high value if access granted |
| OphNet / PMLR50 | 51.22 / 85.65 F1 | NEXT | Public; same clip-retrieval protocol |
| EgoSurgery / AVOS / PSI-AVA / SurgActions160 / PolypDiag | mixed | LATER | Lower priority vs ENT OOD story |
| Polyp segs / C3VD depth | Dice / RMSE 1.88 | OUT OF SCOPE | Dense pixel prediction stays SurgMotion territory per our claim scope |

Order: AutoLaparo (run now) -> Cholec80 (labels+videos public) -> CholecT50-IVT probe (supervised head) ->
PitVis access request. ENT OOD (191 clips, 37 procedures, done) stays the headline.

## New sources (user-supplied, verified)
- **Endoscapes2023** (S3 public zip, CC BY-NC-SA 4.0): 201 cholecystectomy videos; CVS201 (11,090 frames,
  3-expert CVS tags), BBox201 (1,933 frames, 6 classes: gallbladder/cystic duct/cystic artery/cystic
  plate/hepatocystic-triangle/tool), Seg50 (493 frames + masks). Official train/val/test video splits +
  12.5%/25% folds. Killer RAG use: CVS safety QA ("is criterion X satisfied? cite frames") + anatomy
  grounding. NOTE: ships annotated stills, not contiguous video — text-side QA now, SurgMotion-embedding
  extension needs full videos.
- **aditya9790/jigsaws-skill-assessment-working-set**: genuine JIGSAWS structure (Knot_Tying gesture
  splits, LOSO itrs). Target ref: MAE 2.649 / rho 0.770. Needs video+score inspection in-session; skill
  regression head is LATER (retrieval framing unnatural for scores).
- **nekocat123/endo-fm**: CORRECTION — full 20-page scan: 580 CholecT45 mp4s (~1-3MB clips) +
  210 Colonoscopic + 1000 Kvasir-Capsule + 237 LDPolypVideo mp4s + 1224 CVC tif + 612 CVC jpg + 1 txt
  (3.28GB total). A real endoscopy-pretraining mix. 580 chole clips = embedding scale-up without S3
  range downloads (mapping 00001.mp4->VID needed; the 1 txt may be the key). endofm-pilot kernel in flight.
