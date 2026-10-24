# SurgMotion paper facts (arXiv:2602.05638v3, 17 Apr 2026) — cited in our draft

## Method (3 innovations)
1. Motion-guided latent masked prediction (V-JEPA; motion saliency reweights loss; top-K=3, gamma=2, weighted L1)
2. Spatiotemporal affinity self-distillation (tube-to-tube affinity KL, masked tubes only, tau=0.1)
3. SFDR feature-diversity regularization; L = Lmotion + 0.1*Lst + 0.3*Lvar
- Training: 2-stage (T=16/200ep, T=64/80ep), 4x H800, AdamW, EMA 0.99925, mask ratio U(0.75,0.95)
- Eval protocol: ATTENTIVE probing (frozen backbone + 4-block/16-head attention head, 16 hyperparams, best reported)

## SurgMotion-15M (45,757 videos, 3,658h, 50 sources, 13 regions)
- Neurosurgery 2,303 vids / 2,860h (mostly brain web crawls) | General (AVOS) 10,874 / 125h
- Ophthal 1,969 / 231h | Gastric 180 / 252h | Cholec80+M2CAI 121 / 78h | Colonoscopy 30,000 / 45h
- Gynecology (AutoLaparo) 25 / 23h | Urology (PSI-AVA) 8 / 20h | Hepatic (PmLR50) 50 / 7h
- Skill (JIGSAWS+AIxSuture) 206 / 5h | Bronchoscopy 60 / 50h PRIVATE | Breast/EgoSurgery 21 / 11h Mixed
- NO dedicated ENT/otolaryngology: closest = endonasal pituitary (neurosurgery bucket) + bronchoscopy.
  => Our 37-procedure ear/sinus/larynx corpus is genuinely OOD. No ENT instrument/phase labels in pretraining.

## Headline numbers (13 baselines: DINOv3-L/H, VideoMAE-L/G, EndoViT, GastroNet, GSViT, EndoMamba, EndoSSL, EndoFM, SelfSupSurg, SurgeNetXL, SurgVLP)
- Cholec80: 91.05 acc / 84.17 F1 / 77.95 Jacc | AutoLaparo: 86.37 / 78.73 / 69.86 | M2CAI: 89.45 / 82.91 / 75.42
- EgoSurgery 50.72 F1 (+14.6 over best surgical FM) | PitVis 75.53 (+10.3 over GastroNet)
- Atlas-Neuro 65.26 | OphNet 51.22 | PMLR50 85.65
- CholecT50: 91.55 I / 57.72 V / 48.18 T / 39.54 IVT | JIGSAWS: MAE 2.649, Spearman 0.770
- Polyp OOD: CVC-300 0.9112, ColonDB 0.7985, ETIS 0.7798 | C3VD depth RMSE 1.88

## Implications for our paper
- Their numbers = frozen encoder + SUPERVISED attentive probe (16-hparam search). Our "SurgMotion+QA head"
  baseline matches this paradigm; our claim stays on retrieval/QA, not probing parity.
- 1.01B params per project site; public ckpt = ViT-L variant (1.13GB file, 1024-dim).
- UniSurg figure labels = same family (site icon unisurg_icon_3.svg).
