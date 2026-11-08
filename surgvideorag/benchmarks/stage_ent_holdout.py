# -*- coding: utf-8 -*-
"""ENT holdout benchmark (user-locked design).

Queries  = 15 non-Icahn videos (14 holdouts + Vik Veer grommet part 1).
           Each video -> 64 s windows, 1 fps, 64 frames (same construction
           as the bank clips), SurgMotion-vitl meanpool vector per window.
Bank     = all 225 ent-youtube clips (Icahn playlist ingestion, Supabase
           vectors) -- the retrieval side the user asked to benchmark against.
Gold     = all clips of the matched Icahn procedure video(s). Cross-institution,
           same procedure; no query video is in the playlist except by design
           (Icahn myringotomy is Vik's retrieval counterpart, bank side only).
Distractor-only row: Mayo BoneBridge (its Med-El counterpart was never
           ingested).

Stages (py3.12 CUDA env):
  python stage_ent_holdout.py --stage embed
  python stage_ent_holdout.py --stage grade
"""
import argparse
import json
import math
import os
import random
import sys

import numpy as np

BEN = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(BEN, "retrieval_cache")
QPZ = os.path.join(CACHE, "surgmotion_ent_holdout_q.npz")
BANK_NPZ = os.path.join(CACHE, "surgmotion_ent_bank225.npz")
N_FRAMES = 64
WIN = 64.0
N_RAND = 2000
SEED = 13

QDIR = os.path.join(BEN, "ent_qvideos")
VIK = os.path.join(BEN, "ent_videos", "nLpb2TJWP6Y.mp4")

# query id -> (path, family label, gold ingested video ids)
GOLD = {
    "nLpb2TJWP6Y": ("vik-grommet", "myringotomy",
                    ["Ear_tube_placement_myringotomy"]),
    "5ZK-TubbmYo": ("nagpur-myringotomy", "myringotomy",
                    ["Ear_tube_placement_myringotomy"]),
    "gGWCVLrIZBI": ("care-tympanoplasty", "tympanoplasty",
                    ["Tympanoplasty_-_Ear_drum_hole_repair",
                     "Ear_drum_repair_tympanoplasty_with_lateral_graft"]),
    "idNu5ATeP6g": ("fauquier-stapedotomy", "stapedectomy",
                    ["Stapedectomy_for_otosclerosis",
                     "Revision_Stapedectomy_for_otosclerosis"]),
    "tR8_p4GKX3o": ("fauquier-tonsillectomy", "tonsillectomy",
                    ["Tonsillectomy"]),
    "o0ERxv068-M": ("vik-tonsillectomy", "tonsillectomy",
                    ["Tonsillectomy"]),
    "2NLTARNN9e8": ("vik-septoplasty", "septoplasty",
                    ["Septoplasty_turbinate_reduction_surgery"]),
    "luDl5dLz1No": ("mayo-parotidectomy", "parotidectomy",
                    ["Parotidectomy"]),
    "PFYvKY8xgUQ": ("mayo-cochlear", "cochlear implant",
                    ["Cochlear_implant_surgery"]),
    "D_UQS345C8w": ("ucla-pituitary", "pituitary",
                    ["Endoscopic_pituitary_surgery_-_transsphenoidal_approach"]),
    "Rab4PQueSqg": ("mayo-fess", "FESS",
                    ["Functional_Endoscopic_Sinus_Surgery_FESS_for_Sinusitis",
                     "Full_Functional_Endoscopic_Sinus_Surgery_FESS_for_sinusitis"]),
    "Cw9MihcgjOE": ("mayo-eustachian", "eustachian dilation",
                    ["Eustachian_tube_balloon_dilation_for_eustachian_tube_dysfunction"]),
    "77Wi5Z3FOGk": ("mayo-tracheostomy", "tracheostomy",
                    ["Tracheostomy"]),
    "7HJtR9KXLy0": ("mayo-zenkers", "zenkers",
                    ["Zenker_s_diverticulum_minimally_invasive_repair"]),
    "W3qODdNbXDw": ("mayo-bonebridge", "bonebridge", []),
}


def log(m):
    print(m, flush=True)


# ------------------------------------------------------------------ embed
def load_model():
    import torch
    root = os.path.abspath(os.path.join(BEN, "..", ".."))
    sys.path.insert(0, os.path.join(root, "surgivideorag-vs-surgmotion",
                                    "webgpu", "SurgMotion_repo"))
    from evals.foundation_phase_probing.modelcustom.vit_encoder_multiclip import (
        init_module)
    ckpt = os.path.join(root, "surgivideorag-vs-surgmotion", "webgpu",
                        "ckpt", "SurgMotion-vitl.pt")
    model = init_module(resolution=256, frames_per_clip=64, checkpoint=ckpt,
        model_kwargs={"encoder": {"checkpoint_key": "encoder",
            "img_temporal_dim_size": None, "model_name": "vit_large",
            "patch_size": 16, "tubelet_size": 2, "uniform_power": True,
            "use_rope": True}},
        wrapper_kwargs={"max_frames": 128, "use_pos_embed": False})
    device = "cuda" if torch.cuda.is_available() else "cpu"
    return model.to(device).eval(), device


def stage_embed():
    import cv2
    import torch
    from PIL import Image

    model, device = load_model()
    MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
    STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)

    emb, keys = {}, []
    if os.path.exists(QPZ):
        d = np.load(QPZ, allow_pickle=True)
        keys = json.loads(str(d["keys"]))
        emb = json.loads(str(d["emb"]))

    vids = {qid: (VIK if qid == "nLpb2TJWP6Y"
                  else os.path.join(QDIR, f"{qid}.mp4")) for qid in GOLD}
    for qid, path in vids.items():
        if not os.path.exists(path):
            log(f"  MISSING {qid} ({path})")
            continue
        cap = cv2.VideoCapture(path)
        fps = cap.get(cv2.CAP_PROP_FPS)
        nfr = cap.get(cv2.CAP_PROP_FRAME_COUNT)
        dur = nfr / fps if fps else 0.0
        qid_w = 0
        a = 0.0
        while a < dur - 1.0:
            b = min(dur, a + WIN)
            qk = f"{qid}:w{qid_w}[{int(a)}-{int(b)})"
            qid_w += 1
            if qk in emb:
                a += WIN
                continue
            ts = [min(dur - 0.01, a + (b - a) * (i + 0.5) / N_FRAMES)
                  for i in range(N_FRAMES)]
            imgs = []
            for t in ts:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
                ok, fr = cap.read()
                if not ok:
                    fr = imgs[-1] if imgs else None
                    if fr is None:
                        continue
                imgs.append(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
            while len(imgs) < N_FRAMES:
                imgs.append(imgs[-1])
            x = torch.from_numpy(np.stack([
                np.asarray(Image.fromarray(im).resize((256, 256)))
                for im in imgs])).permute(3, 0, 1, 2).unsqueeze(0).float() / 255.0
            x = ((x - MEAN) / STD).to(device)
            with torch.no_grad():
                with torch.autocast(device_type=device, dtype=torch.bfloat16):
                    o = model([[x]])[0].float().cpu().numpy()
            v = o.mean(axis=1)[0]
            emb[qk] = (v / (np.linalg.norm(v) + 1e-9)).tolist()
            keys.append(qk)
            a += WIN
        cap.release()
        log(f"  {qid}: {qid_w} windows (dur {dur:.0f}s)")
        np.savez_compressed(QPZ, keys=json.dumps(sorted(emb)),
                            emb=json.dumps(emb))
    log(f"query embeddings: {len(emb)} -> {QPZ}")


# ------------------------------------------------------------------ grade
def stage_grade():
    d = np.load(BANK_NPZ, allow_pickle=True)
    ids = [str(i) for i in d["ids"]]
    B = d["embs"]
    B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-9)

    q = np.load(QPZ, allow_pickle=True)
    qemb = json.loads(str(q["emb"]))
    log(f"bank {len(ids)} clips | query windows {len(qemb)}")

    rng = random.Random(SEED)
    rows = []
    for qid, (label, fam, golds) in GOLD.items():
        wins = sorted(k for k in qemb if k.split(":")[0] == qid)
        if not wins:
            log(f"  skip {qid}: no windows")
            continue
        gidx = [i for i, c in enumerate(ids) if c.split(":")[0] in golds]
        row = {"qid": qid, "label": label, "family": fam, "golds": golds,
               "n_windows": len(wins), "gold_clips_in_bank": len(gidx)}
        if gidx:
            gset = set(gidx)
            rr5 = rr10 = rr25 = 0.0
            gcos, acos = [], []
            for wk in wins:
                v = np.array(qemb[wk], dtype=np.float32)
                v /= (np.linalg.norm(v) + 1e-9)
                sc = B @ v
                order = np.argsort(-sc)
                ranked = [ids[i] for i in order]
                first_gold = next((r + 1 for r, c in enumerate(ranked)
                                   if c.split(":")[0] in golds), None)
                for K, val in (("r5", 5), ("r10", 10), ("r25", 25)):
                    hit = first_gold is not None and first_gold <= val
                    row.setdefault(K, []).append(1.0 if hit else 0.0)
                for _ in range(50):
                    rm = rng.sample(range(len(ids)), len(ids))
                    fg = next((r + 1 for r, i in enumerate(rm)
                               if i in gset), None)
                    rr5 += 1.0 if fg and fg <= 5 else 0.0
                    rr10 += 1.0 if fg and fg <= 10 else 0.0
                    rr25 += 1.0 if fg and fg <= 25 else 0.0
                gcos.append(float(np.mean([sc[i] for i in gidx])))
                acos.append(float(np.mean(sc)))
            n = len(wins)
            row["video_r5"] = float(any(row["r5"]))
            row["video_r10"] = float(any(row["r10"]))
            row["video_r25"] = float(any(row["r25"]))
            row["window_r5"] = sum(row["r5"]) / n
            row["window_r10"] = sum(row["r10"]) / n
            row["window_r25"] = sum(row["r25"]) / n
            row["rand_window_r10"] = rr10 / (50.0 * n)
            row["mean_gold_cos"] = sum(gcos) / n
            row["mean_all_cos"] = sum(acos) / n
            row.pop("r5"), row.pop("r10"), row.pop("r25")
        else:
            # distractor-only: top3 of the middle window for the record
            wk = wins[len(wins) // 2]
            v = np.array(qemb[wk], dtype=np.float32)
            v /= (np.linalg.norm(v) + 1e-9)
            sc = B @ v
            order = np.argsort(-sc)[:3]
            row["top3_midwindow"] = [(ids[i], round(float(sc[i]), 4))
                                     for i in order]
        rows.append(row)

    print("\nENT HOLDOUT - 15 cross-institution query videos -> "
          "225-clip Icahn bank")
    print(f"{'query':22s} {'fam':18s} {'wins':>4s} {'#gold':>5s} "
          f"{'vR@5':>4s} {'vR@10':>5s} {'vR@25':>5s} {'wR@10':>5s} "
          f"{'rndwR@10':>8s} {'goldcos':>7s}")
    for r in rows:
        if "video_r10" in r:
            print(f"{r['label']:22s} {r['family']:18s} {r['n_windows']:>4d} "
                  f"{r['gold_clips_in_bank']:>5d} {r['video_r5']:>4.1f} "
                  f"{r['video_r10']:>5.1f} {r['video_r25']:>5.1f} "
                  f"{r['window_r10']:>5.2f} {r['rand_window_r10']:>8.3f} "
                  f"{r['mean_gold_cos']:>7.3f}")
        else:
            t3 = r.get("top3_midwindow")
            print(f"{r['label']:22s} {r['family']:18s} {r['n_windows']:>4d} "
                  f"    0  no gold (distractor-only) | top3: {t3}")
    ng = [r for r in rows if "video_r10" in r]
    if ng:
        n = len(ng)
        v5 = sum(r["video_r5"] for r in ng) / n
        v10 = sum(r["video_r10"] for r in ng) / n
        v25 = sum(r["video_r25"] for r in ng) / n
        w10 = sum(r["window_r10"] for r in ng) / n
        rw = sum(r["rand_window_r10"] for r in ng) / n
        print(f"\nper-video n={n}: video-level R@5={v5:.2f} R@10={v10:.2f} "
              f"R@25={v25:.2f} | per-window R@10={w10:.3f} "
              f"(random {rw:.4f}, {w10 / rw:.1f}x)")
        out = {"rows": rows, "summary": {"n_videos": n, "video_r5": v5,
               "video_r10": v10, "video_r25": v25, "window_r10": w10,
               "rand_window_r10": rw}}
        json.dump(out, open(os.path.join(CACHE, "results_ent_holdout.json"),
                            "w", encoding="utf-8"), indent=1)
        log("saved -> retrieval_cache/results_ent_holdout.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["embed", "grade"])
    a = ap.parse_args()
    stage_embed() if a.stage == "embed" else stage_grade()
