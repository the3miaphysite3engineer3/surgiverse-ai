# -*- coding: utf-8 -*-
"""ENT platform-menu pilot: myringotomy, cross-operator (user-locked spec).

Query video  = Vik Veer "Watch Me Insert a Grommet (part 1)" (nLpb2TJWP6Y,
               105.7 s, NOT in the bank). Query = the visual moment of each
               narrated step; the method sees frames only (no captions).
Bank         = all 225 ent-youtube clips (Supabase, SurgMotion-vitl 64f
               meanpool L2 vectors); gold = the Icahn myringotomy clips
               (Ear_tube_placement_myringotomy) showing the same step.

Frozen step timeline (narration evidence in the signed-off draft):
  step1  27-40  eardrum/malleus in view   -> gold clip0 (0-64)
  step2  40-48  myringotomy incision      -> gold clip0
  step3  48-61  grommet mounted (off-ear) -> NO gold (true variation)
  step4  61-84  grommet seated in hole    -> gold clip2 (128-175)

Arms: fine  = 2.5 s window centered on the step midpoint (64 frames)
      ctx64 = 64 s window centered likewise (matches bank clip granularity)
Metrics: R@5-perfect, MRR-to-perfect, nDCG@10, per-query random baseline
         (1000 shuffles), chance-normalized nDCG ((m-r)/(1-r)).

Run with the py3.12 CUDA env (torch 2.11+cu128):
  python stage_ent_pilot.py --stage embed
  python stage_ent_pilot.py --stage grade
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
QPZ = os.path.join(CACHE, "surgmotion_ent_pilot_q.npz")
BANK_NPZ = os.path.join(CACHE, "surgmotion_ent_bank225.npz")
VIDEO = os.path.join(BEN, "ent_videos", "nLpb2TJWP6Y.mp4")
MYR = "Ear_tube_placement_myringotomy"

STEPS = [
    {"step": 1, "name": "eardrum/malleus in view", "t0": 27.0, "t1": 40.0,
     "gold": [f"{MYR}:clip0[0-64)"]},
    {"step": 2, "name": "myringotomy incision", "t0": 40.0, "t1": 48.0,
     "gold": [f"{MYR}:clip0[0-64)"]},
    {"step": 3, "name": "grommet mounted (off-ear)", "t0": 48.0, "t1": 61.0,
     "gold": []},
    {"step": 4, "name": "grommet seated in hole", "t0": 61.0, "t1": 84.0,
     "gold": [f"{MYR}:clip2[128-175)"]},
]
FINE_W = 2.5
CTX_W = 64.0
N_FRAMES = 64
N_RAND = 1000
SEED = 7


def log(m):
    print(m, flush=True)


def windows(arm):
    out = []
    dur = 105.733
    for s in STEPS:
        mid = (s["t0"] + s["t1"]) / 2.0
        w = FINE_W if arm == "fine" else CTX_W
        a = max(0.0, mid - w / 2.0)
        b = min(dur, mid + w / 2.0)
        out.append((s, a, b))
    return out


# ------------------------------------------------------------------ embed
def load_model():
    import torch
    sys.path.insert(0, os.path.join(str(os.path.abspath(os.path.join(
        BEN, "..", ".."))), "surgivideorag-vs-surgmotion", "webgpu",
        "SurgMotion_repo"))
    from evals.foundation_phase_probing.modelcustom.vit_encoder_multiclip import (
        init_module)
    ckpt = os.path.join(str(os.path.abspath(os.path.join(
        BEN, "..", ".."))), "surgivideorag-vs-surgmotion", "webgpu",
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

    cap = cv2.VideoCapture(VIDEO)
    fps = cap.get(cv2.CAP_PROP_FPS)
    dur = cap.get(cv2.CAP_PROP_FRAME_COUNT) / fps
    log(f"query video: {os.path.basename(VIDEO)} fps={fps:.2f} dur={dur:.2f}s")

    model, device = load_model()
    MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
    STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)

    emb, keys = {}, []
    if os.path.exists(QPZ):
        d = np.load(QPZ, allow_pickle=True)
        keys = json.loads(str(d["keys"]))
        emb = json.loads(str(d["emb"]))

    for arm in ("fine", "ctx64"):
        for s, a, b in windows(arm):
            qk = f"{arm}:step{s['step']}"
            if qk in emb:
                continue
            ts = [a + (b - a) * (i + 0.5) / N_FRAMES for i in range(N_FRAMES)]
            frames = []
            for t in ts:
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(t * fps))
                ok, fr = cap.read()
                if not ok:
                    raise RuntimeError(f"frame read fail @ {t:.1f}s")
                frames.append(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB))
                              .resize((256, 256)))
            x = torch.from_numpy(np.stack([np.asarray(f) for f in frames])
                                 ).permute(3, 0, 1, 2).unsqueeze(0).float() / 255.0
            x = ((x - MEAN) / STD).to(device)
            with torch.no_grad():
                with torch.autocast(device_type=device, dtype=torch.bfloat16):
                    o = model([[x]])[0].float().cpu().numpy()
            v = o.mean(axis=1)[0]
            v = v / (np.linalg.norm(v) + 1e-9)
            emb[qk] = v.tolist()
            keys.append(qk)
            log(f"  embedded {qk}  window=[{a:.1f},{b:.1f}]")
    cap.release()
    np.savez_compressed(QPZ, keys=json.dumps(sorted(emb)),
                        emb=json.dumps(emb))
    log(f"query embeddings: {len(emb)} -> {QPZ}")


# ------------------------------------------------------------------ grade
def ndcg_at_k(ranked, rel, k=10):
    dcg = sum(rel.get(d, 0.0) / math.log2(r + 2)
              for r, d in enumerate(ranked[:k]))
    ideal = sorted(rel.values(), reverse=True)[:k]
    idcg = sum(g / math.log2(r + 2) for r, g in enumerate(ideal))
    return dcg / idcg if idcg else 0.0


def stage_grade():
    d = np.load(BANK_NPZ, allow_pickle=True)
    ids = [str(i) for i in d["ids"]]
    B = d["embs"]
    B = B / (np.linalg.norm(B, axis=1, keepdims=True) + 1e-9)

    q = np.load(QPZ, allow_pickle=True)
    qemb = json.loads(str(q["emb"]))
    log(f"bank: {len(ids)} clips | queries: {len(qemb)}")

    gold_all = {g for s in STEPS for g in s["gold"]}
    in_bank = [g for g in gold_all if g in ids]
    log(f"gold clips in bank: {in_bank}")

    rng = random.Random(SEED)
    res = {"fine": {}, "ctx64": {}}
    for arm in ("fine", "ctx64"):
        rows = []
        for s, a, b in windows(arm):
            qk = f"{arm}:step{s['step']}"
            qv = np.array(qemb[qk], dtype=np.float32)
            qv /= (np.linalg.norm(qv) + 1e-9)
            sc = B @ qv
            order = np.argsort(-sc)
            ranked = [ids[i] for i in order]
            rel = {g: 1.0 for g in s["gold"] if g in ids}
            rank_of = {c: r + 1 for r, c in enumerate(ranked)}
            row = {"step": s["step"], "name": s["name"], "q": qk,
                   "window": [round(a, 1), round(b, 1)],
                   "gold": s["gold"], "n_gold": len(rel)}
            if rel:
                top5 = ranked[:5]
                row["r5"] = float(any(c in rel for c in top5))
                row["mrr"] = next((1.0 / (i + 1) for i, c in enumerate(ranked)
                                   if c in rel), 0.0)
                row["ndcg"] = ndcg_at_k(ranked, rel)
                row["gold_rank"] = {g: rank_of[g] for g in rel}
                row["top5"] = [(c, round(float(sc[order[i]]), 4))
                               for i, c in enumerate(top5)]
                rd_r5 = rd_ndcg = 0.0
                for _ in range(N_RAND):
                    rm = rng.sample(range(len(ids)), len(ids))
                    rd_r5 += any(ids[rm[i]] in rel for i in range(5))
                    rd_ndcg += ndcg_at_k([ids[i] for i in rm[:10]], rel)
                row["rand_r5"] = rd_r5 / N_RAND
                row["rand_ndcg"] = rd_ndcg / N_RAND
            else:
                row["top3"] = [(ranked[i], round(float(sc[order[i]]), 4))
                               for i in range(3)]
            rows.append(row)
        res[arm] = rows

    print("\nENT PILOT - myringotomy, cross-operator "
          f"(Vik Veer -> {len(ids)}-clip ENT bank)")
    for arm in ("fine", "ctx64"):
        print(f"\n--- arm: {arm} ---")
        print(f"{'step':>4s} {'name':28s} {'gold':5s} {'R@5':>5s} "
              f"{'MRR':>5s} {'nDCG@10':>8s} {'randR@5':>8s} {'randnDCG':>9s} "
              f"goldrank")
        agg = {"r5": [0, 0], "mrr": [0.0, 0], "ndcg": [0.0, 0],
               "rr5": [0.0, 0], "rndcg": [0.0, 0]}
        for row in res[arm]:
            if row["n_gold"]:
                print(f"{row['step']:>4d} {row['name']:28s} {row['n_gold']:>5d} "
                      f"{row['r5']:>5.1f} {row['mrr']:>5.2f} {row['ndcg']:>8.3f} "
                      f"{row['rand_r5']:>8.3f} {row['rand_ndcg']:>9.4f} "
                      f"{row['gold_rank']}")
                agg["r5"][0] += row["r5"]; agg["r5"][1] += 1
                agg["mrr"][0] += row["mrr"]; agg["mrr"][1] += 1
                agg["ndcg"][0] += row["ndcg"]; agg["ndcg"][1] += 1
                agg["rr5"][0] += row["rand_r5"]; agg["rr5"][1] += 1
                agg["rndcg"][0] += row["rand_ndcg"]; agg["rndcg"][1] += 1
            else:
                print(f"{row['step']:>4d} {row['name']:28s}    0-  "
                      f"no gold (variation) | top3: {row['top3']}")
        n = max(agg["ndcg"][1], 1)
        m = agg["ndcg"][0] / n
        r = agg["rndcg"][0] / n
        chance = (m - r) / (1 - r) if r < 1 else 0.0
        print(f"  gold-bearing steps n={agg['r5'][1]}: "
              f"R@5={agg['r5'][0] / n:.2f} MRR={agg['mrr'][0] / n:.3f} "
              f"nDCG@10={m:.3f} | random R@5={agg['rr5'][0] / n:.4f} "
              f"nDCG={r:.4f} | chance-nDCG={chance:.3f}")
        res[arm + "_summary"] = {
            "n": agg["r5"][1],
            "r5": agg["r5"][0] / n, "mrr": agg["mrr"][0] / n, "ndcg": m,
            "rand_r5": agg["rr5"][0] / n, "rand_ndcg": r,
            "chance_normalized_ndcg": chance}

    out = os.path.join(CACHE, "results_ent_pilot.json")
    json.dump(res, open(out, "w", encoding="utf-8"), indent=1)
    log(f"saved -> {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["embed", "grade"])
    a = ap.parse_args()
    stage_embed() if a.stage == "embed" else stage_grade()
