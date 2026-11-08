# -*- coding: utf-8 -*-
"""Regime B - the cross-operator benchmark (user's locked spec).

Query    = a labeled frame from a DATASET surgery (train side, in the bank).
Bank     = all 252 cholect45 clips EXCLUDING the query's own video AND its
           `_clean` twin -> "the same state done by another operator/session".
Gold     = max per-frame relevance inside the candidate clip window:
             1.0  exact twin      (I,G,V identical in another operation)
             0.75 inclusive superset (query state subset of frame state)
             0.5  targets+verb present, instruments differ
             else      graded Jaccard on targets|verbs
Methods  = frozen SurgMotion (cosine) vs per-query random (10 shuffles).
Metrics  = R@5-perfect, MRR-to-perfect, nDCG@10, chance-normalized nDCG
           ((m-r)/(1-r), same convention as audit_track1), Spearman.

Stages
  python stage_crossop.py --stage embed   # sample 120 stratified queries,
                                          # SurgMotion-ViT-L, local GPU
  python stage_crossop.py --stage grade   # gold + metrics + results JSON

fps note: labels are 1 fps (frame col = 0-based second) == clip window secs.
"""
import argparse
import io
import json
import math
import os
import random
import re
import socket
import sys
import time
from collections import defaultdict

import numpy as np

BEN = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(BEN, "retrieval_cache")
sys.path.insert(0, BEN)
from eval_retrieval import (  # noqa: E402
    AI_ROOT, FRAMES, ZIP_URL, load_bank, load_triplets, clip_triplet_sets,
    ndcg_at_k)

NPZ = os.path.join(CACHE, "surgmotion_xop.npz")
POOL = os.path.join(CACHE, "cross_operator_queries.json")
CAP = 3          # stratified sample cap per source surgery (--cap)
SEED = 11


def base(v):
    return v.replace("_clean", "")


def log(msg):
    print(msg, flush=True)


# ------------------------------------------------------------------ embed
def load_queries():
    """Stratified sample of the cross-operator pool (cap CAP per source)."""
    pool = json.load(open(POOL, encoding="utf-8"))
    by_src = defaultdict(list)
    for q in pool:
        vid = q["key"].split(":")[0]
        if vid.endswith("_clean"):
            continue  # _clean frames are enhanced copies; embed originals only
        by_src[base(vid)].append(q["key"])
    rng = random.Random(SEED)
    queries = sorted(k for src in sorted(by_src)
                     for k in rng.sample(by_src[src],
                                         min(CAP, len(by_src[src]))))
    log(f"cross-operator queries: {len(pool)} pooled -> "
        f"{len(queries)} sampled (cap {CAP}/source, originals only)")
    return queries


def stage_embed():
    import torch
    from PIL import Image
    from remotezip import RemoteZip

    queries = load_queries()
    if os.path.exists(NPZ):
        d = np.load(NPZ, allow_pickle=True)
        old = json.loads(str(d["keys"]))
        if set(queries) <= set(old):
            log(f"embedding cache current: {NPZ} ({len(old)} keys)")
            return
        queries = [q for q in queries if q not in set(old)]

    sys.path.insert(0, os.path.join(str(AI_ROOT), "surgivideorag-vs-surgmotion",
                                    "webgpu", "SurgMotion_repo"))
    from evals.foundation_phase_probing.modelcustom.vit_encoder_multiclip import (
        init_module)
    model = init_module(resolution=256, frames_per_clip=64,
        checkpoint=os.path.join(str(AI_ROOT), "surgivideorag-vs-surgmotion",
                                "webgpu", "ckpt", "SurgMotion-vitl.pt"),
        model_kwargs={"encoder": {"checkpoint_key": "encoder",
            "img_temporal_dim_size": None, "model_name": "vit_large",
            "patch_size": 16, "tubelet_size": 2, "uniform_power": True,
            "use_rope": True}},
        wrapper_kwargs={"max_frames": 128, "use_pos_embed": False})
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(device).eval()
    MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
    STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)

    names = json.load(open(os.path.join(CACHE, "zip_index.json")))
    table = {}
    for n in names:
        m = re.search(r"(VID\d+)/0*(\d+)\.png$", n)
        if m:
            table[(m.group(1), int(m.group(2)))] = n

    emb, keys = {}, []
    if os.path.exists(NPZ):
        d = np.load(NPZ, allow_pickle=True)
        keys = json.loads(str(d["keys"]))
        emb = json.loads(str(d["emb"]))

    socket.setdefaulttimeout(60)
    t0 = time.time()
    with RemoteZip(ZIP_URL) as rz:
        for i, qk in enumerate(queries):
            zv, fr = qk.split(":")
            fr = int(fr)
            s0 = max(0, fr - 32)
            imgs = []
            for f in range(s0, s0 + 64):
                p = os.path.join(FRAMES, zv, f"{f}.png")
                raw = open(p, "rb").read() if p and os.path.exists(p) else None
                if raw is None:
                    nm = table.get((zv, f))
                    if nm is None:
                        continue
                    try:
                        raw = rz.read(nm)
                    except Exception:
                        continue
                    os.makedirs(os.path.join(str(FRAMES), zv), exist_ok=True)
                    open(p, "wb").write(raw)
                try:
                    imgs.append(np.array(Image.open(io.BytesIO(raw))
                                         .convert("RGB").resize((256, 256))))
                except Exception:
                    continue
            if len(imgs) < 48:
                log(f"  skip {qk} ({len(imgs)} frames)")
                continue
            while len(imgs) < 64:
                imgs.append(imgs[-1])
            x = torch.from_numpy(np.stack(imgs)).permute(3, 0, 1, 2) \
                .unsqueeze(0).float() / 255.0
            x = ((x - MEAN) / STD).to(device)
            with torch.no_grad():
                with torch.autocast(device_type=device, dtype=torch.bfloat16):
                    o = model([[x]])[0].float().cpu().numpy()
            v = o.mean(axis=1)[0]
            v = v / (np.linalg.norm(v) + 1e-9)
            emb[qk] = v.tolist()
            keys.append(qk)
            if (i + 1) % 10 == 0:
                el = time.time() - t0
                log(f"  [{i+1}/{len(queries)}] {el:.0f}s "
                    f"(eta {el / (i + 1) * (len(queries) - i - 1):.0f}s)")
            if (i + 1) % 40 == 0:  # checkpoint the cache periodically
                json.dump(sorted(keys), open(NPZ + ".keys", "w"))
                np.savez_compressed(NPZ, keys=json.dumps(keys),
                                    emb=json.dumps(emb))
    np.savez_compressed(NPZ, keys=json.dumps(keys), emb=json.dumps(emb))
    log(f"cross-op embeddings: {len(keys)} -> {NPZ}")


# ------------------------------------------------------------------ grade
def rel_frame(qI, qG, qV, fI, fG, fV):
    """Graded cross-operator relevance of one candidate frame."""
    if fI == qI and fG == qG and fV == qV:
        return 1.0                       # exact twin, another operation
    if qI <= fI and qG <= fG and qV <= fV:
        return 0.75                      # same state, richer context
    if qG <= fG and qV <= fV:
        return 0.5                       # same targets+verb, other tools
    u = len((qG | qV) | (fG | fV))
    return (len((qG | qV) & (fG | fV)) / u) if u else 0.0


def jacc(a, b):
    u = len(a | b)
    return (len(a & b) / u) if u else 0.0


def ranks_(vals):
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    out = [0.0] * len(vals)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and vals[order[j + 1]] == vals[order[i]]:
            j += 1
        r = (i + j) / 2.0 + 1.0
        for k2 in range(i, j + 1):
            out[order[k2]] = r
        i = j + 1
    return out


def spearman(pairs):
    if len(pairs) < 3:
        return 0.0
    x = [p[0] for p in pairs]
    y = [p[1] for p in pairs]
    rx, ry = ranks_(x), ranks_(y)
    n = len(x)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) *
                    sum((b - my) ** 2 for b in ry))
    return num / den if den else 0.0


def stage_grade():
    bank = load_bank()
    triplets = load_triplets()
    cands = clip_triplet_sets(bank, triplets)
    bemb = {}
    for r in bank:
        try:
            v = np.array([float(x) for x in
                          r["embedding"].strip("[]").split(",")])
            bemb[r["id"]] = v / (np.linalg.norm(v) + 1e-9)
        except Exception:
            pass

    d = np.load(NPZ, allow_pickle=True)
    pool_keys = {q["key"] for q in json.load(open(POOL, encoding="utf-8"))}
    keys = [k for k in json.loads(str(d["keys"])) if k in pool_keys]
    emb = json.loads(str(d["emb"]))
    log(f"grading {len(keys)} cross-operator queries")

    # candidate frame windows (same construction as audit_track1)
    clip_frames = {}
    for c in cands:
        fr_map = triplets.get(c["vid"], {}).get("frames", {})
        clip_frames[c["id"]] = [
            (frozenset(t[0]), frozenset(t[1]), frozenset(t[2]))
            for f in range(int(c["s"]), int(c["e"]))
            if (t := fr_map.get(f))]

    rng = random.Random(21)
    res = {m: {"r5p": [0, 0], "mrrp": [0, 0], "ndcg": [0, 0]}
           for m in ("surgmotion", "random")}
    per_src = defaultdict(lambda: {"s": 0.0, "n": 0})
    spear, npool = [], []
    nq = 0
    for k in sorted(keys):
        zv, fr = k.split(":")
        qt = triplets.get(zv, {}).get("frames", {}).get(int(fr))
        if not qt:
            continue
        qI, qG, qV = frozenset(qt[0]), frozenset(qt[1]), frozenset(qt[2])
        qb = base(zv)

        # bank = candidates from OTHER operations (self video + twin removed)
        rel = {}
        for c in cands:
            if base(c["vid"]) == qb:
                continue
            best = 0.0
            for fI, fG, fV in clip_frames[c["id"]]:
                r = rel_frame(qI, qG, qV, fI, fG, fV)
                if r > best:
                    best = r
                    if best >= 1.0:
                        break
            if best > 0:
                rel[c["id"]] = best
        if not any(v >= 0.999 for v in rel.values()):
            continue  # design guarantee: skip only if pool windows shifted
        nq += 1
        ids_r = [c["id"] for c in cands if base(c["vid"]) != qb]
        npool.append(len(rel))

        qv = np.array(emb[k])
        sc = [(float(np.dot(qv, bemb[i])), i) for i in ids_r if i in bemb]
        sc.sort(key=lambda x: -x[0])
        rl = [i for _, i in sc]
        smap = {i: s for s, i in sc}

        R = res["surgmotion"]
        R["r5p"][0] += any(rel.get(c, 0) >= 0.999 for c in rl[:5])
        R["mrrp"][0] += next((1 / (i + 1) for i, c in enumerate(rl)
                              if rel.get(c, 0) >= 0.999), 0.0)
        R["ndcg"][0] += ndcg_at_k(rl, rel)
        for a in R.values():
            a[1] += 1

        Rd = res["random"]
        for _ in range(10):
            rlm = rng.sample(ids_r, len(ids_r))
            Rd["r5p"][0] += any(rel.get(c, 0) >= 0.999 for c in rlm[:5])
            Rd["ndcg"][0] += ndcg_at_k(rlm, rel)
        for a in Rd.values():
            a[1] += 10

        spear.append(spearman([(smap.get(i, 0.0), rel.get(i, 0.0))
                               for i in ids_r]))
        per_src[qb]["s"] += ndcg_at_k(rl, rel)
        per_src[qb]["n"] += 1

    def pct(part):
        return part[0] / max(part[1], 1)

    m_ndcg, r_ndcg = pct(res["surgmotion"]["ndcg"]), pct(res["random"]["ndcg"])
    chance = (m_ndcg - r_ndcg) / (1 - r_ndcg) if r_ndcg < 1 else 0.0

    print(f"\nCROSS-OPERATOR regime (n={nq} queries, "
          f"mean {sum(npool) / max(len(npool), 1):.0f} graded candidates each)")
    print(f"{'method':12s} {'R@5perf':>8s} {'MRRperf':>8s} {'nDCG@10':>8s}")
    for meth in ("random", "surgmotion"):
        print(f"{meth:12s} {pct(res[meth]['r5p']):8.3f} "
              f"{pct(res[meth]['mrrp']):8.3f} {pct(res[meth]['ndcg']):8.3f}")
    print(f"\nchance-normalized nDCG (m-r)/(1-r): {chance:.3f}")
    print(f"spearman(cos, gold): {sum(spear) / max(len(spear), 1):.3f}")

    print(f"\nper-source nDCG@10 (SurgMotion):")
    for qb in sorted(per_src, key=lambda x: -per_src[x]["s"]):
        p = per_src[qb]
        print(f"  {qb:10s} {p['s'] / max(p['n'], 1):.3f}  (n={p['n']})")

    out = {
        "n_queries": nq,
        "surgmotion": {"r5p": pct(res["surgmotion"]["r5p"]),
                       "mrrp": pct(res["surgmotion"]["mrrp"]),
                       "ndcg": m_ndcg},
        "random": {"r5p": pct(res["random"]["r5p"]), "ndcg": r_ndcg},
        "chance_normalized_ndcg": chance,
        "spearman": sum(spear) / max(len(spear), 1),
        "per_source": {qb: per_src[qb]["s"] / max(per_src[qb]["n"], 1)
                       for qb in per_src},
    }
    json.dump(out, open(os.path.join(CACHE, "results_crossop.json"), "w"),
              indent=1)
    log("saved -> retrieval_cache/results_crossop.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["embed", "grade"])
    ap.add_argument("--cap", type=int, default=3, dest="cap")
    ap.add_argument("--npz", default=None)
    a = ap.parse_args()
    if a.npz:
        NPZ = a.npz if os.path.isabs(a.npz) else os.path.join(CACHE, a.npz)
    CAP = a.cap
    {"embed": stage_embed, "grade": stage_grade}[a.stage]()
