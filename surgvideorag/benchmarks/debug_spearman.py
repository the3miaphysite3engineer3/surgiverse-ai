# -*- coding: utf-8 -*-
"""Debug: why does the cross-op grade report spearman 0.000 on the smoke npz?"""
import json
import os
import sys

import numpy as np

BEN = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(BEN, "retrieval_cache")
sys.path.insert(0, BEN)
from eval_retrieval import load_bank, load_triplets, clip_triplet_sets  # noqa
from stage_crossop import spearman, rel_frame, base  # noqa

bank = load_bank()
triplets = load_triplets()
cands = clip_triplet_sets(bank, triplets)
bemb = {}
for r in bank:
    try:
        v = np.array([float(x) for x in r["embedding"].strip("[]").split(",")])
        bemb[r["id"]] = v / (np.linalg.norm(v) + 1e-9)
    except Exception:
        pass

d = np.load(os.path.join(CACHE, "surgmotion_smoke.npz"), allow_pickle=True)
keys = json.loads(str(d["keys"]))
emb = json.loads(str(d["emb"]))

for k in sorted(keys)[:6]:
    zv, fr = k.split(":")
    qt = triplets[zv]["frames"][int(fr)]
    qI, qG, qV = frozenset(qt[0]), frozenset(qt[1]), frozenset(qt[2])
    qb = base(zv)
    ids_r = [c["id"] for c in cands if base(c["vid"]) != qb]
    sc = [(float(np.dot(np.array(emb[k]), bemb[i])), i) for i in ids_r if i in bemb]
    sc.sort(key=lambda x: -x[0])
    smap = dict(sc)
    rel = {}
    for c in cands:
        if base(c["vid"]) == qb:
            continue
        best = 0.0
        fr_map = triplets.get(c["vid"], {}).get("frames", {})
        for f in range(int(c["s"]), int(c["e"])):
            t = fr_map.get(f)
            if not t:
                continue
            r = rel_frame(qI, qG, qV, frozenset(t[0]), frozenset(t[1]),
                          frozenset(t[2]))
            best = max(best, r)
        if best > 0:
            rel[c["id"]] = best
    sp = spearman([(smap.get(i, 0.0), rel.get(i, 0.0)) for i in ids_r])
    nperf = sum(1 for v in rel.values() if v >= 0.999)
    print(f"{k:16s} I={sorted(qI)[:3]} G={sorted(qG)[:3]} V={sorted(qV)[:3]}  "
          f"sp={sp:+.3f} perf={nperf} rel>0={len(rel)} n_cand={len(ids_r)}")
