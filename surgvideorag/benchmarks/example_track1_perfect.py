# -*- coding: utf-8 -*-
"""Where did the perfect match go for the VID79:3066 example query?"""
import json
import os
import sys

import numpy as np

BEN = os.path.join(os.path.dirname(os.path.abspath(__file__)))
CACHE = os.path.join(BEN, "retrieval_cache")
sys.path.insert(0, BEN)
from eval_retrieval import load_bank, load_triplets, clip_triplet_sets  # noqa

bank = load_bank()
triplets = load_triplets()
cands = clip_triplet_sets(bank, triplets)
ids = [c["id"] for c in cands]

bemb = {}
for r in bank:
    try:
        v = np.array([float(x) for x in r["embedding"].strip("[]").split(",")])
        bemb[r["id"]] = v / (np.linalg.norm(v) + 1e-9)
    except Exception:
        pass

d = np.load(os.path.join(CACHE, "surgmotion_q_120.npz"), allow_pickle=True)
emb = json.loads(str(d["emb"]))

k = "VID79:3066"
qt = triplets["VID79"]["frames"][3066]
qG, qV = frozenset(qt[1]), frozenset(qt[2])


def jacc(a, b):
    u = len(a | b)
    return (len(a & b) / u) if u else 0.0


gold = {}
for c in cands:
    fr_map = triplets.get(c["vid"], {}).get("frames", {})
    best, bf = 0.0, None
    for f in range(int(c["s"]), int(c["e"])):
        t = fr_map.get(f)
        if not t:
            continue
        r = jacc(qG | qV, frozenset(t[1]) | frozenset(t[2]))
        if r > best:
            best, bf = r, f
    gold[c["id"]] = (best, bf)

qv = np.array(emb[k])
sc = [(float(np.dot(qv, bemb[i])), i) for i in ids if i in bemb]
sc.sort(key=lambda x: -x[0])

for rank, (s, cid) in enumerate(sc, 1):
    g, bf = gold.get(cid, (0.0, None))
    if g >= 0.999 or rank <= 3:
        c = next(x for x in cands if x["id"] == cid)
        print(f"rank {rank:>3}  cos {s:.3f}  gold {g:.2f} (coagulate cys_plate frame {bf})  {cid}")
        print(f"        I={sorted(set(c['I']))}  G={sorted(set(c['G']))}  V={sorted(set(c['V']))}")
