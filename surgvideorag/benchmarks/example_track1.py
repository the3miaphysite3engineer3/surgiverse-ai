# -*- coding: utf-8 -*-
"""One worked Track 1 example for the user: a single eval frame, its labels,
SurgMotion's actual top-8, and how the verb-needle gold grades each hit."""
import json
import os
import sys

import numpy as np

BEN = os.path.dirname(os.path.abspath(__file__))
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
keys = json.loads(str(d["keys"]))
emb = json.loads(str(d["emb"]))


def jacc(a, b):
    u = len(a | b)
    return (len(a & b) / u) if u else 0.0


def verb_gold(qt):
    qI, qG, qV = frozenset(qt[0]), frozenset(qt[1]), frozenset(qt[2])
    out = {}
    for c in cands:
        if c["n_hit"] == 0:
            continue
        best = 0.0
        fr_map = triplets.get(c["vid"], {}).get("frames", {})
        for f in range(int(c["s"]), int(c["e"])):
            t = fr_map.get(f)
            if not t:
                continue
            r = jacc(qG | qV, frozenset(t[1]) | frozenset(t[2]))
            if r > best:
                best = r
        out[c["id"]] = best
    return out


# pick a query with at least one perfect match and a decent spread
best_k = None
for k in sorted(keys):
    zv, fr = k.split(":")
    qt = triplets.get(zv, {}).get("frames", {}).get(int(fr))
    if not qt:
        continue
    g = verb_gold(qt)
    if sum(1 for v in g.values() if v >= 0.999) >= 1 and len(g):
        vals = sorted(g.values(), reverse=True)
        if vals[0] >= 0.999 and vals[5] < 0.6:  # a needle exists and it's selective
            best_k = k
            break

zv, fr = best_k.split(":")
qt = triplets[zv]["frames"][int(fr)]
qI, qG, qV = set(qt[0]), set(qt[1]), set(qt[2])
gold = verb_gold(qt)

qv = np.array(emb[best_k])
sc = [(float(np.dot(qv, bemb[i])), i) for i in ids if i in bemb]
sc.sort(key=lambda x: -x[0])

print(f"QUERY: {zv} @ frame {fr} (second {fr})")
print(f"  instruments: {sorted(qI)}")
print(f"  targets:     {sorted(qG)}")
print(f"  verbs:       {sorted(qV)}")
print(f"  -> the ideal answer: any TRAIN clip that, at some frame, shows "
      f"{sorted(qG)} + {sorted(qV)}\n")
print(f"{'rank':>4}  {'cosine':>7}  clip id                    gold  verdict")
for rank, (s, cid) in enumerate(sc[:8], 1):
    c = next(x for x in cands if x["id"] == cid)
    g = gold.get(cid, 0.0)
    verdict = ("PERFECT hit" if g >= 0.999 else
               "partial (related)" if g >= 0.5 else
               "miss")
    print(f"{rank:>4}  {s:7.3f}  {cid:26s}  {g:.2f}  {verdict}")
    print(f"      clip labels: I={sorted(set(c['I']))}  "
          f"G={sorted(set(c['G']))}  V={sorted(set(c['V']))}")

n_perf = sum(1 for v in gold.values() if v >= 0.999)
print(f"\n{len(ids)} candidates were ranked; {n_perf} of them are gold-perfect "
      f"for this query (tied 'correct answers' the ranker must push up).")
