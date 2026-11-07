# -*- coding: utf-8 -*-
"""Track 1 grading audit.

Question under test: is T1's 0.392 nDCG@10 low because (a) the metric is
structurally harsh, (b) the gold (8-frame label aggregation) is a bad proxy
for "similar moment", or (c) SurgMotion's visual features are genuinely weak
on surgical-state matching?

Three gold variants, per eval frame:
  agg      current harness gold: target-Jaccard vs the clip's 8-sampled-frame
           aggregated label sets (instrument fallback when no targets)
  needle   same relevance rule but computed as the MAX over every label frame
           inside the clip's [start_s, end_s) window - "the clip CONTAINS the
           query state somewhere" (sharp needle, overlaps don't smear)
  verb     like needle but Jaccard over targets UNION verbs - tests whether
           adding actions sharpens or blurs the gold

Per gold: R@5(any rel>0), R@5(perfect rel=1), MRR-to-perfect, nDCG@10,
plus a per-query random baseline (10 shuffles) and Spearman correlation
between SurgMotion cosine and graded gold across the whole pool.

fps note: CholecT45 labels are 1 fps (frame col = 0-based second), and bank
clip windows are in seconds, so second f <-> frame f.
"""
import json
import math
import os
import random
import sys
from collections import Counter

import numpy as np

BEN = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(BEN, "retrieval_cache")
sys.path.insert(0, BEN)

from eval_retrieval import (load_bank, load_triplets, clip_triplet_sets,
                            ndcg_at_k)

rng = random.Random(7)

bank = load_bank()
triplets = load_triplets()
cands = clip_triplet_sets(bank, triplets)
ids = [c["id"] for c in cands]

# per clip: frame-index window -> list of (frozenset(G), frozenset(I), frozenset(V))
clip_frames = {}
for c in cands:
    vid = c["vid"]
    fr_map = triplets.get(vid, {}).get("frames", {})
    fl = []
    for f in range(int(c["s"]), int(c["e"])):
        t = fr_map.get(f)
        if t:
            fl.append((frozenset(t[1]), frozenset(t[0]), frozenset(t[2])))
    clip_frames[c["id"]] = fl
print(f"frames inside clip windows: {sum(len(v) for v in clip_frames.values())}")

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


def golds(k):
    zv, fr = k.split(":")
    qt = triplets.get(zv, {}).get("frames", {}).get(int(fr))
    if not qt:
        return None
    qI, qG, qV = frozenset(qt[0]), frozenset(qt[1]), frozenset(qt[2])
    agg, needle, verb = {}, {}, {}
    for c in cands:
        if c["n_hit"] == 0:
            continue
        cid = c["id"]
        if qG:
            agg[cid] = jacc(qG, frozenset(c["G"]))
        else:
            agg[cid] = jacc(qI, frozenset(c["I"]))
        b = n = v = 0.0
        for fg, fi, fv in clip_frames[cid]:
            r = jacc(qG, fg) if qG else jacc(qI, fi)
            if r > n:
                n = r
            if qG or qV:
                r2 = jacc(qG | qV, fg | fv)
            else:
                r2 = jacc(qI | qV, fi | fv)
            if r2 > v:
                v = r2
        needle[cid] = n
        verb[cid] = v
    out = {}
    for name, g in (("agg", agg), ("needle", needle), ("verb", verb)):
        if any(x > 0 for x in g.values()):
            out[name] = g
    return out or None


def rank_visual(k):
    qv = np.array(emb[k])
    sc = [(float(np.dot(qv, bemb[i])), i) for i in ids if i in bemb]
    sc.sort(key=lambda x: -x[0])
    return [i for _, i in sc], dict((i, s) for s, i in sc)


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


METRICS = ("r5", "r5p", "mrrp", "ndcg")
res = {g: {m: {"s": 0.0, "n": 0} for m in METRICS} for g in ("agg", "needle", "verb")}
rnd = {g: {m: {"s": 0.0, "n": 0} for m in ("r5", "r5p", "ndcg")} for g in res}
spear = {g: {"s": 0.0, "n": 0} for g in res}
lift10 = {g: {"s": 0.0, "n": 0} for g in res}
nperf = {g: [] for g in res}
nq = 0
gsets = Counter()

for k in sorted(keys):
    gg = golds(k)
    if not gg:
        continue
    nq += 1
    zv, fr = k.split(":")
    qt = triplets[zv]["frames"][int(fr)]
    gsets[frozenset(qt[1]) or frozenset(qt[0])] += 1
    rl, sc = rank_visual(k)
    shuf = rng.sample(ids, len(ids))
    for g, rel in gg.items():
        R = res[g]
        R["r5"]["s"] += any(rel.get(c, 0) > 0 for c in rl[:5])
        R["r5"]["n"] += 1
        R["r5p"]["s"] += any(rel.get(c, 0) >= 0.999 for c in rl[:5])
        R["r5p"]["n"] += 1
        R["mrrp"]["s"] += next((1 / (i + 1) for i, c in enumerate(rl)
                                if rel.get(c, 0) >= 0.999), 0.0)
        R["mrrp"]["n"] += 1
        R["ndcg"]["s"] += ndcg_at_k(rl, rel)
        R["ndcg"]["n"] += 1
        spear[g]["s"] += spearman([(sc.get(i, 0.0), rel.get(i, 0.0))
                                   for i in ids])
        spear[g]["n"] += 1
        top = sum(rel.get(c, 0) for c in rl[:10]) / 10.0
        pmean = sum(rel.values()) / len(rel)
        lift10[g]["s"] += top - pmean
        lift10[g]["n"] += 1
        nperf[g].append(sum(1 for v in rel.values() if v >= 0.999))
        Rd = rnd[g]
        for _ in range(10):
            rlm = rng.sample(ids, len(ids))
            Rd["r5"]["s"] += any(rel.get(c, 0) > 0 for c in rlm[:5])
            Rd["r5"]["n"] += 1
            Rd["r5p"]["s"] += any(rel.get(c, 0) >= 0.999 for c in rlm[:5])
            Rd["r5p"]["n"] += 1
            Rd["ndcg"]["s"] += ndcg_at_k(rlm, rel)
            Rd["ndcg"]["n"] += 1

print(f"eval queries: {nq}\n")
print(f"{'gold':7s} | surgmotion: {'R@5any':>6s} {'R@5perf':>7s} {'MRRp':>6s} "
      f"{'nDCG':>6s} | random: {'R@5any':>6s} {'R@5perf':>7s} {'nDCG':>6s} | "
      f"{'spearman':>8s} {'top10-lift':>10s}")
for g in res:
    sv = {m: res[g][m]["s"] / max(res[g][m]["n"], 1) for m in METRICS}
    rv = {m: rnd[g][m]["s"] / max(rnd[g][m]["n"], 1)
          for m in ("r5", "r5p", "ndcg")}
    sp = spear[g]["s"] / max(spear[g]["n"], 1)
    lf = lift10[g]["s"] / max(lift10[g]["n"], 1)
    print(f"{g:7s} | {sv['r5']:14.3f} {sv['r5p']:7.3f} {sv['mrrp']:6.3f} "
          f"{sv['ndcg']:6.3f} | {rv['r5']:15.3f} {rv['r5p']:7.3f} "
          f"{rv['ndcg']:6.3f} | {sp:8.3f} {lf:10.3f}")

print("\nperfect clips per query (rel=1.0):")
for g in res:
    a = nperf[g]
    if a:
        one = sum(1 for x in a if x == 1) / len(a)
        print(f"  {g:7s} mean {sum(a)/len(a):7.2f}  median {sorted(a)[len(a)//2]:4d}  "
              f"exactly-one {one*100:5.1f}%")

print("\ntop query-side label sets (frozenset -> count):")
for g, cN in gsets.most_common(8):
    print(f"  {sorted(g)}: {cN}")

json.dump({"n": nq,
           "results": {g: {m: res[g][m]["s"] / max(res[g][m]["n"], 1)
                           for m in METRICS} for g in res},
           "random": {g: {m: rnd[g][m]["s"] / max(rnd[g][m]["n"], 1)
                          for m in ("r5", "r5p", "ndcg")} for g in rnd},
           "spearman": {g: spear[g]["s"] / max(spear[g]["n"], 1) for g in spear},
           "top10_lift": {g: lift10[g]["s"] / max(lift10[g]["n"], 1)
                          for g in lift10}},
          open(os.path.join(CACHE, "audit_track1.json"), "w"), indent=1)
