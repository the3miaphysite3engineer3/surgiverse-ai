# -*- coding: utf-8 -*-
"""Eval test of the train-tuned routing policy (no eval gold in tuning).

Policies (weights chosen on train queries in tune_fusion.py):
  text-only   w=0   (train: T2 nDCG 0.800, best for the question task)
  equal       w=0.5 (naive fusion baseline)
  visual-only w=1   (train: T1 nDCG 0.495, best for the visual task)
  routed      task-conditional: w=0 when scoring the question task,
              w=1 when scoring the visual task (deployment routes by need)

Eval set: the 117 shared queries (frame + question), both golds.
"""
import json
import math
import os
import random
import re
import sys

import numpy as np

BEN = r"C:\Users\HP DRAGONFLY\Downloads\SurgiVerse\ai\surgvideorag\benchmarks"
CACHE = os.path.join(BEN, "retrieval_cache")
sys.path.insert(0, BEN)

import template_index as ti  # noqa: E402
from eval_retrieval import (load_bank, load_triplets, load_eval_qas,
                            clip_triplet_sets, clip_keyframe_qas,
                            tokenize, BM25, ndcg_at_k, recall_at_k, mrr)

bank = load_bank()
triplets = load_triplets()
cands = clip_triplet_sets(bank, triplets)
ids = [c["id"] for c in cands]
cand_tsets = [set(c["templates"]) for c in
              json.load(open(os.path.join(CACHE, "track2_cand.json")))]
cand_qas = [clip_keyframe_qas(r) for r in bank]

bemb = {}
for r in bank:
    try:
        v = np.array([float(x) for x in
                      r["embedding"].strip("[]").split(",")])
        bemb[r["id"]] = v / (np.linalg.norm(v) + 1e-9)
    except Exception:
        continue
bm = BM25([tokenize(c["doc"]) for c in
           json.load(open(os.path.join(CACHE, "track2_cand.json")))])

d = np.load(os.path.join(CACHE, "surgmotion_q_120.npz"), allow_pickle=True)
keys = json.loads(str(d["keys"]))
emb = json.loads(str(d["emb"]))

by_frame = {}
for q in load_eval_qas():
    by_frame.setdefault((q["vid"], q["frame"]), []).append(q)
queries = []
for k in sorted(keys):
    zv, fr = k.split(":")
    qs = by_frame.get((zv, int(fr)))
    if qs:
        queries.append((k, random.Random(3).choice(qs)))


def rank_text(q):
    t = ti.mask(q)
    sc_bm = bm.score_all(tokenize(q))
    order_bm = sorted(range(len(ids)), key=lambda i: -sc_bm[i])
    sc_t = [len(ts & {t}) / math.sqrt(max(len(ts), 1)) for ts in cand_tsets]
    order_t = sorted(range(len(ids)), key=lambda i: -sc_t[i])
    s = {}
    for rl in (order_bm, order_t):
        for i, idx in enumerate(rl[:100]):
            s[ids[idx]] = s.get(ids[idx], 0) + 1.0 / (60 + i + 1)
    return [cid for cid, _ in sorted(s.items(), key=lambda x: -x[1])]


def rank_visual(k):
    qv = np.array(emb[k])
    sc = [(float(np.dot(qv, bemb[i])), i) for i in ids if i in bemb]
    return [i for _, i in sorted(sc, key=lambda x: -x[0])]


def weighted_fuse(rv, rt, w, k=60):
    s = {}
    for i, cid in enumerate(rv[:100]):
        s[cid] = s.get(cid, 0) + w / (k + i + 1)
    for i, cid in enumerate(rt[:100]):
        s[cid] = s.get(cid, 0) + (1 - w) / (k + i + 1)
    return [cid for cid, _ in sorted(s.items(), key=lambda x: -x[1])]


def gold_t2(q):
    t = ti.mask(q["q"])
    if len(t) <= 5:
        return None
    a_norm = re.sub(r"\s+", " ", (q["a"] or "").lower().strip())
    rel = {}
    for j in range(len(ids)):
        if t in cand_tsets[j]:
            same = any(ti.mask(qq) == t and
                       re.sub(r"\s+", " ", aa.lower().strip()) == a_norm
                       for _, _, qq, aa in cand_qas[j])
            rel[ids[j]] = 1.0 if same else 0.5
    return rel if any(v > 0 for v in rel.values()) else None


def gold_t1(k):
    zv, fr = k.split(":")
    qt = triplets.get(zv, {}).get("frames", {}).get(int(fr))
    if not qt:
        return None
    rel = {}
    for c in cands:
        if c["n_hit"] == 0:
            continue
        gq, gc = qt[1], c["G"]
        if gq:
            u = len(gq | gc)
            rel[c["id"]] = (len(gq & gc) / u) if u else 0.0
        else:
            u = len(qt[0] | c["I"])
            rel[c["id"]] = (len(qt[0] & c["I"]) / u) if u else 0.0
    return rel if any(v > 0 for v in rel.values()) else None


rt_cache, rv_cache = {}, {}
methods = {
    "text-only  (w=0, train-tuned)": lambda k, q, task: rank_text(q["q"]),
    "equal       (w=0.5)": lambda k, q, task: weighted_fuse(
        rv_cache.setdefault(k, rank_visual(k)),
        rt_cache.setdefault(q["q"], rank_text(q["q"])), 0.5),
    "visual-only (w=1, train-tuned)": lambda k, q, task: rank_visual(k),
    "routed (task-cond.)": lambda k, q, task: (
        rank_text(q["q"]) if task == "T2" else rank_visual(k)),
}

rows = {m: {"T2": [0.0] * 4, "T1": [0.0] * 4} for m in methods}
n_t2 = n_t1 = 0
for k, q in queries:
    g2, g1 = gold_t2(q), gold_t1(k)
    for m, fn in methods.items():
        if g2:
            rl = fn(k, q, "T2")
            a = rows[m]["T2"]
            a[0] += recall_at_k(rl, g2, 5)
            a[1] += mrr(rl, g2)
            a[2] += next((1 / (i + 1) for i, cid in enumerate(rl)
                          if g2.get(cid, 0) >= 0.999), 0.0)
            a[3] += ndcg_at_k(rl, g2)
        if g1:
            rl = fn(k, q, "T1")
            a = rows[m]["T1"]
            a[0] += recall_at_k(rl, g1, 5)
            a[1] += mrr(rl, g1)
            a[3] += ndcg_at_k(rl, g1)
    if g2:
        n_t2 += 1
    if g1:
        n_t1 += 1

print(f"eval queries: {n_t2} with question gold, {n_t1} with visual gold\n")
print(f"{'policy':32s} {'gold':5s} {'R@5':>6s} {'MRR':>6s} {'MRR-s':>6s} "
      f"{'nDCG@10':>8s}")
for m in methods:
    for g, n in (("T2", max(n_t2, 1)), ("T1", max(n_t1, 1))):
        a = rows[m][g]
        ms = f"{a[2]/n:6.3f}" if g == "T2" else f"{'-':>6s}"
        print(f"{m:32s} {g:5s} {a[0]/n:6.3f} {a[1]/n:6.3f} {ms} "
              f"{a[3]/n:8.3f}")
