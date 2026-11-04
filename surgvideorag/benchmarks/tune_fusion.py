# -*- coding: utf-8 -*-
"""Tune the text/visual fusion weight on TRAIN-side queries only.

Queries: bank clips' own keyframe QAs (question + the clip's frozen embedding).
Self-clip excluded from candidates and gold. Two golds, same definitions as
the eval: T2 (same template+answer = 1.0, same template = 0.5) and T1
(target-Jaccard triplet overlap). Objective: mean nDCG@10 over both golds.

Outputs the chosen w to retrieval_cache/fusion_weight.json.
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
from eval_retrieval import (load_bank, load_triplets, clip_triplet_sets,
                            clip_keyframe_qas, tokenize, BM25, TFIDF,
                            ndcg_at_k, recall_at_k)

bank = load_bank()
triplets = load_triplets()
cands = clip_triplet_sets(bank, triplets)
ids = [c["id"] for c in cands]
cand_qas = [clip_keyframe_qas(r) for r in bank]
cand_tsets = [set(ti.mask(q) for _, _, q, _ in qas if len(ti.mask(q)) > 5)
              for qas in cand_qas]

bemb = {}
for r in bank:
    try:
        v = np.array([float(x) for x in
                      r["embedding"].strip("[]").split(",")])
        bemb[r["id"]] = v / (np.linalg.norm(v) + 1e-9)
    except Exception:
        continue

# corpus for BM25 (candidates, self not special - text ranking is global)
cand_docs = json.load(open(os.path.join(CACHE, "track2_cand.json")))
bm = BM25([tokenize(c["doc"]) for c in cand_docs])
emb_matrix = {i: bemb[i] for i in ids if i in bemb}

# ---- build train tuning queries: one keyframe QA per bank clip
queries = []
for i, qas in enumerate(cand_qas):
    if not qas or ids[i] not in bemb:
        continue
    q = random.Random(1000 + i).choice(qas)  # (vid, frame, question, answer)
    queries.append({"self": ids[i], "q": q[2], "a": q[3]})
print(f"train tuning queries: {len(queries)}")


def gold_t2(qtext, ans, self_id):
    t = ti.mask(qtext)
    if len(t) <= 5:
        return None
    a_norm = re.sub(r"\s+", " ", ans.lower().strip())
    rel = {}
    for j in range(len(ids)):
        cid = ids[j]
        if cid == self_id:
            continue
        if t in cand_tsets[j]:
            same = any(ti.mask(qq) == t and
                       re.sub(r"\s+", " ", aa.lower().strip()) == a_norm
                       for _, _, qq, aa in cand_qas[j])
            rel[cid] = 1.0 if same else 0.5
    return rel or None


def gold_t1(self_id):
    self_c = next(c for c in cands if c["id"] == self_id)
    rel = {}
    for c in cands:
        if c["id"] == self_id or c["n_hit"] == 0:
            continue
        gq, gc = self_c["G"], c["G"]
        if gq:
            u = len(gq | gc)
            rel[c["id"]] = (len(gq & gc) / u) if u else 0.0
        else:
            u = len(self_c["I"] | c["I"])
            rel[c["id"]] = (len(self_c["I"] & c["I"]) / u) if u else 0.0
    return rel or None


def text_ranks(qtext):
    t = ti.mask(qtext)
    sc_bm = bm.score_all(tokenize(qtext))
    order_bm = sorted(range(len(ids)), key=lambda i: -sc_bm[i])
    sc_t = [len(ts & {t}) / math.sqrt(max(len(ts), 1)) for ts in cand_tsets]
    order_t = sorted(range(len(ids)), key=lambda i: -sc_t[i])

    def to_list(order):
        return [ids[i] for i in order]
    return to_list(order_bm), to_list(order_t)


def visual_rank(self_id):
    qv = emb_matrix[self_id]
    sc = [(float(np.dot(qv, v)), i) for i, v in emb_matrix.items()
          if i != self_id]
    return [i for _, i in sorted(sc, key=lambda x: -x[0])]


def weighted_fuse(rv, rt, w, k=60):
    s = {}
    for i, cid in enumerate(rv[:100]):
        s[cid] = s.get(cid, 0) + w / (k + i + 1)
    for i, cid in enumerate(rt[:100]):
        s[cid] = s.get(cid, 0) + (1 - w) / (k + i + 1)
    return [cid for cid, _ in sorted(s.items(), key=lambda x: -x[1])]


# precompute per-query rank lists + golds
prepared = []
for qu in queries:
    g2 = gold_t2(qu["q"], qu["a"], qu["self"])
    g1 = gold_t1(qu["self"])
    if not (g2 and any(v > 0 for v in g2.values())):
        continue
    rb, rt_ = text_ranks(qu["q"])
    rt_ = [x for x in rt_ if x != qu["self"]]
    rb = [x for x in rb if x != qu["self"]]
    rv = visual_rank(qu["self"])
    prepared.append({"g2": g2, "g1": g1, "rb": rb, "rt": rt_, "rv": rv})
print(f"judgeable train queries: {len(prepared)}")

sweep = sorted([0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0])
print(f"\n{'w(visual)':>9s} {'T2 nDCG':>8s} {'T1 nDCG':>8s} {'mean':>7s}")
best, best_w = -1.0, 0.5
for w in sweep:
    t2s = t1s = 0.0
    for p in prepared:
        rl = weighted_fuse(p["rv"], p["rt"] if w < 1.0 else [], w) \
            if w > 0 else p["rt"]
        if w <= 0:
            rl = p["rt"]
        elif w >= 1:
            rl = p["rv"]
        else:
            rl = weighted_fuse(p["rv"], p["rt"], w)
        t2s += ndcg_at_k(rl, p["g2"])
        t1s += ndcg_at_k(rl, p["g1"])
    t2s /= len(prepared)
    t1s /= len(prepared)
    mean = (t2s + t1s) / 2
    print(f"{w:9.2f} {t2s:8.3f} {t1s:8.3f} {mean:7.3f}")
    if mean > best:
        best, best_w = mean, w

print(f"\nchosen w(visual) = {best_w} (mean nDCG {best:.3f})")
json.dump({"w_visual": best_w,
           "tuned_on": "bank keyframe QAs (train side, self excluded)",
           "n_train_queries": len(prepared)},
          open(os.path.join(CACHE, "fusion_weight.json"), "w"), indent=1)
