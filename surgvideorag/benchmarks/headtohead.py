# -*- coding: utf-8 -*-
"""Head-to-head: deployed RRF (question->clip) vs frozen SurgMotion
(frame->clip), on the SAME queries, scored against BOTH golds.

Queries: eval frames that have both a SurgMotion embedding and QA questions
(1 question sampled per frame, seed 3).
Golds:
  T2 gold: same template+answer = 1.0, same template = 0.5
  T1 gold: target-Jaccard (instrument fallback) between frame and clip
Methods: rrf(bm25+template) ranks from question text only;
         surgmotion ranks from the frame embedding only.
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
                            tokenize, BM25, TFIDF,
                            recall_at_k, mrr, ndcg_at_k)


def main():
    bank = load_bank()
    triplets = load_triplets()
    cands = clip_triplet_sets(bank, triplets)
    ids = [c["id"] for c in cands]

    cand = json.load(open(os.path.join(CACHE, "track2_cand.json")))
    cand_tsets = [set(c["templates"]) for c in cand]
    cand_qas = [clip_keyframe_qas(r) for r in bank]
    bm = BM25([tokenize(c["doc"]) for c in cand])
    tf = TFIDF([tokenize(c["doc"]) for c in cand])

    d = np.load(os.path.join(CACHE, "surgmotion_q_120.npz"), allow_pickle=True)
    keys = json.loads(str(d["keys"]))
    emb = json.loads(str(d["emb"]))
    bemb = {}
    for r in bank:
        try:
            v = np.array([float(x) for x in
                          r["embedding"].strip("[]").split(",")])
            bemb[r["id"]] = v / (np.linalg.norm(v) + 1e-9)
        except Exception:
            continue

    # one question per embedded frame (seed 3)
    by_frame = {}
    for q in load_eval_qas():
        by_frame.setdefault((q["vid"], q["frame"]), []).append(q)
    queries = []
    for k in sorted(keys):
        zv, fr = k.split(":")
        qs = by_frame.get((zv, int(fr)))
        if qs:
            queries.append((k, random.Random(3).choice(qs)))
    print(f"head-to-head queries: {len(queries)} (frames with QA + embedding)")

    def rank_rrf(q):
        t = ti.mask(q)
        sc_bm = bm.score_all(tokenize(q))
        order_bm = sorted(range(len(cand)), key=lambda i: -sc_bm[i])
        sc_t = [len(ts & {t}) / math.sqrt(max(len(ts), 1))
                for ts in cand_tsets]
        order_t = sorted(range(len(cand)), key=lambda i: -sc_t[i])
        s = {}
        for rl in (order_bm, order_t):
            for i, idx in enumerate(rl[:100]):
                s[ids[idx]] = s.get(ids[idx], 0) + 1.0 / (60 + i + 1)
        return [cid for cid, _ in sorted(s.items(), key=lambda x: -x[1])]

    def rank_surg(k):
        qv = np.array(emb[k])
        sc = [(float(np.dot(qv, bemb[i])), i) for i in ids if i in bemb]
        return [i for _, i in sorted(sc, key=lambda x: -x[0])]

    def rank_rand(k):
        return random.Random(hash(k) & 0xFFFF).sample(ids, len(ids))

    def gold_t2(q):
        t = ti.mask(q["q"])
        a_norm = re.sub(r"\s+", " ", (q["a"] or "").lower().strip())
        rel = {}
        for i, c in enumerate(cand):
            if t in cand_tsets[i]:
                same = any(ti.mask(qq) == t and
                           re.sub(r"\s+", " ", aa.lower().strip()) == a_norm
                           for _, _, qq, aa in cand_qas[i])
                rel[c["id"]] = 1.0 if same else 0.5
        return rel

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
        return rel

    def rank_fuse(k, q):
        r1 = rank_surg(k)
        r2 = rank_rrf(q)
        s = {}
        for rl in (r1, r2):
            for i, cid in enumerate(rl[:100]):
                s[cid] = s.get(cid, 0) + 1.0 / (60 + i + 1)
        return [cid for cid, _ in sorted(s.items(), key=lambda x: -x[1])]

    acc = {m: {"t2": [0.0] * 4, "t1": [0.0] * 4, "n_t2": 0, "n_t1": 0}
           for m in ("rrf", "surgmotion", "fuse", "random")}

    for k, q in queries:
        g2 = gold_t2(q)
        g1 = gold_t1(k)
        rl_fuse = rank_fuse(k, q["q"])
        if g2 and any(v > 0 for v in g2.values()):
            for name, rl in (("rrf", rank_rrf(q["q"])),
                             ("surgmotion", rank_surg(k)),
                             ("fuse", rl_fuse),
                             ("random", rank_rand(k))):
                a = acc[name]["t2"]
                a[0] += recall_at_k(rl, g2, 5)
                a[1] += mrr(rl, g2)
                ms = next((1 / (i + 1) for i, cid in enumerate(rl)
                           if g2.get(cid, 0) >= 0.999), 0.0)
                a[2] += ms
                a[3] += ndcg_at_k(rl, g2)
            acc["rrf"]["n_t2"] += 1
        if g1 and any(v > 0 for v in g1.values()):
            for name, rl in (("rrf", rank_rrf(q["q"])),
                             ("surgmotion", rank_surg(k)),
                             ("fuse", rl_fuse),
                             ("random", rank_rand(k))):
                a = acc[name]["t1"]
                a[0] += recall_at_k(rl, g1, 5)
                a[1] += mrr(rl, g1)
                a[2] += 0.0
                a[3] += ndcg_at_k(rl, g1)
            acc["surgmotion"]["n_t1"] += 1

    n_t2 = max(acc["rrf"]["n_t2"], 1)
    n_t1 = max(acc["surgmotion"]["n_t1"], 1)
    print(f"\n{'method':12s} {'gold':6s} {'R@5':>6s} {'MRR':>6s} "
          f"{'MRR-s':>6s} {'nDCG@10':>8s}   n")
    for m in ("rrf", "surgmotion", "fuse", "random"):
        a2 = acc[m]["t2"]
        a1 = acc[m]["t1"]
        print(f"{m:12s} {'T2':6s} {a2[0]/n_t2:6.3f} {a2[1]/n_t2:6.3f} "
              f"{a2[2]/n_t2:6.3f} {a2[3]/n_t2:8.3f}   {acc['rrf']['n_t2']}")
        print(f"{m:12s} {'T1':6s} {a1[0]/n_t1:6.3f} {a1[1]/n_t1:6.3f} "
              f"{'-':>6s} {a1[3]/n_t1:8.3f}   {acc['surgmotion']['n_t1']}")


if __name__ == "__main__":
    main()
