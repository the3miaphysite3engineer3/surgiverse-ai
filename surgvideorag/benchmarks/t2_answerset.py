# -*- coding: utf-8 -*-
"""T2 improvement: answer-set voting.

Each template's train top-8 answers (template_index.json, train split only)
define an answer prior. A candidate clip whose keyframe QAs - at the SAME
template - give one of those frequent train answers is more likely to be
answer-consistent with an eval query of that template. This attacks the
measured answer-blindness of text matching (RRF 0.587 nDCG vs oracle 0.841)
using ONLY train-side statistics.

Methods added:
  answerset            ranks clips by weighted overlap with the template's
                       train answer prior (covered queries only)
  rrf3                 RRF over bm25 + template + answerset
                       (falls back to rrf2 when the template has no index
                       entry)
Evaluated on the same 2,000-query set, same gold as stage_track2.
"""
import json
import math
import os
import random
import re
import sys
from collections import Counter

BEN = r"C:\Users\HP DRAGONFLY\Downloads\SurgiVerse\ai\surgvideorag\benchmarks"
CACHE = os.path.join(BEN, "retrieval_cache")
sys.path.insert(0, BEN)

import template_index as ti  # noqa: E402
from eval_retrieval import (load_bank, load_eval_qas, clip_keyframe_qas,
                            tokenize, BM25, recall_at_k, mrr, ndcg_at_k)

bank = load_bank()
cand_docs = json.load(open(os.path.join(CACHE, "track2_cand.json")))
ids = [c["id"] for c in cand_docs]
cand_qas = [clip_keyframe_qas(r) for r in bank]
cand_tsets = [set(c["templates"]) for c in cand_docs]
# per clip: template -> set of normalized answers at that template
cand_tans = []
for qas in cand_qas:
    d = {}
    for _, _, q, a in qas:
        t = ti.mask(q)
        if len(t) > 5:
            d.setdefault(t, set()).add(
                re.sub(r"\s+", " ", a.lower().strip()))
    cand_tans.append(d)

TPL = json.load(open(os.path.join(BEN, "template_index.json")))
bm = BM25([tokenize(c["doc"]) for c in cand_docs])


def norm_ans(a):
    return re.sub(r"\s+", " ", (a or "").lower().strip())


def answerset_scores(qtext):
    """weighted overlap with the template's train answer prior."""
    t = ti.mask(qtext)
    e = TPL.get(t)
    if not e or not e.get("top"):
        return None
    tot = sum(c for _, c in e["top"]) or 1
    prior = {norm_ans(a): c / tot for a, c in e["top"]}
    sc = []
    for j in range(len(ids)):
        s = 0.0
        ans = cand_tans[j].get(t)
        if ans:
            s = sum(w for a, w in prior.items() if a in ans)
        sc.append(s)
    return sc


def rrf_lists(lists, k=60):
    s = Counter()
    for rl in lists:
        for i, cid in enumerate(rl[:100]):
            s[cid] += 1.0 / (k + i + 1)
    return [cid for cid, _ in s.most_common()]


def rank_bm25(qtext):
    sc = bm.score_all(tokenize(qtext))
    order = sorted(range(len(ids)), key=lambda i: -sc[i])
    return [ids[i] for i in order]


def rank_template(qtext):
    t = ti.mask(qtext)
    sc = [len(ts & {t}) / math.sqrt(max(len(ts), 1)) for ts in cand_tsets]
    order = sorted(range(len(ids)), key=lambda i: -sc[i])
    return [ids[i] for i in order]


def rank_rrf2(qtext):
    return rrf_lists([rank_bm25(qtext), rank_template(qtext)])


def rank_answerset(qtext):
    sc = answerset_scores(qtext)
    if sc is None:
        return None
    order = sorted(range(len(ids)), key=lambda i: -sc[i])
    return [ids[i] for i in order]


def rank_rrf3(qtext):
    a = rank_answerset(qtext)
    if a is None:
        return rank_rrf2(qtext)
    return rrf_lists([rank_bm25(qtext), rank_template(qtext), a])


# ---- same queries, same gold as stage_track2
queries = load_eval_qas()
queries = random.Random(2).sample(queries, min(2000, len(queries)))

rels = {}
cov_idx = 0
for q in queries:
    t = ti.mask(q["q"])
    if len(t) <= 5:
        continue
    a_norm = norm_ans(q["a"])
    rel = {}
    for j in range(len(ids)):
        if t in cand_tsets[j]:
            same = any(ti.mask(qq) == t and norm_ans(aa) == a_norm
                       for _, _, qq, aa in cand_qas[j])
            rel[ids[j]] = 1.0 if same else 0.5
    if any(v > 0 for v in rel.values()):
        rels[q["q"]] = rel
        if TPL.get(t):
            cov_idx += 1
print(f"judgeable: {len(rels)} | with template-index entry: {cov_idx}")

methods = {
    "random": lambda q: random.Random(hash(q) & 0xFFFF).sample(ids, len(ids)),
    "bm25": rank_bm25,
    "rrf2 (deployed)": rank_rrf2,
    "answerset": rank_answerset,
    "rrf3 (bm25+tpl+ans)": rank_rrf3,
}

results = {}
for name, fn in methods.items():
    rows = {"r5": 0.0, "mrr": 0.0, "mrrs": 0.0, "ndcg": 0.0}
    n = 0
    for qtext, rel in rels.items():
        rl = fn(qtext)
        if rl is None:
            continue
        rows["r5"] += recall_at_k(rl, rel, 5)
        rows["mrr"] += mrr(rl, rel)
        rows["mrrs"] += next((1 / (i + 1) for i, cid in enumerate(rl)
                              if rel.get(cid, 0) >= 0.999), 0.0)
        rows["ndcg"] += ndcg_at_k(rl, rel)
        n += 1
    if n:
        results[name] = {k: v / n for k, v in rows.items()} | {"n": n}
        r = results[name]
        print(f"  {name:22s} R@5 {r['recall@5'] if False else r['r5']:.3f} "
              f"| MRR {r['mrr']:.3f} | MRR-s {r['mrrs']:.3f} "
              f"| nDCG@10 {r['ndcg']:.3f}  (n={n})")

json.dump(results, open(os.path.join(CACHE, "results_t2_answerset.json"),
                        "w"), indent=1)
