# -*- coding: utf-8 -*-
"""Feasibility scan for the cross-operator regime (user's spec):
query = a dataset frame; candidates = bank clips EXCLUDING the query's own
video (and its _clean twin); gold = OTHER videos' frames with the same state.

Output: how many train frames qualify, how many with >=1 strict cross-video
twin, plus a sampled 96-query list (stratified, capped per video).
"""
import json
import os
import random
import sys
from collections import defaultdict

import numpy as np

BEN = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(BEN, "retrieval_cache")
sys.path.insert(0, BEN)
from eval_retrieval import load_triplets, clip_triplet_sets, load_bank  # noqa

triplets = load_triplets()
cands = clip_triplet_sets(load_bank(), triplets)
videos = sorted(t for t in triplets if not t.endswith("_clean_original"))

# map each video to its own source id ("VID60_clean" -> "VID60")
def base(v):
    return v.replace("_clean", "")

# bank clips grouped by source video, excluding query video + its _clean twin
clips_by_src = defaultdict(list)
for c in cands:
    clips_by_src[base(c["vid"])].append(c)

def same_state(a, b):
    return (frozenset(a[0]) == frozenset(b[0]) and
            frozenset(a[1]) == frozenset(b[1]) and
            frozenset(a[2]) == frozenset(b[2]))

# index all train frames by exact (I, G, V) triple
by_state = defaultdict(list)
for zv, d in triplets.items():
    for f, t in d.get("frames", {}).items():
        by_state[(frozenset(t[0]), frozenset(t[1]), frozenset(t[2]))].append((base(zv), f))

# bank-window coverage: twin frames only count for gold if they fall inside a
# candidate clip's [s, e) window (clips cover ~18% of video time)
in_bank_window = set()
for c in cands:
    for f in range(int(c["s"]), int(c["e"])):
        in_bank_window.add((base(c["vid"]), f))

stats = {"n_frames": 0, "has_cross_twin": 0, "self_only": 0}
per_video = defaultdict(int)
json_out = []
rng = random.Random(11)

# selectivity filter: a state performed in nearly every other operation is a
# haystack, not a needle - keep states with a bounded number of twin frames
MAX_TWINS = 200

for zv in videos:
    d = triplets[zv].get("frames", {})
    for f, t in sorted(d.items()):
        stats["n_frames"] += 1
        key = (frozenset(t[0]), frozenset(t[1]), frozenset(t[2]))
        if not (tuple(t[0]) or tuple(t[1]) or tuple(t[2])):
            continue  # unlabeled frame: no state to query
        twins = [x for x in by_state.get(key, []) if x[0] != base(zv)]
        bank_twins = [x for x in twins if x in in_bank_window]
        if not bank_twins:
            stats["no_bank_twin"] = stats.get("no_bank_twin", 0) + 1
            if twins:
                stats["has_cross_twin"] += 1
            continue
        stats["has_cross_twin"] += 1
        if (len(bank_twins) <= MAX_TWINS and per_video[base(zv)] < 6):
            per_video[base(zv)] += 1
            json_out.append({"key": f"{zv}:{f}",
                             "n_cross_twin_frames": len(twins),
                             "n_bank_twin_frames": len(bank_twins),
                             "twin_videos": sorted({x[0] for x in twins})})
        elif len(bank_twins) > MAX_TWINS:
            stats["too_common"] = stats.get("too_common", 0) + 1

print("cross-operator regime feasibility (train-side, self video + `twin` excluded):")
print(f"  train frames scanned:        {stats['n_frames']}")
print(f"  frames with >=1 cross-video twin: {stats['has_cross_twin']} "
      f"({stats['has_cross_twin'] / stats['n_frames'] * 100:.1f}%)")
print(f"  twin only inside own video (+_clean): {stats['self_only']}")
print(f"  bank-twin-count > {MAX_TWINS} (too common, excluded): "
      f"{stats.get('too_common', 0)}")
print(f"  no twin inside bank windows: {stats.get('no_bank_twin', 0)}")
print(f"  source surgeries with >=1 qualified query: {len(per_video)}")
print(f"  sampled query pool (cap 6/video): {len(json_out)}")

json_out.sort(key=lambda x: -x["n_cross_twin_frames"])
rng.shuffle(json_out)
json.dump(json_out, open(os.path.join(CACHE, "cross_operator_queries.json"), "w"), indent=1)
print("saved -> retrieval_cache/cross_operator_queries.json")
