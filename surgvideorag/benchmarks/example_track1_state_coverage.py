# -*- coding: utf-8 -*-
"""Is VID79:3066's state {bipolar, cystic_plate, coagulate} present in training?
Counts every train frame with that exact state, and lists the clips containing it."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__))))
from eval_retrieval import load_triplets, clip_triplet_sets, load_bank  # noqa

triplets = load_triplets()
cands = clip_triplet_sets(load_bank(), triplets)

QUERY = (frozenset(["bipolar"]), frozenset(["cystic_plate"]), frozenset(["coagulate"]))
qI, qG, qV = QUERY

hits = []
for zv, d in triplets.items():
    for f, t in d.get("frames", {}).items():
        if qG <= frozenset(t[1]) and qV <= frozenset(t[2]) and qI <= frozenset(t[0]):
            hits.append((zv, f))

print(f"train frames with EXACTLY-inclusive state {sorted(qG)} x {sorted(qV)} x {sorted(qI)}: "
      f"{len(hits)} frames")
clips = []
for c in cands:
    for zv, f in hits:
        if zv == c["vid"] and int(c["s"]) <= f < int(c["e"]):
            clips.append(c["id"] if c["id"] not in clips else c["id"])
            break
print(f"train CLIPS containing one of those frames: {sorted(set(clips))}")

# also: how common is the state looser-red (targets+verb, any instrument)?
loose = [(zv, f) for zv, d in triplets.items() for f, t in d.get("frames", {}).items()
         if qG <= frozenset(t[1]) and qV <= frozenset(t[2])]
print(f"looser version (cystic_plate + coagulate, any instrument): {len(loose)} frames")
