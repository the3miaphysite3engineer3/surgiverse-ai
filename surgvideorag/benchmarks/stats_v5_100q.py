# -*- coding: utf-8 -*-
"""v5-100Q vs v4-100Q paired report (identical question sets, seed 7).

Usage:  python stats_v5_100q.py [--with-judge]
Judge/lenient columns only fill in after judge_semantic.py has run on the
v5_100q output; the script degrades gracefully without them.
"""
import argparse
import io
import json
import os
from collections import Counter

BEN = os.path.dirname(os.path.abspath(__file__))
P_V5 = os.path.join(BEN, "visual_ssgqa_v5_100q.jsonl")
P_V4 = os.path.join(BEN, "visual_ssgqa_100q.jsonl")
P_J = os.path.join(BEN, "judged_semantic_v5_100q.jsonl")

v5 = [json.loads(l) for l in io.open(P_V5, encoding="utf-8")]
v4 = {(r["vid"], r["frame"], r["q"]): r
      for r in (json.loads(l) for l in io.open(P_V4, encoding="utf-8"))}

verd = {}
if os.path.exists(P_J):
    for line in io.open(P_J, encoding="utf-8"):
        j = json.loads(line)
        verd[j["key"]] = j["correct"] == "yes"

n = len(v5)
paired = [r for r in v5 if (r["vid"], r["frame"], r["q"]) in v4]
s5 = sum(r["correct"] for r in v5)
s4 = sum(v4[(r["vid"], r["frame"], r["q"])]["correct"] for r in paired)
np_ = len(paired)
print(f"v5 100Q: {s5}/{n} = {s5/n:.3f}")
print(f"v4 same questions: {s4}/{np_} = {s4/max(np_,1):.3f}  "
      f"({np_}/{n} paired)")

if verd:
    j5 = sum(verd.get(f"{r['vid']}:{r['frame']}:{r['q'][:40]}", False)
             for r in v5)
    print(f"v5 judge: {j5}/{n} = {j5/n:.3f}")

print("\nper-qtype (n | v5 | v4):")
for t in sorted(set(r["qtype"] for r in v5)):
    sub = [r for r in v5 if r["qtype"] == t]
    sub4 = [v4[(r["vid"], r["frame"], r["q"])]["correct"] for r in sub
            if (r["vid"], r["frame"], r["q"]) in v4]
    print(f"  {t:8s} n={len(sub):3d}  v5 {sum(r['correct'] for r in sub):3d} | "
          f"v4 {sum(sub4):3d}")

g = l = 0
print("\ngained vs v4:")
for r in paired:
    o = v4[(r["vid"], r["frame"], r["q"])]
    if r["correct"] and not o["correct"]:
        g += 1
        print(f"  + {r['qtype']:8s} {r['q'][:46]!r} gold={r['ref'][:16]!r}")
print("lost vs v4:")
for r in paired:
    o = v4[(r["vid"], r["frame"], r["q"])]
    if not r["correct"] and o["correct"]:
        l += 1
        print(f"  - {r['qtype']:8s} {r['q'][:46]!r} gold={r['ref'][:16]!r} "
              f"final={r['final'][:20]!r}")
print(f"\npaired: +{g} / -{l}")

ap = argparse.ArgumentParser()
ap.add_argument("--with-judge", action="store_true")
args = ap.parse_args()
if args.with_judge:
    import subprocess
    subprocess.run(["python3", "-u", os.path.join(BEN, "judge_semantic.py"),
                    "--infile", P_V5, "--out", P_J], check=False)
