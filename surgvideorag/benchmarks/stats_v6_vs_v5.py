# -*- coding: utf-8 -*-
"""v6 vs v5 on the same 50Q: paired flips, per-qtype, lever fire rates."""
import io
import json
import os
from collections import Counter

BEN = os.path.dirname(os.path.abspath(__file__))
v6 = [json.loads(l) for l in io.open(os.path.join(BEN, "visual_ssgqa_v6.jsonl"),
                                     encoding="utf-8")]
v5 = {(r["vid"], r["frame"], r["q"]): r
      for r in (json.loads(l) for l in io.open(
          os.path.join(BEN, "visual_ssgqa_v5.jsonl"), encoding="utf-8"))}

n = len(v6)
ok6 = sum(r["correct"] for r in v6)
ok5 = sum(v5[(r["vid"], r["frame"], r["q"])]["correct"] for r in v6)
print(f"v6: {ok6}/{n} = {ok6/n:.3f}   v5 same questions: {ok5}/{n} = {ok5/n:.3f}")

print("\nper-qtype (n | v6 | v5):")
for t in sorted(set(r["qtype"] for r in v6)):
    s6 = [r for r in v6 if r["qtype"] == t]
    s5 = [v5[(r["vid"], r["frame"], r["q"])]["correct"] for r in s6]
    print(f"  {t:8s} n={len(s6):2d}  v6 {sum(r['correct'] for r in s6):2d} | "
          f"v5 {sum(s5):2d}")

g = l = 0
print("\ngained:")
for r in v6:
    o = v5[(r["vid"], r["frame"], r["q"])]
    if r["correct"] and not o["correct"]:
        g += 1
        print(f"  + {r['qtype']:8s} {r['q'][:48]!r} gold={r['ref'][:18]!r} "
              f"final={r['final'][:24]!r}")
print("lost:")
for r in v6:
    o = v5[(r["vid"], r["frame"], r["q"])]
    if not r["correct"] and o["correct"]:
        l += 1
        print(f"  - {r['qtype']:8s} {r['q'][:48]!r} gold={r['ref'][:18]!r} "
              f"final={r['final'][:24]!r}")
print(f"\npaired: +{g} / -{l}")

L = [r["levers"] for r in v6]
nv = [len(r["votes"]) for r in v6]
empty = sum(1 for r in v6 for v in r["votes"] if not v["final"])
print(f"\nlevers (fires / {n}):")
print(f"  temporal imgs {Counter(x['temporal'] for x in L)} | "
      f"motion map {sum(1 for x in L if x['diff'])} | "
      f"geo head {sum(1 for x in L if x['geo_head'])}")
print(f"  colour cores {sum(1 for x in L if x['color_core'])} | "
      f"twopass {sum(1 for x in L if x['twopass'])} | "
      f"paraphrase {sum(1 for x in L if x['paraphrase'])} | "
      f"selfcons {sum(1 for x in L if x['selfcons'])}")
print(f"  votes/row: mean {sum(nv)/n:.1f} | empty finals {empty}/{sum(nv)} "
      f"({100*empty/max(sum(nv),1):.0f}%)")
