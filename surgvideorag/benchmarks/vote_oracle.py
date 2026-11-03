# -*- coding: utf-8 -*-
"""Where can accuracy come from? Vote-oracle analysis on existing 100Q logs."""
import importlib.util as iu
import io
import json
import os
from collections import Counter

BEN = r"C:\Users\HP DRAGONFLY\Downloads\SurgiVerse\ai\surgvideorag\benchmarks"
rows = [json.loads(l) for l in io.open(
    os.path.join(BEN, "visual_ssgqa_v5_100q.jsonl"), encoding="utf-8")]

spec = iu.spec_from_file_location("ev5", os.path.join(BEN, "eval_visual_ssgqa_v5.py"))
ev5 = iu.module_from_spec(spec)
spec.loader.exec_module(ev5)

wrong = [r for r in rows if not r["correct"]]
fixable = []
for r in wrong:
    hit = [v for v in r["votes"]
           if v.get("norm") and ev5.exact_ok(r["ref"], v["norm"])]
    if hit:
        fixable.append((r, hit))

print(f"rows: {len(rows)} | wrong: {len(wrong)} | "
      f"gold present in votes on wrong rows: {len(fixable)}")
print(f"  -> perfect vote-selection ceiling: "
      f"{(len(rows)-len(wrong)+len(fixable))}/{len(rows)} = "
      f"{(len(rows)-len(wrong)+len(fixable))/len(rows):.3f}")
print("  fixable-by-selection per qtype:",
      dict(Counter(r["qtype"] for r, _ in fixable)))

src = Counter()
for r, hit in fixable:
    for v in hit:
        src[v["model"]] += 1
print("  gold-bearing voters:", src.most_common(8))

pure = len(wrong) - len(fixable)
print(f"  wrong with NO correct voter (perception-bound): {pure}/{len(wrong)}")
print("  wrong per qtype:", dict(Counter(r["qtype"] for r in wrong)))
