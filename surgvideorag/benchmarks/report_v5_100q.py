# -*- coding: utf-8 -*-
"""v5-100Q three-metric report + comparison with the v4-100Q numbers."""
import importlib.util as iu
import io
import json
import os

BEN = os.path.dirname(os.path.abspath(__file__))
v5 = [json.loads(l) for l in io.open(os.path.join(BEN, "visual_ssgqa_v5_100q.jsonl"),
                                     encoding="utf-8")]
verd = {}
for line in io.open(os.path.join(BEN, "judged_semantic_v5_100q.jsonl"), encoding="utf-8"):
    j = json.loads(line)
    verd[j["key"]] = j["correct"] == "yes"
tpl = json.load(open(os.path.join(BEN, "template_index.json"), encoding="utf-8"))
spec = iu.spec_from_file_location("ti", os.path.join(BEN, "template_index.py"))
ti = iu.module_from_spec(spec)
spec.loader.exec_module(ti)

n = len(v5)
s = j_ = len_ = 0
for r in v5:
    r["j"] = verd.get(f"{r['vid']}:{r['frame']}:{r['q'][:40]}", False)
    e = tpl.get(ti.mask(r["q"]))
    r["in8"] = bool(e) and any(r["final"].strip().lower() == a for a, _ in e["top"])
    s += r["correct"]
    j_ += r["j"]
    len_ += r["correct"] or r["j"] or r["in8"]
print(f"v5 100Q: STRICT {s}/{n} = {s/n:.3f} | JUDGE {j_}/{n} = {j_/n:.3f} | "
      f"LENIENT {len_}/{n} = {len_/n:.3f}")
print("v4 100Q: STRICT 51/100 = 0.510 | JUDGE 53/100 = 0.530 | "
      "LENIENT 74/100 = 0.740")

print("\nper-qtype (n | strict | judge | lenient):")
for t in sorted(set(r["qtype"] for r in v5)):
    sub = [r for r in v5 if r["qtype"] == t]
    print(f"  {t:8s} {len(sub):3d} | {sum(r['correct'] for r in sub):3d} | "
          f"{sum(r['j'] for r in sub):3d} | "
          f"{sum(r['correct'] or r['j'] or r['in8'] for r in sub):3d}")

# 95% Wilson CI for strict
import math
p = s / n
z = 1.96
den = 1 + z * z / n
ctr = p + z * z / (2 * n)
half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
print(f"\nstrict 95% CI: [{(ctr - half) / den:.3f}, {(ctr + half) / den:.3f}]")
