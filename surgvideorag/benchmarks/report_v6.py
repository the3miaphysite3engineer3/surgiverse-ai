# -*- coding: utf-8 -*-
"""v6 final report: strict/judge/lenient + lost-row vote attribution."""
import importlib.util as iu
import io
import json
import os
from collections import Counter

BEN = os.path.dirname(os.path.abspath(__file__))
v6 = [json.loads(l) for l in io.open(os.path.join(BEN, "visual_ssgqa_v6.jsonl"),
                                     encoding="utf-8")]
verd = {}
for line in io.open(os.path.join(BEN, "judged_semantic_v6.jsonl"), encoding="utf-8"):
    j = json.loads(line)
    verd[j["key"]] = j["correct"] == "yes"
tpl = json.load(open(os.path.join(BEN, "template_index.json"), encoding="utf-8"))
spec = iu.spec_from_file_location("ti", os.path.join(BEN, "template_index.py"))
ti = iu.module_from_spec(spec)
spec.loader.exec_module(ti)

n = len(v6)
s = j_ = len_ = 0
for r in v6:
    r["j"] = verd.get(f"{r['vid']}:{r['frame']}:{r['q'][:40]}", False)
    e = tpl.get(ti.mask(r["q"]))
    r["in8"] = bool(e) and any(r["final"].strip().lower() == a for a, _ in e["top"])
    s += r["correct"]
    j_ += r["j"]
    len_ += r["correct"] or r["j"] or r["in8"]
print(f"v6 (50Q, seed 7): STRICT {s}/{n} = {s/n:.3f} | JUDGE {j_}/{n} = "
      f"{j_/n:.3f} | LENIENT {len_}/{n} = {len_/n:.3f}")
print("v5 same questions:      STRICT 31/50 = 0.620 | JUDGE 30/50 = 0.600 "
      "| LENIENT 36/50 = 0.720")

# lost row: 'brown top-mid anatomy' -> liver vs omentum
for r in v6:
    if "brown top-mid anatomy" in r["q"] and r["qtype"] == "anatomy":
        print(f"\nLOST ROW {r['vid']}:{r['frame']}  gold={r['ref']!r} "
              f"final={r['final']!r}")
        print("  votes:", [(v["model"][:14], v["norm"]) for v in r["votes"]])
        print("  som:", [(m["id"], m["canon"], m["cell"]) for m in r["som_objects"]])
        print("  graph_surv:", r["graph_surv"], "| detector:", r["detector_pred"])
        print("  graph_deriv:", r["graph_deriv"][:200])
