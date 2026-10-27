# -*- coding: utf-8 -*-
"""Compact template index for few-shot exemplars.

Masks entities in SSG-QA train questions (48 train VIDs, never VID79/80),
groups identical templates, and keeps - per template with >= 10 siblings -
the top-8 answer distribution plus 3 example (question, answer) pairs.

Cached to benchmarks/template_index.json (~tens of MB, built in ~2 min).
"""
import glob
import json
import os
import re
from collections import Counter

BEN = os.path.dirname(os.path.abspath(__file__))
AI = os.path.dirname(os.path.dirname(BEN))
SSG = os.path.join(AI, "surgvideorag", "ssg-qa", "ssg-qa")
CACHE = os.path.join(BEN, "template_index.json")
EVAL_VIDS = ("VID79", "VID80")

ENT = [
    (r"specimen ?bag|specimenbag", "$TOOL"),
    (r"grasper|bipolar|hook|scissors|clipper|clip applier|irrigator|"
     r"suction|dissector|forceps", "$TOOL"),
    (r"abdominal_wall_cavity|cystic_plate|cystic_artery|cystic_duct|"
     r"hepatic_duct|blood_vessel|gallbladder|liver|omentum|pancreas|"
     r"gauze|adhesion|gut|fat|anatomy|organ", "$ANAT"),
    (r"\b(dark ?red|white|black|red|silver|green|brown|purple|yellow)\b", "$COLOR"),
    (r"\b(grasp|retract|clip|cut|dissect|coagulat\w*|irrigat\w*|aspirat\w*|"
     r"manipulat\w*|burn\w*|sampl\w*|pack\w*)\w*\b", "$VERB"),
    (r"\b(top|bottom)-(left|mid|right)\b", "$REGION"),
    (r"\b\d+\b", "$NUM"),
]


def mask(q):
    t = q.lower()
    for pat, sub in ENT:
        t = re.sub(pat, sub, t)
    t = re.sub(r"[^a-z$ ]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def build(min_n=10, max_ex=3):
    idx = {}
    vids = [os.path.basename(p) for p in glob.glob(os.path.join(SSG, "VID*"))
            if os.path.isdir(p) and os.path.basename(p) not in EVAL_VIDS]
    for v in vids:
        for fp in glob.glob(os.path.join(SSG, v, "*.txt")):
            for ln in open(fp, encoding="utf-8", errors="replace").read().splitlines():
                p = [x.strip() for x in ln.split("|")]
                if len(p) < 2 or len(p[0]) <= 8:
                    continue
                a = re.sub(r"\s+", " ", (p[1] or "").lower().strip())
                if not a or a.upper() == "NA":
                    continue
                e = idx.setdefault(mask(p[0]), {"n": 0, "ans": Counter(), "ex": []})
                e["n"] += 1
                e["ans"][a] += 1
                if len(e["ex"]) < max_ex and all(a != x[1] for x in e["ex"]):
                    e["ex"].append([p[0], p[1]])
    out = {}
    for t, e in idx.items():
        if e["n"] < min_n:
            continue
        out[t] = {"n": e["n"],
                  "top": e["ans"].most_common(8),
                  "ex": e["ex"][:max_ex]}
    return out


def load_or_build():
    if os.path.exists(CACHE):
        return json.load(open(CACHE, encoding="utf-8"))
    print("building template index (first run, ~2 min)...", flush=True)
    out = build()
    json.dump(out, open(CACHE, "w", encoding="utf-8"))
    print(f"template index: {len(out)} templates cached", flush=True)
    return out


def exemplar_text(idx, q, max_ex=3):
    """Few-shot exemplar block for the vote prompt ('' when uncovered)."""
    e = idx.get(mask(q))
    if not e:
        return ""
    lines = [f"  Q: {ex[0]}  ->  A: {ex[1]}"
             for ex in e["ex"][:max_ex]]
    if not lines:
        return ""
    return ("Similar questions from the training data (same question "
            "template) with their gold answers - match this answer style and "
            "granularity:\n" + "\n".join(lines) + "\n")


if __name__ == "__main__":
    out = build()
    json.dump(out, open(CACHE, "w", encoding="utf-8"))
    print(f"templates with >=10 siblings: {len(out)} -> {CACHE}")
