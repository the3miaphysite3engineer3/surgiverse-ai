# -*- coding: utf-8 -*-
"""Draft the Vik Veer myringotomy step timeline from YouTube auto-captions.
Output: a candidate narration timeline (t_seconds -> line) the user signs off
to become the benchmark's query gold."""
import json
import os
import re

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                   "ent_subs", "nLpb2TJWP6Y.en.json3")
d = json.load(open(SRC, encoding="utf-8"))
events = d.get("events", [])
lines = []
for ev in events:
    if "segs" not in ev:
        continue
    t = ev.get("tStartMs", 0) / 1000.0
    txt = "".join(s.get("utf8", "") for s in ev["segs"]).strip()
    if txt and not lines or (lines and lines[-1][1] != txt):
        pass
    lines.append((t, txt))

# collapse into ~2s narration lines
merged = []
for t, txt in lines:
    if merged and txt == merged[-1][1]:
        continue
    merged.append((t, txt))

print(f"Vik Veer grommet video (nLpb2TJWP6Y) narration timeline draft")
print(f"({len(merged)} caption lines)\n")
step_kw = [
    (r"graft|grommet|tube", " graft/tube"),
    (r"incision|cut|myringoto", " incision"),
    (r"suction|aspirat|fluid", " suction"),
    (r"eardrum|ear drum|tympanic|perforat", " eardrum-visual"),
    (r"oin|cream|pack", " ointment/pack"),
    (r"middle ear|effusion|glue", " effusion"),
]
for t, txt in merged:
    tags = "".join(tag for pat, tag in step_kw if re.search(pat, txt, re.I))
    print(f"[{t:7.1f}s]{tags:20s}  {txt[:110]}")
