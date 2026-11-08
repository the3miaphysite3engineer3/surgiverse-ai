# -*- coding: utf-8 -*-
"""Print the deduped other-operator holdout menu from ent_holdout_candidates.json."""
import json
import os

BEN = os.path.dirname(os.path.abspath(__file__))
d = json.load(open(os.path.join(BEN, "ent_holdout_candidates.json"),
                   encoding="utf-8"))

seen_fam = set()
n_unique = 0
print(f"{'surgery (playlist title)':44s} {'pick':} youtube-id      channel / title")
print("-" * 130)
for title, r in d.items():
    if title in seen_fam:
        continue
    seen_fam.add(title)
    n_unique += 1
    cands = r["members"]
    if not cands:
        print(f"{title[:44]:44s} NO CANDIDATES")
        continue
    best = cands[0]
    oth = cands[1:3]
    print(f"{title[:44]:44s} -> https://youtu.be/{best['id']}")
    print(f"{'':46s}  {best['duration_s']}s  [{best['channel'][:38]}] {best['title'][:60]}")
    for c in oth:
        print(f"{'':46s} alt https://youtu.be/{c['id']}  {c['duration_s']}s "
              f"[{c['channel'][:32]}] {c['title'][:55]}")
print("-" * 130)
print(f"{n_unique} unique surgeries, {len(d)} playlist entries")
