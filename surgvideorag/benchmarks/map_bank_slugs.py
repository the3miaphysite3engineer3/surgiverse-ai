# -*- coding: utf-8 -*-
"""Map the 37 ingested bank slugs -> playlist YouTube ids via slugify."""
import json
import re
import unicodedata

raw = json.load(open("ent_playlist.json", encoding="utf-8"))
entries = [(e["id"], e["title"]) for e in raw]


def slugify(t):
    t = unicodedata.normalize("NFKD", t)
    t = "".join(c for c in t if not unicodedata.combining(c))
    t = re.sub(r"[\(\)]", "", t)
    t = t.replace(": ", " - ")
    t = re.sub(r"[^\w\s\-]", " ", t)
    t = re.sub(r"\s+", "_", t).strip("_")
    t = re.sub(r"_+", "_", t)
    return t


rows = json.load(open(r"retrieval_cache\ent_bank_windows.json",
                      encoding="utf-8"))
slugs = sorted({r["video_id"] for r in rows})
print("bank slugs:", len(slugs))

mapped = {vid: slugify(t) for vid, t in entries}
got = {v: s for v, s in mapped.items() if s in slugs}
unmatched_pl = [(v, s) for v, s in mapped.items() if s not in got.values()]
miss_bank = [s for s in slugs if s not in set(got.values())]
print("matched playlist entries:", len(got), "/", len(entries),
      "(bank needs", len(slugs), ")")
for s in miss_bank:
    print("  UNMATCHED bank slug:", s)
for v, s in unmatched_pl:
    print("  unmatched playlist:", v, "|", s)
json.dump(got, open("ent_bankvideomap.json", "w", encoding="utf-8"),
          indent=1)
