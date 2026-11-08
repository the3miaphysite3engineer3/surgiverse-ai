# -*- coding: utf-8 -*-
"""For every surgery in the ENT playlist, find OTHER-OPERATOR YouTube videos
(not in the playlist) as candidate benchmark holdouts.

Output: ent_holdout_candidates.json + printed menu.
Filters: exclude playlist ids; flag uploaders that appear in the playlist
(same-surgeon risk); prefer duration >= 60s; skip shorts when possible.
"""
import json
import os
import re
import sys

from yt_dlp import YoutubeDL

PLAYLIST = "PLqLDR0CTP9_rneZp5ZbQrFB3vIVTQN9zq"
BEN = os.path.dirname(os.path.abspath(__file__))

OPT = {"quiet": True, "no_warnings": True, "extract_flat": True,
       "skip_download": True, "noplaylist": True}

# 1) playlist items with uploader info
with YoutubeDL(OPT) as ydl:
    pl = ydl.extract_info(f"https://www.youtube.com/playlist?list={PLAYLIST}",
                          download=False)
playlist_ids = set()
members = []
for e in pl.get("entries", []):
    if not e:
        continue
    playlist_ids.add(e["id"])
    members.append({"id": e["id"], "title": e.get("title") or "",
                    "uploader": e.get("uploader") or e.get("channel") or ""})
print(f"playlist: {len(members)} videos")

channels = {m["uploader"] for m in members if m["uploader"]}
print(f"playlist channels: {len(channels)} -> {list(channels)[:5]}")

# 2) per item: search query = core phrase before ':' (contains the procedure)
def q_of(title):
    core = re.split(r"[:(]", title)[0].strip()
    core = re.sub(r"\bfor\b.*$", "", core, flags=re.I).strip(" ,")
    return core or title

results = {}
with YoutubeDL(OPT) as ydl:
    for i, m in enumerate(members, 1):
        q = q_of(m["title"])
        try:
            s = ydl.extract_info(f"ytsearch8:{q} surgery", download=False)
            entries = [e for e in (s.get("entries") or []) if e]
        except Exception as ex:
            print(f"  [{i:2d}] search failed {q!r}: {ex}")
            continue
        cands = []
        for e in entries:
            if e["id"] in playlist_ids:
                continue  # already in the playlist corpus
            cands.append({
                "id": e["id"],
                "title": e.get("title") or "",
                "channel": e.get("uploader") or e.get("channel") or "",
                "duration_s": e.get("duration") or 0,
                "same_channel_as_playlist": (e.get("uploader") or
                                             e.get("channel")) in channels,
            })
        # rank: different channel first, then longer, then title relevance
        key = re.escape(q.split()[0].lower()) if q.split() else ""
        cands.sort(key=lambda c: (c["same_channel_as_playlist"],
                                  -(c["duration_s"] or 0)))
        results[m["title"]] = {"search_q": q, "members": cands}
        tops = [f"{c['id']}[{c['duration_s']}s{'*' if c['same_channel_as_playlist'] else '·'}]"
                for c in cands[:3]]
        print(f"  [{i:2d}] {q!r} -> {tops}")

json.dump(results,
          open(os.path.join(BEN, "ent_holdout_candidates.json"), "w",
               encoding="utf-8"), indent=1)
print("saved -> ent_holdout_candidates.json")
