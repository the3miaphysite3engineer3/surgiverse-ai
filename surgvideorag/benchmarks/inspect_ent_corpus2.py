# -*- coding: utf-8 -*-
"""Resolve the two myringotomy videos against the ent-youtube corpus:
full rows, youtube url/id fields, grommet search, and clips for the Icahn video."""
import json
import urllib.error
import urllib.request

SUPA = "https://aqjwzhvguijyhjvkagzw.supabase.co"
KEY = "sb_secret_gRddpYSdRsB3vUoAwpk1Rw_yHnFghGk"

TARGETS = ("nLpb2TJWP6Y", "Gnx9Sv8yAGU")


def get(path):
    req = urllib.request.Request(
        SUPA + path,
        headers={"apikey": KEY, "Authorization": "Bearer " + KEY,
                 "Accept": "application/json"},
    )
    try:
        return json.loads(urllib.request.urlopen(req, timeout=60).read().decode())
    except urllib.error.HTTPError as e:
        print(f"  [HTTP {e.code}] {path[:100]}: {e.read().decode()[:200]}")
        return None


rows = get("/rest/v1/embedding_videos?select=*&limit=500")

# full row for the myringotomy video(s), plus any grommet match
for o in rows or []:
    vid = str(o.get("video_id") or "")
    title = str(o.get("video_title") or "").lower()
    url = json.dumps(o, ensure_ascii=False).lower()
    if "myringotomy" in vid or "grommet" in title or any(t in url for t in TARGETS):
        print("== matching embedding_videos row ==")
        print(json.dumps(o, indent=1, ensure_ascii=False))
        print()

print("=== schema.sql: what is the clips table called? (local file) ===")
try:
    with open("schema.sql", encoding="utf-8") as f:
        print(f.read()[:0])  # not in cwd; skip
except FileNotFoundError:
    pass
