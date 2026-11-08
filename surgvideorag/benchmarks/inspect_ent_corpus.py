# -*- coding: utf-8 -*-
"""Inspect what is actually ingested for the ent-youtube corpus in Supabase:
videos, clips, captions, embeddings — for the two myringotomy videos."""
import json
import urllib.request
import urllib.error

SUPA = "https://aqjwzhvguijyhjvkagzw.supabase.co"
KEY = "sb_secret_gRddpYSdRsB3vUoAwpk1Rw_yHnFghGk"

TARGETS = ("nLpb2TJWP6Y", "Gnx9Sv8yAGU")
IDS = "(" + ",".join(f"'{t}'" for t in TARGETS) + ")"


def get(path):
    req = urllib.request.Request(
        SUPA + path,
        headers={"apikey": KEY, "Authorization": "Bearer " + KEY,
                 "Accept": "application/json"},
    )
    try:
        return json.loads(urllib.request.urlopen(req, timeout=60).read().decode())
    except urllib.error.HTTPError as e:
        print(f"  [HTTP {e.code}] for {path[:90]}: {e.read().decode()[:300]}")
        return None


def hit(v):
    s = str(v or "")
    return any(t in s for t in TARGETS)


print("=== embedding_videos (ALL, no order) ===")
rows = get("/rest/v1/embedding_videos?select=*&limit=500")
if rows is not None:
    print(f"total video rows: {len(rows)}")
    for o in rows:
        vid = o.get("video_id") or o.get("vid") or o.get("id")
        mark = " <== TARGET" if hit(vid) else ""
        print(f"  corpus={str(o.get('corpus'))[:18]:18s} video={str(vid)[:22]:22s} "
              f"clips={o.get('clip_count')} surg={str(o.get('surgery_name') or '')[:24]!r} "
              f"title={str(o.get('video_title') or '')[:48]!r}{mark}")
    hits = [o for o in rows if hit(o.get("video_id") or o.get("vid") or o.get("id"))]
    for o in hits:
        print("\n  TARGET full row:")
        print("  " + json.dumps(o, indent=2, ensure_ascii=False)[:2000].replace("\n", "\n  "))

print()
print("=== embedding_clips for the targets ===")
clips = get(f"/rest/v1/embedding_clips?select=*&video_id=in.{IDS}&limit=200")
if clips is not None:
    print(f"clips found: {len(clips)}")
    keys = sorted(clips[0].keys()) if clips else []
    print(f"columns: {keys}")
    for c in (clips or [])[:5]:
        emb = c.get("embedding")
        emb_len = len(emb) if isinstance(emb, str) else None
        cap = c.get("caption") or c.get("text") or c.get("transcript") or ""
        print(f"  {str(c.get('clip_id') or c.get('id'))!r:45s} "
              f"s={c.get('start_s', c.get('start'))} e={c.get('end_s', c.get('end'))} "
              f"emb={emb_len} caplen={len(cap)}")
        print(f"    caption head: {cap[:200]!r}")

print()
print("=== transcript-ish tables ===")
for table in ("video_transcripts", "transcripts", "captions", "video_segments"):
    r = get(f"/rest/v1/{table}?select=*&limit=2")
    if r is not None:
        print(f"  table {table}: EXISTS, sample={json.dumps(r, ensure_ascii=False)[:200]}")
