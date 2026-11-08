# -*- coding: utf-8 -*-
"""ent-youtube deep dive: the myringotomy clips + transcript, and what else
is in the corpus as candidate retrieval bank material."""
import json
import urllib.error
import urllib.request

SUPA = "https://aqjwzhvguijyhjvkagzw.supabase.co"
KEY = "sb_secret_gRddpYSdRsB3vUoAwpk1Rw_yHnFghGk"
MYR = "Ear_tube_placement_myringotomy"


def get(path):
    req = urllib.request.Request(
        SUPA + path,
        headers={"apikey": KEY, "Authorization": "Bearer " + KEY,
                 "Accept": "application/json"},
    )
    try:
        return json.loads(urllib.request.urlopen(req, timeout=60).read().decode())
    except urllib.error.HTTPError as e:
        print(f"  [HTTP {e.code}] {path[:110]}: {e.read().decode()[:200]}")
        return None


print(f"=== embeddings clips for {MYR} ===")
clips = get(f"/rest/v1/embeddings?select=clip_id,corpus,video_id,start_s,end_s,"
            f"caption,caption_detailed,ssgqa_keyframes&video_id=eq.{MYR}&order=start_s")
if clips is not None:
    print(f"clips: {len(clips)}")
    for c in clips:
        print(f"\n  clip {c['clip_id']}  [{c['start_s']} - {c['end_s']}] s")
        print(f"  caption: {c['caption']}")
        if c.get("caption_detailed"):
            print(f"  detailed: {str(c['caption_detailed'])[:400]}")
        print(f"  ssgqa_keyframes: {str(c.get('ssgqa_keyframes'))[:120]}")

print()
print("=== transcript for the myringotomy video ===")
tr = get(f"/rest/v1/video_transcripts?select=*&video_id=eq.{MYR}")
if tr:
    row = tr[0]
    print(f"model={row.get('model')} n_segments={row.get('n_segments')} "
          f"lang={row.get('lang')}")
    segs = row.get("segments") or []
    for s in segs[:25]:
        if isinstance(s, dict):
            print(f"  [{s.get('start', s.get('t0')):.0f}] {s.get('text', s)[:120]}")

print()
print("=== ent-youtube corpus size (other same-specialty bank rows) ===")
vrows = get("/rest/v1/embedding_videos?select=id,corpus,video_id,clip_count,duration_s,"
            "video_title&corpus=eq.ent-youtube&order=clip_count.desc")
if vrows:
    tot = sum(int(v.get("clip_count") or 0) for v in vrows)
    print(f"{len(vrows)} ent-youtube videos, {tot} clips total")
    for v in vrows[:12]:
        print(f"  {v['id'][:45]:45s} clips={v['clip_count']:>3} "
              f"{str(v.get('video_title'))[:42]}")
