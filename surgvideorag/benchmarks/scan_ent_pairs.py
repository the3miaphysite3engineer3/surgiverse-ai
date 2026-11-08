# -*- coding: utf-8 -*-
"""Scan all ent-youtube videos: titles + any source URL/youtube id fields,
to count true cross-operator PAIRS (same surgery type, different videos) —
the raw material for the general holdout benchmark."""
import json
import re
import urllib.error
import urllib.request

SUPA = "https://aqjwzhvguijyhjvkagzw.supabase.co"
KEY = "sb_secret_gRddpYSdRsB3vUoAwpk1Rw_yHnFghGk"


def get(path):
    req = urllib.request.Request(
        SUPA + path,
        headers={"apikey": KEY, "Authorization": "Bearer " + KEY,
                 "Accept": "application/json"},
    )
    try:
        return json.loads(urllib.request.urlopen(req, timeout=60).read().decode())
    except urllib.error.HTTPError as e:
        print(f"[HTTP {e.code}] {e.read().decode()[:200]}")
        return None


rows = get("/rest/v1/embedding_videos?select=id,corpus,video_id,clip_count,"
           "duration_s,video_title,data&corpus=eq.ent-youtube&order=clip_count.desc")
if not rows:
    raise SystemExit(1)

yt = re.compile(r"(?:v=|youtu\.be/)([\w-]{11})")
trows = get("/rest/v1/video_transcripts?select=video_id,n_segments,lang&corpus=eq.ent-youtube")
nseg = {t["video_id"]: t.get("n_segments") for t in (trows or [])}

print(f"{'clip#':>5s}  {'family guess':22s}  url-id        trans-segments  title")
print("-" * 110)
for o in rows:
    vid = o["id"]
    blob = json.dumps(o.get("data") or {})
    m = yt.search(blob)
    yid = m.group(1) if m else "-"
    title = str(o.get("video_title") or "")
    low = title.lower()
    fam = "-"
    for key, name in (("tympano", "tympanoplasty"), ("stapedect", "stapedectomy"),
                      ("acoustic", "acoustic-neuroma"), ("fess", "fess"),
                      ("sinus", "sinus"), ("tors", "tors"), ("tonsillect", "tonsillectomy"),
                      ("meniere", "meniere"), ("grommet", "grommet/myringotomy"),
                      ("myringotom", "grommet/myringotomy"), ("ear tube", "grommet/myringotomy"),
                      ("cochlear", "cochlear-implant"), ("septoplast", "septoplasty"),
                      ("endoscopic ear", "endoscopic-ear"), ("thyroid", "thyroidectomy"),
                      ("parotid", "parotidectomy")):
        if key in low:
            fam = name
            break
    print(f"{o['clip_count']:>5d}  {fam:22s}  {yid:13s}  {str(nseg.get(vid, '?')):>6s}        {title[:52]}")
