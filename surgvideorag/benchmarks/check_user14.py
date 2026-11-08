# -*- coding: utf-8 -*-
"""Identify the user's 14 candidate videos: title, channel, duration, en-caption
availability, and which ent-youtube bank family (if any) they might pair with."""
from yt_dlp import YoutubeDL

IDS = ["gGWCVLrIZBI", "idNu5ATeP6g", "tR8_p4GKX3o", "o0ERxv068-M",
       "5ZK-TubbmYo", "2NLTARNN9e8", "luDl5dLz1No", "PFYvKY8xgUQ",
       "D_UQS345C8w", "Rab4PQueSqg", "W3qODdNbXDw", "Cw9MihcgjOE",
       "77Wi5Z3FOGk", "7HJtR9KXLy0"]

with YoutubeDL({"quiet": True, "no_warnings": True, "skip_download": True,
                "noplaylist": True,
                "cookiefile": r"C:\Users\HP DRAGONFLY\Downloads\SurgiVerse\cookies.txt"}) as ydl:
    for vid in IDS:
        try:
            info = ydl.extract_info(f"https://www.youtube.com/watch?v={vid}",
                                    download=False)
            subs = list((info.get("subtitles") or {}).keys())
            autos = list((info.get("automatic_captions") or {}).keys())
            en = ("yes" if any(k.startswith("en") for k in subs)
                  else "auto" if any(k.startswith("en") for k in autos)
                  else "NONE")
            print(f"{vid}  {str(info.get('duration') or 0):>5}s  caps={en:4s}  "
                  f"[{str(info.get('channel') or '')[:45]:45s}] "
                  f"{str(info.get('title') or '')[:75]}")
        except Exception as ex:
            print(f"{vid}  FAILED: {str(ex)[:100]}")
