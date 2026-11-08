# -*- coding: utf-8 -*-
"""Identify the 12 age-gated IDs via YouTube's public oEmbed endpoint
(no login, no age gate for metadata: title + author)."""
import json
import urllib.request
import urllib.parse

IDS = ["idNu5ATeP6g", "o0ERxv068-M", "2NLTARNN9e8", "luDl5dLz1No",
       "PFYvKY8xgUQ", "D_UQS345C8w", "Rab4PQueSqg", "W3qODdNbXDw",
       "Cw9MihcgjOE", "77Wi5Z3FOGk", "7HJtR9KXLy0", "5ZK-TubbmYo"]

for vid in IDS:
    u = ("https://www.youtube.com/oembed?url=" +
         urllib.parse.quote(
             f"https://www.youtube.com/watch?v={vid}", safe="") +
         "&format=json")
    try:
        req = urllib.request.Request(u, headers={"User-Agent": "Mozilla/5.0"})
        d = json.load(urllib.request.urlopen(req, timeout=20))
        print(f"{vid}  [{d.get('author_name','')[:40]:40s}] "
              f"{d.get('title','')[:90]}")
    except Exception as ex:
        print(f"{vid}  OEMBED FAILED: {str(ex)[:80]}")
