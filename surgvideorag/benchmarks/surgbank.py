"""Shared helper: fetch captioned bank rows from Supabase over REST."""
import os

SUPABASE_URL = "https://aqjwzhvguijyhjvkagzw.supabase.co"


def fetch_bank():
    from supabase import create_client
    sb = create_client(SUPABASE_URL, os.environ["SUPABASE_SECRET_KEY"])
    bank, start, page = [], 0, 1000
    while True:
        rows = (sb.table("embeddings")
                .select("id,caption,caption_detailed,video_id,start_s,end_s,corpus")
                .order("id").range(start, start + page - 1).execute().data or [])
        if not rows:
            break
        for r in rows:
            txt = (r.get("caption_detailed") or r.get("caption") or "").strip()
            if txt:
                bank.append({"id": r["id"], "text": txt, "video_id": r.get("video_id"),
                             "start_s": r.get("start_s"), "end_s": r.get("end_s"),
                             "corpus": r.get("corpus")})
        start += len(rows)
        if len(rows) < page:
            break
    return bank
