import yt_dlp, sys
IDS = ["idNu5ATeP6g","o0ERxv068-M","2NLTARNN9e8"]
opts = {
  "cookiefile": r"C:\Users\HP DRAGONFLY\Downloads\SurgiVerse\cookies.txt",
  "format": "worst[height>=144]/worst",
  "outtmpl": "ent_qvideos/%(id)s.%(ext)s",
  "merge_output_format": "mp4", "noplaylist": True, "quiet": True,
}
for vid in IDS:
    try:
        with yt_dlp.YoutubeDL(opts) as y:
            y.download([f"https://www.youtube.com/watch?v={vid}"])
        print("OK", vid, flush=True)
    except Exception as e:
        print("FAIL", vid, str(e)[:200], flush=True)
