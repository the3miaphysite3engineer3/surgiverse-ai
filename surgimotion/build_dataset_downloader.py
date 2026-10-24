"""Builds a standalone Kaggle notebook whose sole job is to download the ENT
YouTube playlist and package it as a Kaggle Dataset (frames + audio + metadata)."""
import json

cells = []

def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text})

def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": text})

md("""# ENT Surgical Playlist → Kaggle Dataset

Downloads the ENT YouTube playlist, extracts **1-fps frames** and **16 kHz mono
audio** per video, and lays everything out under `/kaggle/working/ENT_Surgical_Dataset/`
so it can be published as a **Kaggle Dataset** in one click.

**Only run this on content you are licensed to use.**

## How to turn this notebook's output into a Dataset
1. Settings (right panel) → **Accelerator: None** (no GPU needed) → **Internet: On**.
2. Run all cells.
3. Click **Save Version → Save & Run All (Commit)**.
4. After it finishes, open the version's **Output** tab → **"New Dataset"** button →
   name it (e.g. `ent-surgical-playlist`) → **Create**.
5. That dataset is now attachable to any other notebook (e.g. the SurgMotion
   fine-tuning notebook) via **Add Input → Your Datasets**.

No GPU is needed for this notebook — it's pure I/O (download + ffmpeg), so it
won't compete with your 2×T4 quota.""")

md("""## Step 1 — Install `yt-dlp`, `ffmpeg`, and a JS runtime (Deno)

Kaggle images ship `ffmpeg` already; we (re)install `yt-dlp` since YouTube's page
format changes often.

Recent yt-dlp **requires a JavaScript runtime** to solve YouTube's player
signature challenges. Without one, yt-dlp silently excludes all web formats and
every download fails with `Requested format is not available` — even with a
bare `best` selector. We install **Deno** (yt-dlp's default runtime, a single
static binary — no apt, no version headaches; apt's `nodejs` on this image is
too old for yt-dlp).""")

code("""import subprocess, sys, shutil, os

subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "yt-dlp"], check=True)

r = subprocess.run(["ffmpeg", "-version"], capture_output=True, text=True)
print(r.stdout.splitlines()[0])

# --- Deno: yt-dlp's default JS runtime. Single static binary. ---
DENO_BIN = os.path.expanduser("~/.deno/bin")
if shutil.which("deno") is None and not os.path.isfile(f"{DENO_BIN}/deno"):
    print("Installing Deno...")
    subprocess.run("curl -fsSL https://deno.land/install.sh | sh",
                   shell=True, check=True, capture_output=True)
# Put deno on PATH for this process AND all later subprocess calls (they inherit os.environ).
if os.path.isdir(DENO_BIN) and DENO_BIN not in os.environ["PATH"]:
    os.environ["PATH"] = DENO_BIN + os.pathsep + os.environ["PATH"]

deno_ver = subprocess.run(["deno", "--version"], capture_output=True, text=True).stdout
print("deno:", (deno_ver.splitlines() or ["MISSING - downloads will fail, rerun this cell"])[0])

import yt_dlp
print("yt-dlp:", yt_dlp.version.__version__)
""")

md("""> **Why this matters:** if you ever see the warning
> `No supported JavaScript runtime could be found` in a download log, Deno is not
> on PATH — re-run this cell before anything else. Symptom of a missing runtime:
> *every* video fails with `Requested format is not available` because the entire
> format list came back empty.""")

md("""## Step 2 — Configure

`PLAYLIST_END` caps how many videos to pull — leave it small first to sanity-check
before downloading the whole playlist (large playlists can take a long time and
count against Kaggle's disk quota, ~20 GB working directory limit on free tier).""")

code("""PLAYLIST_URL = "https://www.youtube.com/playlist?list=PLqLDR0CTP9_rneZp5ZbQrFB3vIVTQN9zq"
PLAYLIST_START = 1
PLAYLIST_END   = 3        # None = whole playlist. Raise this once the pipeline looks right.
FPS            = 1        # frame extraction rate
AUDIO_SR       = 16000    # Hz, mono — matches what Whisper expects downstream

OUT_ROOT   = "/kaggle/working/ENT_Surgical_Dataset"
VIDEO_DIR  = f"{OUT_ROOT}/videos"      # raw mp4 (deleted after extraction, see Step 5)
FRAMES_DIR = f"{OUT_ROOT}/frames"
AUDIO_DIR  = f"{OUT_ROOT}/audio"
META_DIR   = f"{OUT_ROOT}/metadata"

import os
for d in (VIDEO_DIR, FRAMES_DIR, AUDIO_DIR, META_DIR):
    os.makedirs(d, exist_ok=True)
print("Output root:", OUT_ROOT)
""")

md("""## Step 3 — List playlist entries (metadata only, no download)

Confirms the playlist resolves and gives us stable per-video ids and titles before
committing to downloading media.""")

code("""import yt_dlp, json

ydl_opts = {
    "extract_flat": True,        # metadata only, no download
    "quiet": True,
    "playliststart": PLAYLIST_START,
    "playlistend": PLAYLIST_END,
}
with yt_dlp.YoutubeDL(ydl_opts) as ydl:
    info = ydl.extract_info(PLAYLIST_URL, download=False)

entries = info.get("entries", [])
print(f"Playlist: {info.get('title', '?')}  |  {len(entries)} videos in range")
for i, e in enumerate(entries, 1):
    print(f"  {i:02d}. {e.get('id')}  -  {e.get('title')}")

with open(f"{META_DIR}/playlist_index.json", "w") as f:
    json.dump([{"index": i, "video_id": e.get("id"), "title": e.get("title")}
               for i, e in enumerate(entries, 1)], f, indent=1)
""")

md("""## Step 3b — (Only if you hit "age-restricted" / "Sign in to confirm your age")

A handful of the playlist's videos are age-gated. yt-dlp's supported fix is to
reuse **your own** signed-in YouTube session (i.e. cookies from a browser where
you're logged in and can already view these videos) — this is standard
authentication, not a way around anything you're not authorized to access.

**Kaggle has no browser**, so you export cookies locally and upload them. But
YouTube **rotates session cookies aggressively** — cookies exported from a
normal browser window typically die after their first scripted use, because the
still-open browser (or the first yt-dlp run) rotates the session and
invalidates the exported copy. The yt-dlp wiki's recommended export procedure
avoids this:

1. On your own machine, open a **private/incognito window** and sign in to
   youtube.com there.
2. In **that incognito window**, use a cookie-export extension (e.g. "Get
   cookies.txt LOCALLY") to export cookies for `youtube.com` (Netscape format).
   Navigating to a second tab like `https://www.youtube.com/robots.txt` first,
   and exporting from there, further reduces rotation risk.
3. **Close the incognito window immediately** after exporting — do not browse
   YouTube in it again. This freezes the exported session so YouTube won't
   rotate it out from under you.
4. On Kaggle: **Add Data → Upload → New Dataset**, upload just that
   `cookies.txt`, name it e.g. `yt-cookies`, and set it **Private**.
5. Attach that dataset to this notebook (Add Input) and set `COOKIES_SRC` below
   (kept separate from `COOKIES_FILE` since we need a writable copy — see next cell).

Treat `cookies.txt` as a credential: keep the dataset private, don't commit it
into a public notebook's output. If age-gate errors come back after runs that
previously worked, the session was rotated/invalidated — re-export with the
incognito procedure and upload a **new version** of the cookies dataset.

> Because yt-dlp writes rotated cookies back to the working copy, the copy in
> `/kaggle/working` can stay fresher than the original upload **within** a
> session — but each new Kaggle session restarts from the (aging) uploaded
> file. If you re-run this notebook often, expect to refresh the upload.""")

code("""COOKIES_SRC = ""   # e.g. "/kaggle/input/yt-cookies/cookies.txt" — leave "" if none needed
import os, shutil, subprocess

COOKIES_FILE = ""
if COOKIES_SRC:
    assert os.path.isfile(COOKIES_SRC), f"Not found: {COOKIES_SRC}"
    # yt-dlp writes updated session cookies back to this file after use, and
    # /kaggle/input is read-only — so copy it into the writable working dir first.
    COOKIES_FILE = f"{OUT_ROOT}/cookies.txt"
    shutil.copy(COOKIES_SRC, COOKIES_FILE)
    print("Using writable cookies copy:", COOKIES_FILE)

    # --- Sanity check 1: does the file even contain YouTube session cookies? ---
    with open(COOKIES_FILE, encoding="utf-8", errors="replace") as f:
        content = f.read()
    needed = ["LOGIN_INFO", "__Secure-1PSID", "__Secure-3PSID"]
    present = [c for c in needed if c in content]
    missing = [c for c in needed if c not in content]
    print("Session cookies present:", present or "NONE")
    if missing:
        print("WARNING - missing:", missing,
              "\\n  If LOGIN_INFO is missing you exported while logged out (or wrong profile).")

    # --- Sanity check 2: live auth probe. yt-dlp prints the account state. ---
    # A valid session shows no age-gate error when probing an age-gated video.
    probe = subprocess.run(
        ["yt-dlp", "--cookies", COOKIES_FILE, "--simulate",
         "--print", "%(title)s", "https://www.youtube.com/watch?v=ZwU6IXl0xlQ"],
        capture_output=True, text=True)
    if probe.returncode == 0:
        print("Auth probe OK - cookies are live. Title:", probe.stdout.strip())
    else:
        last = probe.stderr.strip().splitlines()[-1] if probe.stderr.strip() else "?"
        print("AUTH PROBE FAILED - cookies are stale/rotated. Re-export via the")
        print("incognito procedure above and upload a new dataset version.")
        print("  ", last)
else:
    print("No cookies configured — age-restricted videos in the playlist will fail to download.")
""")

md("""## Step 3c — Diagnose: list actual available formats per video

Before guessing at format strings again, ask yt-dlp what's *really* available
for each video (with your cookies). This tells us definitively whether a video
is DRM-only (every format tagged `DRM`) or just needs a different `-f` selector
— no more trial and error.

> Note: we intentionally do **not** pin `player_client` here. An earlier attempt
> pinning `player_client=web,...` broke cookie-based auth entirely (the `web`
> client now typically needs a PO token in addition to cookies, so it failed the
> age-check before falling through). Default client selection is what worked for
> distinguishing "needs a format tweak" from "DRM-only" in the first place.""")

code('''import subprocess, json

with open(f"{META_DIR}/playlist_index.json") as f:
    playlist_index = json.load(f)
if PLAYLIST_END:
    playlist_index = [e for e in playlist_index if PLAYLIST_START <= e["index"] <= PLAYLIST_END]

for entry in playlist_index:
    url = f"https://www.youtube.com/watch?v={entry['video_id']}"
    cmd = ["yt-dlp", "--list-formats", url]
    if COOKIES_FILE:
        cmd[1:1] = ["--cookies", COOKIES_FILE]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    print(f"===== {entry['index']:02d} {entry['title']} ({entry['video_id']}) =====")
    # Surface warnings (e.g. missing JS runtime) — they explain empty format tables.
    for ln in proc.stderr.splitlines():
        if ln.startswith(("WARNING", "ERROR")):
            print(" !", ln[:300])
    if proc.stdout.strip():
        print(proc.stdout)
    else:
        print(" (no formats returned — if a JS-runtime warning appears above, re-run Step 1)")
    print()
''')

md("""## Step 4 — Download videos

We name each case `case_NN` by playlist position (stable, filesystem-safe) and
keep the original title in `metadata/playlist_index.json` for traceability.
Downloads the smallest mp4 that's still reasonable quality, capped at `MAX_HEIGHT`,
with progressively looser fallbacks down to a fully unrestricted `best`, so any
non-DRM format actually listed in Step 3c can still be picked up. No `ext=`
filters — the merge step remuxes whatever container yt-dlp picks into mp4.
No `player_client` pin — see the Step 3c note on why.

**Important — DRM is a hard stop.** Some videos are served *only* via
DRM-protected streams (check Step 3c's output — every format line tagged
`DRM`). yt-dlp cannot and will not decrypt DRM content; that's intentional, not
a bug to work around. Those videos are simply excluded from the dataset;
failures are labeled `drm_protected` below so you can tell them apart from ones
that just need a format tweak.

Videos are fetched **one at a time** so a single failure doesn't abort the
whole batch.""")

code('''import subprocess, os, glob, json

MAX_HEIGHT = 720   # lower = smaller files, faster; raise if you need higher-res frames

with open(f"{META_DIR}/playlist_index.json") as f:
    playlist_index = json.load(f)
if PLAYLIST_END:
    playlist_index = [e for e in playlist_index if PLAYLIST_START <= e["index"] <= PLAYLIST_END]

def classify_failure(stderr):
    s = stderr.lower()
    if "drm protected" in s or "drm-protected" in s:
        return "drm_protected"          # unsupported by design, not fixable here
    if "sign in to confirm your age" in s:
        return "age_restricted_needs_cookies"
    if "no supported javascript runtime" in s:
        return "missing_js_runtime_rerun_step1"   # Deno lost from PATH — re-run Step 1
    if "requested format is not available" in s:
        return "no_compatible_format"
    return "other"

failed = []
for entry in playlist_index:
    idx, vid_id, title = entry["index"], entry["video_id"], entry["title"]
    case = f"case_{idx:02d}"
    url = f"https://www.youtube.com/watch?v={vid_id}"
    out_tmpl = f"{VIDEO_DIR}/{case}.%(ext)s"

    cmd = [
        "yt-dlp",
        "-f", f"bestvideo[height<={MAX_HEIGHT}]+bestaudio/best[height<={MAX_HEIGHT}]/bestvideo+bestaudio/best",
        "--merge-output-format", "mp4",
        "-o", out_tmpl,
        url,
    ]
    if COOKIES_FILE:
        cmd[1:1] = ["--cookies", COOKIES_FILE]

    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        reason = classify_failure(proc.stderr)
        err_lines = proc.stderr.strip().splitlines() if proc.stderr.strip() else ["unknown error"]
        print(f"[FAIL] {case} ({vid_id}) - {title}  [{reason}]")
        # Show warnings too (e.g. JS-runtime warnings), not just the final error.
        for ln in err_lines:
            if ln.startswith(("WARNING", "ERROR")):
                print("  ", ln[:300])
        failed.append({"case": case, "video_id": vid_id, "title": title, "reason": reason})
    else:
        print(f"[ok]   {case} ({vid_id}) - {title}")

with open(f"{META_DIR}/failed_downloads.json", "w") as f:
    json.dump(failed, f, indent=1)

vids = sorted(glob.glob(f"{VIDEO_DIR}/*.mp4"))
n_drm = sum(1 for x in failed if x["reason"] == "drm_protected")
print(f"\\nDownloaded {len(vids)}/{len(playlist_index)} videos. {len(failed)} failed "
      f"({n_drm} DRM-protected/unsupported, {len(failed) - n_drm} other) — see metadata/failed_downloads.json.")
for v in vids:
    print(" ", os.path.basename(v), f"{os.path.getsize(v)/1e6:.1f} MB")
''')

md("""## Step 5 — Extract frames + audio, then delete the raw video

Raw mp4s are the bulk of disk usage; once frames+audio are extracted we remove
them to stay under Kaggle's working-directory quota. Comment out the `os.remove`
line if you want to keep the source videos in the dataset too (uses much more disk).""")

code("""import subprocess, os, glob

KEEP_RAW_VIDEO = False   # True keeps the mp4 in the dataset (much larger output)

results = []
for vid in sorted(glob.glob(f"{VIDEO_DIR}/*.mp4")):
    case = os.path.splitext(os.path.basename(vid))[0]
    fdir = f"{FRAMES_DIR}/{case}"; os.makedirs(fdir, exist_ok=True)

    subprocess.run(["ffmpeg", "-i", vid, "-vf", f"fps={FPS}",
                    "-q:v", "2", f"{fdir}/%06d.jpg", "-y",
                    "-loglevel", "error"], check=True)
    n_frames = len(os.listdir(fdir))

    wav = f"{AUDIO_DIR}/{case}.wav"
    subprocess.run(["ffmpeg", "-i", vid, "-ar", str(AUDIO_SR), "-ac", "1",
                    wav, "-y", "-loglevel", "error"], check=True)

    results.append({"case": case, "frames": n_frames,
                    "audio": os.path.basename(wav),
                    "size_mb": round(os.path.getsize(wav) / 1e6, 2)})
    print(f"{case}: {n_frames} frames, audio {results[-1]['size_mb']} MB")

    if not KEEP_RAW_VIDEO:
        os.remove(vid)

import json
with open(f"{META_DIR}/extraction_summary.json", "w") as f:
    json.dump(results, f, indent=1)
if not KEEP_RAW_VIDEO and os.path.isdir(VIDEO_DIR) and not os.listdir(VIDEO_DIR):
    os.rmdir(VIDEO_DIR)
print("\\nDone.")
""")

md("""## Step 6 — Sanity check + disk usage

Confirms every case has both frames and audio, and reports total dataset size
before you commit the notebook (Kaggle free tier caps working-dir output around
20 GB — check this before running the full playlist).""")

code("""import os, glob

def dir_size_mb(path):
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            total += os.path.getsize(os.path.join(root, f))
    return total / 1e6

cases_frames = {os.path.basename(d) for d in glob.glob(f"{FRAMES_DIR}/*") if os.path.isdir(d)}
cases_audio  = {os.path.splitext(os.path.basename(f))[0] for f in glob.glob(f"{AUDIO_DIR}/*.wav")}

missing_audio  = cases_frames - cases_audio
missing_frames = cases_audio - cases_frames
print("Cases with frames:", len(cases_frames))
print("Cases with audio :", len(cases_audio))
if missing_audio:  print("  MISSING audio for:", missing_audio)
if missing_frames: print("  MISSING frames for:", missing_frames)

print(f"\\nTotal dataset size: {dir_size_mb(OUT_ROOT):.1f} MB")
print(f"  frames: {dir_size_mb(FRAMES_DIR):.1f} MB")
print(f"  audio:  {dir_size_mb(AUDIO_DIR):.1f} MB")
""")

md("""## Next steps

1. **Commit this notebook** (Save Version → Save & Run All) so the extracted
   frames/audio land in a durable Output, then **"New Dataset"** from that output.
2. Attach the resulting dataset to the SurgMotion fine-tuning notebook as
   `ENT_INPUT = "/kaggle/input/<your-dataset-name>"`, with:
   - `FRAMES_SRC = f"{ENT_INPUT}/frames"`
   - audio at `f"{ENT_INPUT}/audio"` for the Whisper transcription step.
3. Once satisfied with a small `PLAYLIST_END` test run, raise it (or set to `None`)
   and re-run for the full playlist, watching disk usage in Step 6.
""")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
        "kaggle": {"accelerator": "none", "dataSources": [], "isInternetEnabled": True,
                   "language": "python", "sourceType": "notebook"},
    },
    "nbformat": 4, "nbformat_minor": 5,
}

with open("ent_playlist_to_kaggle_dataset.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print("Wrote ent_playlist_to_kaggle_dataset.ipynb with", len(cells), "cells")
