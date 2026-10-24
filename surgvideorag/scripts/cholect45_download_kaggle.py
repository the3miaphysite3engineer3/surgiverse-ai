# =====================================================================
# CholecT45 downloader for a Kaggle notebook cell
# =====================================================================
# Requires: Settings -> Internet = ON.
#
# CholecT45.zip is ~54 GB and CANNOT be fully downloaded+extracted on Kaggle.
# This script fetches ONLY the frames you need via HTTP range requests
# (remotezip), building the data/VID<nn>/<frame:06d>.png layout the SSG-VQA
# eval loader expects.
#
# MODE = "ssgvqa"  -> read your attached ssg-qa folder, collect every (VID, frame)
#                     it references, and download EXACTLY those frames so the two
#                     line up automatically (no orphan QA, no wasted frames).
# MODE = "selective" -> download all frames for a chosen list of videos.
# MODE = "full"      -> wget+unzip the whole 54 GB (will NOT fit on Kaggle).
#
# License: CC BY-NC-SA 4.0. Cite Nwoye et al., "Rendezvous", MedIA 2022.
# =====================================================================
import os, re, sys, subprocess, glob

CHOLECT45_URL = "https://s3.unistra.fr/camma_public/datasets/cholect45/CholecT45.zip"
DEST          = "/kaggle/working"          # extracts to DEST/CholecT45/...
MODE          = "ssgvqa"                    # "ssgvqa" | "selective" | "full"

# --- ssgvqa mode options ---
SSGVQA_ROOT        = None                   # path to ssg-qa; None = auto-discover
SSGVQA_VIDS        = ["VID01"]              # restrict to these VIDs; None = ALL 45
MAX_FRAMES_PER_VID = None                   # cap frames/video; None = all referenced

# --- selective mode options ---
SELECT_VIDS        = ["VID01", "VID02"]
SELECT_MAX_FRAMES  = 400


def _human(n):
    for u in ("B", "KB", "MB", "GB"):
        if n < 1024:
            return f"{n:.1f}{u}"
        n /= 1024
    return f"{n:.1f}TB"

def _norm_vid(name):
    m = re.match(r"(VID\d+)", name)
    return m.group(1) if m else name

def _find_ssgqa_root():
    if SSGVQA_ROOT and os.path.isdir(SSGVQA_ROOT):
        return SSGVQA_ROOT
    hits = [f for f in glob.glob("/kaggle/input/**/VID*/*.txt", recursive=True)
            if re.match(r"^\d+\.txt$", os.path.basename(f))]
    if not hits:
        return None
    # the ssg-qa root is two levels up from a VID/<frame>.txt
    return os.path.dirname(os.path.dirname(hits[0]))

def _referenced_pairs(root):
    """Collect {VIDnn: sorted([frame_ints])} actually present in the QA folder."""
    want = {}
    for txt in glob.glob(os.path.join(root, "VID*", "*.txt")):
        base = os.path.basename(txt)
        if not re.match(r"^\d+\.txt$", base):
            continue
        vid = _norm_vid(os.path.basename(os.path.dirname(txt)))
        if SSGVQA_VIDS and vid not in SSGVQA_VIDS:
            continue
        want.setdefault(vid, set()).add(int(base[:-4]))
    out = {}
    for v, frames in want.items():
        fr = sorted(frames)
        if MAX_FRAMES_PER_VID:
            fr = fr[:MAX_FRAMES_PER_VID]
        out[v] = fr
    return out


if MODE == "full":
    zip_path = "/kaggle/working/CholecT45.zip"
    print("FULL mode: ~54 GB. Run `!df -h` first; this likely will NOT fit on Kaggle.")
    subprocess.run(["wget", "-c", "-O", zip_path, CHOLECT45_URL], check=True)
    subprocess.run(["unzip", "-q", "-o", zip_path, "-d", DEST], check=True)
    os.remove(zip_path)
    print("Full extraction done.")

else:
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "remotezip"], check=False)
    from remotezip import RemoteZip
    ANN_DIRS = ("/dict/", "/instrument/", "/verb/", "/target/", "/triplet/")

    # Decide which (VID, frame) pairs we want.
    want = {}
    if MODE == "ssgvqa":
        root = _find_ssgqa_root()
        if root is None:
            print("ssg-qa folder not found under /kaggle/input. Attach it (folder of "
                  "VID*/<frame>.txt) or set SSGVQA_ROOT. Aborting.")
            raise SystemExit
        want = _referenced_pairs(root)
        print(f"ssg-qa root: {root}")
        print(f"Referenced: {len(want)} videos, "
              f"{sum(len(v) for v in want.values())} frames "
              f"({'restricted to '+','.join(SSGVQA_VIDS) if SSGVQA_VIDS else 'ALL 45 videos'}).")
    else:  # selective
        want = {v: None for v in SELECT_VIDS}  # None -> take all frames for that VID

    with RemoteZip(CHOLECT45_URL) as rz:
        infos = rz.infolist()
        # Map (VIDnn, frame_int) -> member name for every frame png in the zip.
        frame_member = {}
        for inf in infos:
            m = re.search(r"(VID\d+)/0*(\d+)\.png$", inf.filename)
            if m:
                frame_member[(m.group(1), int(m.group(2)))] = inf.filename

        # Build the target member list.
        targets = []
        for vid, frames in want.items():
            if frames is None:  # selective: all frames of this VID, optionally capped
                vid_frames = sorted(k[1] for k in frame_member if k[0] == vid)
                if MODE == "selective" and SELECT_MAX_FRAMES:
                    vid_frames = vid_frames[:SELECT_MAX_FRAMES]
                frames = vid_frames
            for fr in frames:
                name = frame_member.get((vid, fr))
                if name:
                    targets.append(name)

        # Always include the (small) annotation + dict + doc files.
        ann = [i.filename for i in infos
               if any(d in i.filename for d in ANN_DIRS)
               or i.filename.rstrip("/").endswith(("README.md", "LICENSE"))]
        all_targets = ann + targets
        size = sum(i.file_size for i in infos if i.filename in set(all_targets))
        print(f"Fetching {len(targets)} frames + {len(ann)} annotation/doc files "
              f"~ {_human(size)} uncompressed. (Each frame = one HTTP range request.)")

        miss = sum(len(f) for f in want.values() if f) - len(targets) if MODE == "ssgvqa" else 0
        if miss > 0:
            print(f"  note: {miss} referenced frames were not found in the zip (skipped).")

        for k, n in enumerate(all_targets):
            try:
                rz.extract(n, path=DEST)
            except Exception as e:
                print(f"  extract failed for {n}: {e}")
            if (k + 1) % 250 == 0:
                print(f"  ...{k + 1}/{len(all_targets)} extracted")

    root = os.path.join(DEST, "CholecT45")
    print("Done ->", root)
    if os.path.isdir(root):
        print("Top-level:", sorted(os.listdir(root)))
        ndata = len(glob.glob(os.path.join(root, "data", "VID*", "*.png")))
        print(f"Frames on disk: {ndata}  (SSG-VQA loader will resolve these)")
