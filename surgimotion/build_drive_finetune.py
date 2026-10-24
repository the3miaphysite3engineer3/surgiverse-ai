"""Builds the Kaggle notebook: fine-tune SurgMotion on the ENT dataset hosted on
Google Drive (frames/videos + audio + captions), for VR surgical-simulation
correction research. Emits surgmotion_ent_drive_finetune.ipynb"""
import json

cells = []

def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text})

def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": text})

# ---------------------------------------------------------------- title
md("""# Fine-tuning **SurgMotion** on the ENT Surgical Dataset (Google Drive) — 2×T4

**Research goal:** adapt the [SurgMotion](https://github.com/CAIR-HKISI/SurgMotion)
surgical video foundation model to **ENT surgical phase recognition**, supervised
only by the **narration captions** that ship with the videos — no manual frame
annotation. The deliverable is a fine-tuned model plus a rigorous evaluation
suitable for a publication.

**Pipeline:**
1. Download the dataset archive from Google Drive and **auto-discover its layout**.
2. Parse the **captions** (`.srt` / `.vtt` / Whisper JSON) into timestamped segments.
3. Use **Gemini** to clean each segment and tag it with a surgical phase → weak
   frame-level labels. (Keyword fallback if no API key.)
4. Build SurgMotion-format metadata + dense 64-frame clips.
5. Train a **probing head on the frozen SurgMotion-L backbone**.
6. **Evaluate** with the metrics the surgical-workflow literature expects:
   frame-wise accuracy, per-phase precision/recall/Jaccard, macro-F1, confusion
   matrix, and per-video breakdowns.

**Kaggle settings:** Accelerator **GPU T4 ×2**, Internet **On**, and (for step 3)
`GEMINI_API_KEY` in **Add-ons → Secrets**.

---

## ⚠️ What "fine-tuning" means here — say it precisely in the paper

A ViT-L video encoder over 64-frame clips will not full-fine-tune in 2×16 GB.
We **freeze the backbone and train a temporal probing head** — the mode
SurgMotion's own repo supports and benchmarks. This is *representation reuse /
linear-probing-style adaptation*, and the paper should describe it that way.
It is also scientifically convenient: with the backbone frozen, every result
isolates (a) the quality of SurgMotion's representations on ENT and (b) the
quality of the narration-derived labels — which is exactly the paper's story.
""")

# ---------------------------------------------------------------- step 0
md("""## Step 0 — Environment check""")

code("""import torch, subprocess
print("torch:", torch.__version__, "| CUDA:", torch.version.cuda)
print("GPUs:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  cuda:{i}  {p.name}  {p.total_memory/1e9:.1f} GB")
assert torch.cuda.device_count() >= 1, "Enable GPU T4 x2 in Kaggle settings."
""")

# ---------------------------------------------------------------- step 1
md("""## Step 1 — Install dependencies and clone SurgMotion""")

code("""import subprocess, sys, os

subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "gdown", "huggingface_hub", "google-generativeai",
                "timm", "einops", "pyyaml", "pandas", "opencv-python-headless"], check=False)

WORK = "/kaggle/working"
REPO = f"{WORK}/SurgMotion"
if not os.path.isdir(REPO):
    subprocess.run(["git", "clone", "--depth", "1",
                    "https://github.com/CAIR-HKISI/SurgMotion.git", REPO], check=True)
os.chdir(REPO)
r = subprocess.run([sys.executable, "-m", "pip", "install", "-e", ".", "--no-deps"],
                   capture_output=True, text=True)
print(r.stdout[-1500:], r.stderr[-1500:])
sys.path.insert(0, REPO)
print("Repo:", REPO)
""")

# ---------------------------------------------------------------- step 2
md("""## Step 2 — Download the dataset from Google Drive

`gdown --fuzzy` handles Drive's share-link format and the large-file confirmation
interstitial. If the file is restricted, set its sharing to **"Anyone with the
link"** first, or the download returns an HTML warning page instead of the archive
(the size check below catches that).""")

code('''import subprocess, os, glob

DRIVE_URL = "https://drive.google.com/file/d/177PH24u5FlqKPpyfVckLd3a6Ke8j25wM/view?usp=sharing"
DL_DIR    = "/kaggle/working/download"
os.makedirs(DL_DIR, exist_ok=True)

archive = f"{DL_DIR}/ent_dataset"   # extension appended by gdown
existing = glob.glob(f"{DL_DIR}/ent_dataset*")
if existing:
    archive = existing[0]
    print("Already downloaded:", archive)
else:
    proc = subprocess.run(["gdown", "--fuzzy", DRIVE_URL, "-O", archive],
                          capture_output=True, text=True)
    print(proc.stdout[-2000:]); print(proc.stderr[-2000:])
    proc.check_returncode()

size_mb = os.path.getsize(archive) / 1e6
print(f"\\nArchive: {archive}  ({size_mb:.1f} MB)")
if size_mb < 1:
    raise RuntimeError(
        "File is suspiciously small — Drive likely returned an HTML permission page. "
        "Set sharing to 'Anyone with the link' and delete /kaggle/working/download to retry.")
''')

md("""### Extract

Detects the container from the file's magic bytes rather than trusting the
extension (gdown often saves without one).""")

code('''import shutil, os, subprocess

EXTRACT_ROOT = "/kaggle/working/ent_raw"

def sniff(path):
    with open(path, "rb") as f:
        head = f.read(8)
    if head[:2] == b"PK":            return "zip"
    if head[:2] == b"\\x1f\\x8b":      return "gztar"
    if head[:6] == b"7z\\xbc\\xaf\\x27\\x1c": return "7z"
    if head[:4] == b"Rar!":          return "rar"
    return "unknown"

if not os.path.isdir(EXTRACT_ROOT) or not os.listdir(EXTRACT_ROOT):
    os.makedirs(EXTRACT_ROOT, exist_ok=True)
    kind = sniff(archive)
    print("Detected container:", kind)
    if kind in ("zip", "gztar"):
        shutil.unpack_archive(archive, EXTRACT_ROOT, format=kind)
    elif kind == "7z":
        subprocess.run(["pip", "install", "-q", "py7zr"], check=False)
        import py7zr
        with py7zr.SevenZipFile(archive, "r") as z:
            z.extractall(EXTRACT_ROOT)
    else:
        raise RuntimeError(f"Unsupported/unknown archive type: {kind}")
else:
    print("Already extracted.")

print("\\nTop level of", EXTRACT_ROOT)
for p in sorted(os.listdir(EXTRACT_ROOT))[:20]:
    print(" ", p)
''')

# ---------------------------------------------------------------- step 3 discover
md("""## Step 3 — Auto-discover the archive layout

We don't assume a folder structure. This walks the extracted tree and classifies
what it finds: frame directories, videos, audio, and captions. Read its output
before continuing — everything downstream keys off `ASSETS`.""")

code('''import os, glob, collections, json

IMG_EXT = {".jpg", ".jpeg", ".png"}
VID_EXT = {".mp4", ".mkv", ".webm", ".avi", ".mov"}
AUD_EXT = {".wav", ".mp3", ".m4a", ".flac", ".aac"}
CAP_EXT = {".srt", ".vtt", ".json", ".txt"}

frame_dirs, videos, audios, captions = {}, [], [], []

for root, dirs, files in os.walk(EXTRACT_ROOT):
    exts = collections.Counter(os.path.splitext(f)[1].lower() for f in files)
    n_img = sum(v for k, v in exts.items() if k in IMG_EXT)
    if n_img >= 10:                                  # a frame directory
        frame_dirs[root] = n_img
    for f in files:
        e = os.path.splitext(f)[1].lower()
        p = os.path.join(root, f)
        if e in VID_EXT: videos.append(p)
        elif e in AUD_EXT: audios.append(p)
        elif e in CAP_EXT: captions.append(p)

print(f"frame directories : {len(frame_dirs)}")
for d, n in list(frame_dirs.items())[:5]:
    print(f"   {n:6d} imgs  {os.path.relpath(d, EXTRACT_ROOT)}")
print(f"videos   : {len(videos)}"); [print("  ", os.path.relpath(v, EXTRACT_ROOT)) for v in videos[:5]]
print(f"audio    : {len(audios)}"); [print("  ", os.path.relpath(a, EXTRACT_ROOT)) for a in audios[:5]]
print(f"captions : {len(captions)}"); [print("  ", os.path.relpath(c, EXTRACT_ROOT)) for c in captions[:8]]

ASSETS = {"frame_dirs": frame_dirs, "videos": videos, "audios": audios, "captions": captions}
if not frame_dirs and not videos:
    raise RuntimeError("No frames or videos found — inspect EXTRACT_ROOT manually.")
if not captions:
    print("\\nWARNING: no caption files found. Step 5 needs captions to build labels.")
''')

# ---------------------------------------------------------------- step 4 config
md("""## Step 4 — Configuration

**Edit `PHASE_NAMES` to your ENT taxonomy.** The list index *is* the integer
`Phase_GT` used everywhere downstream, and it also fixes the row/column order of
the confusion matrix in Step 10 — so keep it in chronological surgical order,
which makes adjacent-phase confusion (expected, at boundaries) visually distinct
from distant-phase confusion (a real failure).""")

code('''# ============================ EDIT ME ============================
PHASE_NAMES = [
    "Preparation",
    "Exposure",
    "Resection",
    "Hemostasis",
    "Closure",
]
NUM_CLASSES = len(PHASE_NAMES)

WINDOW_SIZE = 64      # SurgMotion clip length (frames)
STRIDE      = 1
FPS         = 1       # frames per second sampled; FPS x WINDOW_SIZE = temporal span
RESOLUTION  = 224

DATA_ROOT   = "/kaggle/working/ENT"
FRAMES_ROOT = f"{DATA_ROOT}/frames"
import os
os.makedirs(FRAMES_ROOT, exist_ok=True)
print("Phases:", dict(enumerate(PHASE_NAMES)))
print(f"Temporal span per clip: {WINDOW_SIZE * FPS}s")
''')

md("""### If the archive has videos but no frames, extract them at `FPS`

Skipped automatically when frame directories were already discovered.""")

code('''import subprocess, os, shutil

if ASSETS["frame_dirs"]:
    # Normalize discovered frame dirs into FRAMES_ROOT/case_XX/
    for i, d in enumerate(sorted(ASSETS["frame_dirs"]), 1):
        case = f"case_{i:02d}"
        dst = f"{FRAMES_ROOT}/{case}"
        if not os.path.exists(dst):
            shutil.copytree(d, dst)
    print("Linked", len(ASSETS["frame_dirs"]), "frame dirs into", FRAMES_ROOT)
else:
    for i, vid in enumerate(sorted(ASSETS["videos"]), 1):
        case = f"case_{i:02d}"
        out = f"{FRAMES_ROOT}/{case}"
        if os.path.isdir(out) and os.listdir(out):
            continue
        os.makedirs(out, exist_ok=True)
        subprocess.run(["ffmpeg", "-i", vid, "-vf", f"fps={FPS}", "-q:v", "2",
                        f"{out}/%06d.jpg", "-y", "-loglevel", "error"], check=True)
        print(case, "<-", os.path.basename(vid), len(os.listdir(out)), "frames")

CASES = sorted(os.listdir(FRAMES_ROOT))
print("\\nCases:", len(CASES), CASES[:6])
''')

# ---------------------------------------------------------------- step 5 captions
md("""## Step 5 — Parse captions into timestamped segments

Handles `.srt`, `.vtt`, and Whisper-style `.json`. Each caption file is matched to
a case by filename similarity; check the printed mapping — a wrong pairing silently
corrupts every label downstream.""")

code(r'''import re, os, json, glob, difflib

def parse_srt_vtt(path):
    """Return [{start,end,text}] from an .srt or .vtt file."""
    txt = open(path, encoding="utf-8", errors="replace").read()
    txt = re.sub(r"^WEBVTT.*?\n\n", "", txt, flags=re.S)   # strip vtt header
    ts = r"(\d{1,2}:\d{2}:\d{2}[,.]\d{3})\s*-->\s*(\d{1,2}:\d{2}:\d{2}[,.]\d{3})"
    segs = []
    for m in re.finditer(ts + r"(.*?)(?=\n\s*\n|\Z)", txt, flags=re.S):
        def sec(t):
            t = t.replace(",", ".")
            h, mnt, s = t.split(":")
            return int(h) * 3600 + int(mnt) * 60 + float(s)
        body = re.sub(r"<[^>]+>", "", m.group(3))          # strip vtt inline tags
        body = " ".join(l.strip() for l in body.strip().splitlines()
                        if not l.strip().isdigit())
        if body:
            segs.append({"start": sec(m.group(1)), "end": sec(m.group(2)), "text": body})
    return segs

def parse_json(path):
    data = json.load(open(path, encoding="utf-8"))
    if isinstance(data, dict) and "segments" in data:
        data = data["segments"]
    return [{"start": float(s["start"]), "end": float(s["end"]),
             "text": s.get("text", "").strip()} for s in data]

def load_captions(path):
    e = os.path.splitext(path)[1].lower()
    if e in (".srt", ".vtt"): return parse_srt_vtt(path)
    if e == ".json":          return parse_json(path)
    raise ValueError(f"Unhandled caption type: {e}")

# Match caption files to cases by fuzzy filename similarity.
cap_files = [c for c in ASSETS["captions"] if os.path.splitext(c)[1].lower() in (".srt", ".vtt", ".json")]
source_names = ([os.path.basename(d) for d in sorted(ASSETS["frame_dirs"])]
                if ASSETS["frame_dirs"] else
                [os.path.splitext(os.path.basename(v))[0] for v in sorted(ASSETS["videos"])])

case_caps = {}
for case, src in zip(CASES, source_names):
    stems = {os.path.splitext(os.path.basename(c))[0]: c for c in cap_files}
    best = difflib.get_close_matches(src, list(stems), n=1, cutoff=0.0)
    if best:
        case_caps[case] = stems[best[0]]

TR_DIR = f"{DATA_ROOT}/transcripts"; os.makedirs(TR_DIR, exist_ok=True)
print(f"{'case':10s} {'caption file':45s} segments")
for case, cap in case_caps.items():
    segs = load_captions(cap)
    json.dump(segs, open(f"{TR_DIR}/{case}.json", "w"), indent=1)
    print(f"{case:10s} {os.path.basename(cap)[:45]:45s} {len(segs)}")
print("\\nVERIFY the case -> caption pairing above before continuing.")
''')

# ---------------------------------------------------------------- step 6 gemini
md("""## Step 6 — Clean captions + tag phases with Gemini → `labels.csv`

Gemini both fixes surgical terminology in the caption text *and* assigns each
segment a phase, in one structured-JSON call. Falls back to keyword matching if
no `GEMINI_API_KEY` secret is present.

Segments Gemini marks `None` (intro, non-operative, unclear) leave their frames
**unlabeled and dropped** — better than guessing.""")

code('''import os, json, glob, time, bisect, subprocess, sys
import pandas as pd

GEMINI_MODEL = "gemini-3.5-flash"   # if this 404s, try "gemini-2.5-flash"
GEMINI_BATCH = 25

PHASE_KEYWORDS = {   # fallback + prior; tune to your procedures
    0: ["prepare", "position", "drape", "anaesth", "set up", "introduce the scope"],
    1: ["expose", "incision", "elevate", "flap", "identify", "landmark"],
    2: ["resect", "remove", "drill", "dissect", "excise", "biopsy", "shave", "adenoid"],
    3: ["bleed", "haemosta", "hemosta", "cauter", "coagulat", "pack", "control"],
    4: ["close", "suture", "dressing", "complete", "finish", "withdraw the scope"],
}

key = ""
try:
    from kaggle_secrets import UserSecretsClient
    key = UserSecretsClient().get_secret("GEMINI_API_KEY")
except Exception:
    key = os.environ.get("GEMINI_API_KEY", "")

def keyword_phase(text):
    t = text.lower()
    for ph, kws in PHASE_KEYWORDS.items():
        if any(k in t for k in kws):
            return ph
    return None

if key:
    import google.generativeai as genai
    genai.configure(api_key=key)
    model = genai.GenerativeModel(
        GEMINI_MODEL,
        generation_config={"response_mime_type": "application/json", "temperature": 0.0})
    PHASE_LIST = ", ".join(f'"{p}"' for p in PHASE_NAMES)
    SYS = (
        "You are an expert ENT surgeon and medical transcription editor. You receive "
        "caption segments from a recorded ENT surgery with intraoperative voiceover. "
        "For EACH segment: (1) correct transcription errors, anatomy/instrument "
        "terminology, punctuation - stay faithful, do NOT invent content; "
        f"(2) choose the single surgical phase it describes from [{PHASE_LIST}], "
        'or "None" if intro/non-operative/unclear. '
        'Return ONLY a JSON array of {"idx": int, "text": str, "phase": str}.'
    )

    def tag_batch(items):
        payload = json.dumps([{"idx": i, "text": t} for i, t in items], ensure_ascii=False)
        for attempt in range(4):
            try:
                resp = model.generate_content(SYS + "\\n\\nSEGMENTS:\\n" + payload)
                return {int(d["idx"]): (d.get("text",""), d.get("phase","None"))
                        for d in json.loads(resp.text)}
            except Exception as e:
                print("  retry", attempt, repr(e)[:100]); time.sleep(2*(attempt+1))
        return {}
else:
    print("No GEMINI_API_KEY — falling back to keyword matching only.")

name_to_idx = {n.lower(): i for i, n in enumerate(PHASE_NAMES)}
rows = []
for tj in sorted(glob.glob(f"{TR_DIR}/*.json")):
    case = os.path.splitext(os.path.basename(tj))[0]
    segs = json.load(open(tj))

    if key:
        phases = [None] * len(segs)
        for b in range(0, len(segs), GEMINI_BATCH):
            chunk = segs[b:b+GEMINI_BATCH]
            mp = tag_batch([(b+k, s["text"]) for k, s in enumerate(chunk)])
            for k, s in enumerate(chunk):
                text, ph = mp.get(b+k, (s["text"], "None"))
                s["text"] = text
                phases[b+k] = name_to_idx.get(str(ph).strip().lower(), None)
        json.dump(segs, open(f"{TR_DIR}/{case}_refined.json", "w"), indent=1)
    else:
        phases = [keyword_phase(s["text"]) for s in segs]

    starts = [s["start"] for s in segs]
    frames = sorted(glob.glob(f"{FRAMES_ROOT}/{case}/*.jpg"))
    labeled = 0
    for i in range(len(frames)):                 # frame i ~ t = i/FPS seconds
        t = i / FPS
        j = bisect.bisect_right(starts, t) - 1
        ph = phases[j] if j >= 0 else None
        if ph is None:
            continue
        rows.append({"Case_ID": case, "Frame": i, "Phase_GT": ph})
        labeled += 1
    print(f"{case}: {labeled}/{len(frames)} frames labeled")

labels = pd.DataFrame(rows)
LABELS_CSV = f"{DATA_ROOT}/labels.csv"
labels.to_csv(LABELS_CSV, index=False)
print("\\nTotal weak labels:", len(labels))
print(labels.Phase_GT.value_counts().rename(index=dict(enumerate(PHASE_NAMES))))
''')

md("""> **Spot-check before training.** Pull 10 random labeled frames per phase and
> look at them. Narration lags or leads the action, and a systematic offset here
> becomes a systematic error in every downstream number you report.""")

# ---------------------------------------------------------------- step 7 metadata + clips
md("""## Step 7 — Build metadata, split by case, generate dense 64-frame clips

Splitting **by case** (not by frame) is essential: neighboring 1-fps frames are
near-duplicates, so a frame-level split leaks the test set into training and
inflates accuracy dramatically.""")

code('''import os, glob, random, pandas as pd

df_rows = []
for case in CASES:
    frames = sorted(glob.glob(f"{FRAMES_ROOT}/{case}/*.jpg"))
    sub = labels[labels.Case_ID == case]
    lut = dict(zip(sub.Frame, sub.Phase_GT))
    for i, fp in enumerate(frames):
        if i in lut:
            df_rows.append((case, fp, int(lut[i]), PHASE_NAMES[int(lut[i])]))
df = pd.DataFrame(df_rows, columns=["Case_ID", "Frame_Path", "Phase_GT", "Phase_Name"])
print("Labeled frames:", len(df), "| cases:", df.Case_ID.nunique())

cases = sorted(df.Case_ID.unique()); random.Random(0).shuffle(cases)
n = len(cases); n_tr = max(1, int(0.7*n)); n_va = max(1, int(0.15*n))
split_of = {"train": set(cases[:n_tr]), "val": set(cases[n_tr:n_tr+n_va]),
            "test": set(cases[n_tr+n_va:]) or set(cases[n_tr:n_tr+n_va])}

splits = {}
for name, cset in split_of.items():
    p = f"{DATA_ROOT}/{name}_metadata.csv"
    df[df.Case_ID.isin(cset)].to_csv(p, index=False)
    splits[name] = p
    print(f"{name:5s} {len(cset)} cases, {(df.Case_ID.isin(cset)).sum()} frames")

CLIPS_DIR = f"{DATA_ROOT}/clips_{WINDOW_SIZE}f"; os.makedirs(CLIPS_DIR, exist_ok=True)

def gen_clips(meta_csv, out_csv):
    d = pd.read_csv(meta_csv); out = []
    for case, g in d.groupby("Case_ID"):
        g = g.reset_index(drop=True)
        paths, labs = g.Frame_Path.tolist(), g.Phase_GT.tolist()
        for end in range(len(g)):
            idx = [max(0, j) for j in range(end - (WINDOW_SIZE-1)*STRIDE, end+1, STRIDE)]
            out.append({"Case_ID": case,
                        "Clip_Frames": ",".join(paths[j] for j in idx),
                        "Phase_GT": labs[end],                # label = last frame
                        "Phase_Name": PHASE_NAMES[labs[end]]})
    pd.DataFrame(out).to_csv(out_csv, index=False)
    return len(out)

clip_csvs = {}
for name, meta in splits.items():
    o = f"{CLIPS_DIR}/{name}_dense_{WINDOW_SIZE}f_detailed.csv"
    print(name, "clips:", gen_clips(meta, o))
    clip_csvs[name] = o
''')

# ---------------------------------------------------------------- step 8 ckpt + config
md("""## Step 8 — Fetch the SurgMotion-L checkpoint and build the ENT config

We patch a **shipped** SurgMotion config rather than hand-writing YAML, so field
names match whatever repo version you cloned.""")

code('''from huggingface_hub import hf_hub_download
import glob, yaml, os

CKPT_DIR = f"{REPO}/ckpts"; os.makedirs(CKPT_DIR, exist_ok=True)
ckpt_path = hf_hub_download("CAIR-HKISI/SurgMotion", "SurgMotion-vitl.pt",
                            local_dir=CKPT_DIR, local_dir_use_symlinks=False)
print("ckpt:", ckpt_path, f"{os.path.getsize(ckpt_path)/1e9:.2f} GB")

cands = glob.glob(f"{REPO}/configs/foundation_model_probing/surgmotion/**/*vitl*64f*.yaml",
                  recursive=True)
print("template:", cands[:1] or "none found")

def patch(o):
    if isinstance(o, dict):
        out = {}
        for k, v in o.items():
            kl = str(k).lower()
            if kl in ("num_classes","n_classes","nb_classes","num_class"): out[k] = NUM_CLASSES
            elif kl in ("checkpoint","pretrained","ckpt","checkpoint_path","pretrain_path"): out[k] = ckpt_path
            elif kl in ("batch_size","batch_size_per_gpu"): out[k] = 2
            elif kl in ("num_workers","workers"): out[k] = 2
            elif kl in ("resolution","crop_size","img_size","input_size"): out[k] = RESOLUTION
            elif kl in ("frames_per_clip","num_frames","frames","clip_len","window_size"): out[k] = WINDOW_SIZE
            elif kl in ("use_fp16","fp16","mixed_precision","amp"): out[k] = True
            else: out[k] = patch(v)
        return out
    if isinstance(o, list): return [patch(x) for x in o]
    if isinstance(o, str):
        s = o
        for tok in ("AutoLaparo","autolaparo","Autolaparo"): s = s.replace(tok, "ENT")
        if "train_dense" in s: s = clip_csvs["train"]
        elif "val_dense" in s: s = clip_csvs["val"]
        elif "test_dense" in s: s = clip_csvs["test"]
        return s
    return o

ENT_CFG = f"{REPO}/configs/foundation_model_probing/surgmotion/ENT/surgmotion_vitl_64f_ent.yaml"
os.makedirs(os.path.dirname(ENT_CFG), exist_ok=True)
if cands:
    cfg = patch(yaml.safe_load(open(cands[0])))
else:
    cfg = {"model_name":"surgmotion","model_type":"surgmotion","backbone":"vitl",
           "checkpoint":ckpt_path,"num_classes":NUM_CLASSES,"resolution":RESOLUTION,
           "num_frames":WINDOW_SIZE,"batch_size":2,"num_workers":2,"use_fp16":True,
           "epochs":4,"lr":1e-3,"dataset":"ENT",
           "train_csv":clip_csvs["train"],"val_csv":clip_csvs["val"],"test_csv":clip_csvs["test"],
           "frames_root":FRAMES_ROOT,"data_root":DATA_ROOT}
yaml.safe_dump(cfg, open(ENT_CFG,"w"), sort_keys=False)
print("\\n" + open(ENT_CFG).read())
''')

md("""> **Read the YAML above before training.** Confirm the checkpoint path,
> `num_classes`, the three CSV paths, and `frames_root`. This is the cell most
> likely to need a manual fix if the repo's key names differ.""")

# ---------------------------------------------------------------- step 9 train
md("""## Step 9 — Train the probing head

Class weighting matters a lot for surgical long-tail phases — SurgMotion's own
`eval.py` implements it. If one phase dominates your caption-derived labels,
enable it in the config rather than accepting a high-accuracy/low-recall model.""")

code('''import subprocess, os, sys
os.chdir(REPO)
env = dict(os.environ, PYTHONPATH=REPO, TOKENIZERS_PARALLELISM="false")
cmd = [sys.executable, "-m", "evals.main", "--fname", ENT_CFG, "--devices", "cuda:0", "cuda:1"]
print("Running:", " ".join(cmd), "\\n")
p = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                     text=True, bufsize=1)
for line in p.stdout:
    print(line, end="")
p.wait(); print("\\nExit:", p.returncode)
''')

md("""**If Step 9 errors**
- `unrecognized arguments: cuda:1` → this build takes one device; use `--devices cuda:0`.
  True 2-GPU use needs `torchrun --nproc_per_node=2` *if* `evals/main.py` wires up DDP.
- **CUDA OOM** → `batch_size` 1, `RESOLUTION` 196, or reduce `WINDOW_SIZE` (re-run Steps 7–8).
- `KeyError` on a config field → rename it in the printed YAML to match the repo.
""")

# ---------------------------------------------------------------- step 10 evaluation
md("""## Step 10 — Evaluation of the fine-tuned model

The repo's training loop prints its own metrics, but a paper needs the metrics
the surgical-workflow literature (Cholec80/AutoLaparo conventions) expects:

- **Frame-wise accuracy** (overall and per video)
- **Per-phase precision / recall / F1 / Jaccard** — macro-averaged, since surgical
  phases are long-tailed and overall accuracy hides minority-phase failure
- **Confusion matrix** — shows *which* phases the model conflates (adjacent-phase
  confusion at boundaries is expected; distant-phase confusion is a red flag)
- **Temporal smoothing ablation** — raw vs. majority-filtered predictions, since
  online phase recognition is usually deployed smoothed

This cell works from a **predictions file**: point `PRED_CSV` at wherever the
repo's eval wrote per-clip predictions (commonly a CSV/log under the experiment
folder — check Step 9's output for the path). Expected columns:
`Case_ID, Phase_GT, Phase_Pred` — adapt `load_predictions` if the format differs.
If you can't find one, the fallback below re-runs inference from the saved head.""")

code('''import os, glob, numpy as np, pandas as pd

PRED_CSV = ""   # e.g. "/kaggle/working/SurgMotion/<experiment>/test_predictions.csv"

def load_predictions(path):
    d = pd.read_csv(path)
    cols = {c.lower(): c for c in d.columns}
    need = {}
    for want, aliases in {"case": ["case_id","video","video_id"],
                          "gt":   ["phase_gt","gt","label","target"],
                          "pred": ["phase_pred","pred","prediction","output"]}.items():
        hit = next((cols[a] for a in aliases if a in cols), None)
        assert hit, f"Could not find a column for '{want}' in {list(d.columns)}"
        need[want] = hit
    return d.rename(columns={need["case"]:"Case_ID", need["gt"]:"Phase_GT",
                             need["pred"]:"Phase_Pred"})[["Case_ID","Phase_GT","Phase_Pred"]]

def smooth(seq, k=15):
    seq = list(seq); out = []
    for i in range(len(seq)):
        w = seq[max(0,i-k//2): i+k//2+1]
        out.append(max(set(w), key=w.count))
    return out

def report(d, title):
    from sklearn.metrics import (accuracy_score, precision_recall_fscore_support,
                                 jaccard_score, confusion_matrix)
    y, p = d.Phase_GT.values, d.Phase_Pred.values
    acc = accuracy_score(y, p)
    prec, rec, f1, support = precision_recall_fscore_support(
        y, p, labels=range(NUM_CLASSES), zero_division=0)
    jac = jaccard_score(y, p, labels=range(NUM_CLASSES), average=None, zero_division=0)

    print(f"===== {title} =====")
    print(f"Frame-wise accuracy: {acc:.4f}")
    print(f"Macro F1: {f1.mean():.4f} | Macro Jaccard: {jac.mean():.4f}\\n")
    print(f"{'phase':22s} {'prec':>6s} {'rec':>6s} {'f1':>6s} {'jacc':>6s} {'n':>7s}")
    for i, name in enumerate(PHASE_NAMES):
        print(f"{name:22s} {prec[i]:6.3f} {rec[i]:6.3f} {f1[i]:6.3f} {jac[i]:6.3f} {support[i]:7d}")

    print("\\nConfusion matrix (rows = GT, cols = pred):")
    cm = confusion_matrix(y, p, labels=range(NUM_CLASSES))
    hdr = " ".join(f"{n[:6]:>7s}" for n in PHASE_NAMES)
    print(f"{'':22s} {hdr}")
    for i, name in enumerate(PHASE_NAMES):
        print(f"{name:22s} " + " ".join(f"{v:7d}" for v in cm[i]))

    print("\\nPer-video accuracy:")
    for case, g in d.groupby("Case_ID"):
        print(f"  {case}: {accuracy_score(g.Phase_GT, g.Phase_Pred):.4f}  ({len(g)} clips)")
    print()
    return {"acc": acc, "macro_f1": f1.mean(), "macro_jaccard": jac.mean()}

if PRED_CSV and os.path.isfile(PRED_CSV):
    preds = load_predictions(PRED_CSV)
    raw = report(preds, "RAW predictions")
    sm = preds.copy()
    sm["Phase_Pred"] = np.concatenate(
        [smooth(g.Phase_Pred.values) for _, g in preds.groupby("Case_ID", sort=False)])
    smo = report(sm, "SMOOTHED predictions (majority filter, k=15)")
    pd.DataFrame([dict(raw, setting="raw"), dict(smo, setting="smoothed")]).to_csv(
        f"{DATA_ROOT}/final_metrics.csv", index=False)
    print("Saved", f"{DATA_ROOT}/final_metrics.csv")
else:
    print("Set PRED_CSV to the repo's test-prediction output (check Step 9 logs for")
    print("the experiment folder). If the repo only logged aggregate metrics, use the")
    print("fallback inference cell below to regenerate per-clip predictions.")
''')

md("""### Fallback — regenerate predictions from the saved head

Only needed if the repo didn't write a per-clip prediction file. Loads the frozen
backbone + trained head and runs the **test** clip list through it. The two import
lines are the part to adapt to the repo's actual wrapper/head APIs (same contract
as `evals/foundation_phase_probing`: backbone returns `[B, F·N, D]` tokens).""")

code('''RUN_FALLBACK_INFERENCE = False   # set True only if PRED_CSV could not be produced

if RUN_FALLBACK_INFERENCE:
    import torch, pandas as pd, numpy as np
    from PIL import Image
    import torchvision.transforms as T

    # --- adapt these two imports/loads to the repo version you cloned ---
    from evals.foundation_phase_probing.modelcustom.foundation_model_wrapper import build_model
    backbone = build_model(model_type="surgmotion", checkpoint=ckpt_path,
                           resolution=RESOLUTION, model_name="vitl").eval().cuda()
    HEAD_CKPT = sorted(glob.glob(f"{REPO}/**/*head*.pt", recursive=True) +
                       glob.glob(f"{REPO}/**/*probe*.pt", recursive=True))
    print("Head checkpoint candidates:", HEAD_CKPT)
    head = torch.load(HEAD_CKPT[-1], map_location="cuda")   # adapt if state_dict
    # ---------------------------------------------------------------------

    tf = T.Compose([T.Resize((RESOLUTION, RESOLUTION)), T.ToTensor()])
    test = pd.read_csv(clip_csvs["test"])
    out = []
    with torch.no_grad():
        for r in test.itertuples():
            paths = r.Clip_Frames.split(",")
            clip = torch.stack([tf(Image.open(p).convert("RGB")) for p in paths])
            clip = clip.permute(1,0,2,3).unsqueeze(0).cuda()
            pred = int(head(backbone(clip)).argmax(-1).item())
            out.append({"Case_ID": r.Case_ID, "Phase_GT": r.Phase_GT, "Phase_Pred": pred})
    PRED_CSV = f"{DATA_ROOT}/test_predictions.csv"
    pd.DataFrame(out).to_csv(PRED_CSV, index=False)
    print("Wrote", PRED_CSV, "- re-run the evaluation cell above.")
''')

# ---------------------------------------------------------------- step 11 inference
md("""## Step 11 — Run the fine-tuned model on an ENT video

Loads the frozen backbone + trained head once, then predicts a **phase timeline**
for any ENT video (a held-out case, or a brand-new recording).

**On inference cost.** Dense stride-1 prediction means one 64-frame ViT-L forward
*per second of video* — ~1,800 forwards for a 30-minute case, which is slow on a
T4. We predict every `EVAL_STRIDE` seconds and hold the prediction constant
between anchors. `EVAL_STRIDE=1` reproduces the paper-grade dense protocol; use
it for the test split, and a larger stride for quick looks.

Note the model still *sees* all 64 preceding frames for every prediction —
striding reduces how often we predict, never the temporal context.""")

code('''import os, glob, torch, numpy as np, pandas as pd
from PIL import Image
import torchvision.transforms as T

EVAL_STRIDE  = 1     # seconds between predictions. 1 = dense (paper protocol).
BATCH_WINDOWS = 4    # clips per forward; lower if OOM
SMOOTH_K     = 15    # majority-filter width (seconds); set 1 to disable

_backbone, _head = None, None

def load_model():
    """Load frozen SurgMotion backbone + the trained probing head (once)."""
    global _backbone, _head
    if _backbone is not None:
        return _backbone, _head
    from evals.foundation_phase_probing.modelcustom.foundation_model_wrapper import build_model
    _backbone = build_model(model_type="surgmotion", checkpoint=ckpt_path,
                            resolution=RESOLUTION, model_name="vitl").eval().cuda()

    cands = sorted(glob.glob(f"{REPO}/**/*head*.pt*", recursive=True) +
                   glob.glob(f"{REPO}/**/*probe*.pt*", recursive=True) +
                   glob.glob(f"{REPO}/**/*best*.pt*", recursive=True))
    assert cands, ("No head checkpoint found. Check Step 9's log for where the "
                   "experiment saved it, and set the path manually.")
    print("Head checkpoint:", cands[-1])
    obj = torch.load(cands[-1], map_location="cuda")
    if isinstance(obj, dict):                      # a state_dict, not a module
        from evals.foundation_phase_probing.models import AttentiveClassifier  # adapt if named differently
        _head = AttentiveClassifier(num_classes=NUM_CLASSES).cuda()
        _head.load_state_dict(obj.get("state_dict", obj), strict=False)
    else:
        _head = obj.cuda()
    _head.eval()
    return _backbone, _head

_tf = T.Compose([T.Resize((RESOLUTION, RESOLUTION)), T.ToTensor()])

def _window(files, end):
    """64-frame causal window ending at `end`; left-pad by repeating frame 0."""
    idx = [max(0, j) for j in range(end - (WINDOW_SIZE - 1) * STRIDE, end + 1, STRIDE)]
    return torch.stack([_tf(Image.open(files[j]).convert("RGB")) for j in idx]) \\
                .permute(1, 0, 2, 3)               # [C,F,H,W]

def smooth(seq, k=SMOOTH_K):
    if k <= 1: return list(seq)
    seq = list(seq); out = []
    for i in range(len(seq)):
        w = seq[max(0, i - k//2): i + k//2 + 1]
        out.append(max(set(w), key=w.count))
    return out

def predict_video(frames_dir, stride=EVAL_STRIDE):
    """-> DataFrame[Frame, Phase_Pred, Phase_Pred_Smooth] at 1 row per frame."""
    backbone, head = load_model()
    files = sorted(glob.glob(f"{frames_dir}/*.jpg") + glob.glob(f"{frames_dir}/*.png"))
    assert files, f"No frames in {frames_dir}"
    anchors = list(range(0, len(files), stride))

    preds = []
    with torch.no_grad():
        for b in range(0, len(anchors), BATCH_WINDOWS):
            chunk = anchors[b:b + BATCH_WINDOWS]
            batch = torch.stack([_window(files, e) for e in chunk]).cuda()  # [B,C,F,H,W]
            with torch.autocast("cuda", dtype=torch.float16):
                logits = head(backbone(batch))
            preds.extend(logits.float().argmax(-1).cpu().tolist())
            if b % (BATCH_WINDOWS * 25) == 0:
                print(f"  {b + len(chunk)}/{len(anchors)} windows", flush=True)

    # hold each anchor's prediction until the next anchor
    dense = np.empty(len(files), dtype=int)
    for k, a in enumerate(anchors):
        end = anchors[k + 1] if k + 1 < len(anchors) else len(files)
        dense[a:end] = preds[k]
    dense[:anchors[0]] = preds[0]

    return pd.DataFrame({"Frame": range(len(files)),
                         "Phase_Pred": dense,
                         "Phase_Pred_Smooth": smooth(dense)})

print("Loaded. Call: timeline = predict_video(f'{FRAMES_ROOT}/case_XX')")
''')

md("""### Predict a held-out case and print its phase timeline""")

code('''TEST_CASE = ""   # e.g. "case_07" — leave "" to auto-pick the first test-split case

import pandas as pd, os
if not TEST_CASE:
    TEST_CASE = sorted(pd.read_csv(splits["test"]).Case_ID.unique())[0]
print("Testing on:", TEST_CASE)

timeline = predict_video(f"{FRAMES_ROOT}/{TEST_CASE}")
timeline.to_csv(f"{DATA_ROOT}/{TEST_CASE}_timeline.csv", index=False)

def as_runs(seq):
    runs = []
    for i, p in enumerate(seq):
        if not runs or runs[-1][0] != p: runs.append([p, i, i])
        else: runs[-1][2] = i
    return runs

def hhmmss(s):
    return f"{s//3600:02d}:{(s%3600)//60:02d}:{s%60:02d}"

print(f"\\nPredicted phase timeline for {TEST_CASE} (smoothed):")
for p, a, b in as_runs(timeline.Phase_Pred_Smooth):
    print(f"  {hhmmss(int(a/FPS))} - {hhmmss(int(b/FPS))}  {PHASE_NAMES[p]}  ({int((b-a+1)/FPS)}s)")
''')

# ---------------------------------------------------------------- step 12 gold
md("""## Step 12 — Test against **gold** (hand-labeled) ENT labels

Steps 10–11 score predictions against **narration-derived** labels. Those labels
came from the same captions the model was trained on, so agreement partly measures
*"did the model learn the caption tagger?"* rather than *"did it learn ENT
surgery?"* No reviewer will accept that as the only evidence.

The fix is cheap: hand-label **1–2 held-out videos** at 1 fps. The cell below
writes a template CSV pre-filled with the model's own predictions — a surgeon
corrects the wrong rows instead of labeling from scratch (much faster), then you
score against it.

> Label the *held-out* videos only. Correcting predictions on a training video and
> then testing on it measures nothing.""")

code('''GOLD_CASE = TEST_CASE
GOLD_CSV  = f"{DATA_ROOT}/gold_{GOLD_CASE}.csv"

import os, pandas as pd
if not os.path.isfile(GOLD_CSV):
    tmpl = timeline[["Frame", "Phase_Pred_Smooth"]].rename(
        columns={"Phase_Pred_Smooth": "Phase_GT"})
    tmpl["Phase_Name"] = [PHASE_NAMES[p] for p in tmpl.Phase_GT]
    tmpl["Verified"] = 0        # set to 1 once a human has checked the row
    tmpl.to_csv(GOLD_CSV, index=False)
    print("Wrote annotation template:", GOLD_CSV)
    print("  -> Download it, have a surgeon correct `Phase_GT`, set Verified=1,")
    print("     re-upload, then re-run this cell to score.")
    print("\\nPhase codes:", dict(enumerate(PHASE_NAMES)))
else:
    gold = pd.read_csv(GOLD_CSV)
    n_ver = int(gold.Verified.sum()) if "Verified" in gold else 0
    print(f"Gold labels: {len(gold)} frames, {n_ver} human-verified")
    if n_ver < len(gold):
        print("WARNING: not all rows verified — unverified rows are still model")
        print("predictions, so scoring against them is circular. Results below are")
        print("only trustworthy over the verified subset.")

    m = timeline.merge(gold[["Frame", "Phase_GT"] + (["Verified"] if "Verified" in gold else [])],
                       on="Frame")
    if "Verified" in m:
        m = m[m.Verified == 1]
    d = m.rename(columns={"Phase_Pred_Smooth": "Phase_Pred"})
    d["Case_ID"] = GOLD_CASE
    print(f"\\nScoring on {len(d)} verified frames:\\n")
    report(d[["Case_ID", "Phase_GT", "Phase_Pred"]], f"GOLD test - {GOLD_CASE}")
''')

md("""### Visualize: ground truth vs. prediction over time

A phase ribbon makes boundary behavior obvious in a way the confusion matrix
cannot — you see whether errors cluster at transitions (benign, expected) or
scatter through the middle of a phase (the model is not tracking the procedure).""")

code('''import matplotlib.pyplot as plt
import numpy as np, os, pandas as pd

fig, axes = plt.subplots(3, 1, figsize=(14, 3.2), sharex=True)
cmap = plt.get_cmap("tab10")

rows = [("Predicted (raw)", timeline.Phase_Pred.values),
        ("Predicted (smoothed)", timeline.Phase_Pred_Smooth.values)]
if os.path.isfile(GOLD_CSV):
    g = pd.read_csv(GOLD_CSV)
    if "Verified" in g and g.Verified.sum() > 0:
        rows.insert(0, ("Gold (verified)", g.Phase_GT.values))

for ax, (name, seq) in zip(axes, rows):
    ax.imshow(np.array(seq)[None, :], aspect="auto", cmap=cmap,
              vmin=0, vmax=max(9, NUM_CLASSES - 1), interpolation="nearest")
    ax.set_yticks([]); ax.set_ylabel(name, rotation=0, ha="right", va="center", fontsize=9)
for ax in axes[len(rows):]:
    ax.axis("off")

axes[-1].set_xlabel(f"time (seconds, {FPS} fps)")
handles = [plt.Rectangle((0,0),1,1, color=cmap(i)) for i in range(NUM_CLASSES)]
fig.legend(handles, PHASE_NAMES, loc="upper center", ncol=NUM_CLASSES,
           bbox_to_anchor=(0.5, 1.22), frameon=False, fontsize=9)
plt.suptitle(f"Phase timeline — {TEST_CASE}", y=1.35, fontsize=11)
plt.tight_layout(); plt.savefig(f"{DATA_ROOT}/{TEST_CASE}_ribbon.png", dpi=140, bbox_inches="tight")
plt.show()
print("Saved", f"{DATA_ROOT}/{TEST_CASE}_ribbon.png")
''')

# ---------------------------------------------------------------- closing
md("""## The paper this notebook supports

**Working title:** *Narration is All You Need? Caption-Supervised Adaptation of a
Surgical Video Foundation Model to ENT Workflow Recognition*

**Core claim:** intraoperative voiceover, processed by ASR + an LLM, is a free and
sufficient supervision signal for adapting a surgical foundation model to a new
specialty (ENT) — no manual frame annotation.

**Contributions (in order of strength):**
1. First caption/narration-supervised phase-recognition pipeline on a surgical
   video foundation model; first SurgMotion adaptation to ENT (a specialty absent
   from its benchmark suite).
2. An LLM-in-the-loop weak-labeling method (clean ASR text + phase tagging in one
   structured call) with a quantified comparison against keyword matching.
3. A new narration-labeled ENT phase dataset (frames + captions + weak labels) —
   releasable if licensing permits.

**Experiments this notebook already produces:**
- **Main results table** (Step 10): accuracy, macro-F1, Jaccard, per-phase
  breakdown, confusion matrix, per-video accuracy.
- **Smoothing ablation** (Step 10): raw vs. majority-filtered predictions.
- **Inference + phase timelines** on held-out ENT cases (Step 11).
- **Gold-label evaluation** on hand-corrected held-out videos (Step 12) — this is
  the number that goes in the abstract. Report weak-label and gold-label test
  accuracy side by side; the gap between them *is* a finding.

**Experiments to add for a strong submission:**
1. **Label-source ablation** — Gemini-tagged vs. keyword-only, both scored against
   the Step 12 gold set. Quantifies what LLM tagging buys over string matching.
2. **Backbone comparison** — swap `surgmotion` for `dinov3` / `videomaev2` /
   `endofm` in the same probing harness (one YAML each). Shows the *surgical* FM
   matters, not just the pipeline. This is the cheapest strong baseline you have.
3. **Data-efficiency curve** — train on 25/50/100% of narration-labeled videos.
4. **Temporal-span ablation** — FPS x window trade-off (e.g. 1 fps x 64 vs 2 fps x 64).

**Reporting caveats to state plainly:** frozen-backbone probing (not full
fine-tuning); labels are narration-derived and noisy; test-set labels share that
noise unless drawn from the hand-labeled gold subset; case-level splits.

**Venue fit:** MICCAI / IPCAI / MedIA (clinical framing), or CVPR/WACV workshops
on surgical video understanding.
""")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
        "accelerator": "GPU",
        "kaggle": {"accelerator": "nvidiaTeslaT4", "dataSources": [],
                   "isInternetEnabled": True, "language": "python", "sourceType": "notebook"},
    },
    "nbformat": 4, "nbformat_minor": 5,
}

with open("surgmotion_ent_drive_finetune.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print("Wrote surgmotion_ent_drive_finetune.ipynb with", len(cells), "cells")
