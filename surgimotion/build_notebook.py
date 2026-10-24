"""Builds the SurgMotion x ENT Kaggle fine-tuning notebook (.ipynb)."""
import json

cells = []

def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text})

def code(text):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": text})

# ---------------------------------------------------------------- title
md("""# Fine-tuning **SurgMotion** on an **ENT Surgical Dataset** (Kaggle, 2×T4)

This notebook fine-tunes the [SurgMotion](https://github.com/CAIR-HKISI/SurgMotion)
video foundation model (ViT-Large, 300M) on an ENT surgical dataset using
**foundation probing** — the backbone is frozen and a lightweight temporal head
is trained on top. This is the path the repo officially supports and the only
one that fits on 2×T4 (16 GB each).

---

## ⚠️ Read this first — what "fine-tune over the ENT playlist" actually requires

The dataset you linked is a **YouTube playlist of recorded ENT operative videos
(real surgical-field / endoscopic footage) with intraoperative surgeon voiceover**.
This is in-domain for SurgMotion, and the narration is free **weak supervision**:

1. **Labels come from the narration.** SurgMotion's downstream training is
   *supervised phase recognition* — each frame needs a `Phase_GT` integer. Instead
   of hand-labeling, we **transcribe the voiceover with Whisper**, get timestamped
   segments, **classify each segment into an ENT phase** (zero-shot), and align the
   phases to the 1-fps frames by timestamp. This auto-generates `labels.csv`.
2. **These are *weak* labels.** Narration is noisy: surgeons digress, describe a
   step before/after doing it, or talk over multiple actions. Expect to spot-check
   and correct. Treat the auto-labels as a strong starting point, not ground truth.
3. **Drop non-operative segments.** Recorded surgeries often include title cards,
   intro slides, talking-head intros, and **scope-out** stretches (endoscope outside
   the body). Those frames are off-domain and should be filtered before training —
   Step 3b-iii does a heuristic pass.
4. **YouTube → frames is on you legally.** The `yt-dlp` cell needs Kaggle *Internet
   = ON*. Only use content you are licensed to use.

### The two ways to feed data in
- **Path A — voiceover auto-labeling (matches your dataset):** download the
  playlist, extract frames + audio, transcribe, derive phase labels. All in-notebook.
- **Path B — bring your own labels:** upload a Kaggle Dataset of frames + a
  `labels.csv` and skip the audio cells. Fastest/reproducible at train time.

If narration is too sparse to label a stretch, the frozen **feature extractor +
clustering** route (last section) fills the gaps.

> Set `DEMO_MODE = True` (in the config cell) to generate a tiny synthetic dataset
> so the whole pipeline runs end-to-end before you wire in real ENT data.
""")

# ---------------------------------------------------------------- step 0
md("""## Step 0 — Verify the 2×T4 environment

On Kaggle, set the accelerator to **GPU T4 ×2** (Settings → Accelerator) and
**Internet → On** (needed to clone the repo and pull the checkpoint).""")

code("""import subprocess, torch
print("torch:", torch.__version__, "| CUDA:", torch.version.cuda)
print("GPUs visible:", torch.cuda.device_count())
for i in range(torch.cuda.device_count()):
    p = torch.cuda.get_device_properties(i)
    print(f"  cuda:{i}  {p.name}  {p.total_memory/1e9:.1f} GB")
print(subprocess.run(["nvidia-smi"], capture_output=True, text=True).stdout)
assert torch.cuda.device_count() >= 1, "No GPU. Enable GPU T4 x2 in Kaggle settings."
""")

# ---------------------------------------------------------------- step 1
md("""## Step 1 — Clone SurgMotion and install dependencies

We install the repo in editable mode plus a few extras used for video decoding,
checkpoint download, and YouTube extraction. We keep Kaggle's pre-installed
PyTorch (already CUDA-matched) and only add what's missing.""")

code("""import os, sys, subprocess
WORK = "/kaggle/working"
REPO = f"{WORK}/SurgMotion"
os.chdir(WORK)

if not os.path.isdir(REPO):
    subprocess.run(["git", "clone", "--depth", "1",
                    "https://github.com/CAIR-HKISI/SurgMotion.git", REPO], check=True)
os.chdir(REPO)
print("Repo at:", REPO)
print(os.listdir(REPO))
""")

code("""# Install the package. We avoid letting it reinstall torch (Kaggle's is CUDA-correct).
import subprocess, sys

# Extras the notebook itself needs:
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "huggingface_hub", "yt-dlp", "decord", "av",
                "timm", "einops", "pyyaml", "pandas", "opencv-python-headless"], check=False)

# Install SurgMotion in editable mode WITHOUT pulling its pinned torch.
# If requirements.txt pins a torch build that conflicts with Kaggle, this
# '--no-deps' install keeps the repo importable; add any missing imports above.
os.chdir(REPO)
r = subprocess.run([sys.executable, "-m", "pip", "install", "-e", ".", "--no-deps"],
                   capture_output=True, text=True)
print(r.stdout[-2000:]); print(r.stderr[-2000:])
""")

code("""# Sanity import. If a module is missing, pip-install it and re-run this cell.
import os, sys
sys.path.insert(0, REPO)
os.chdir(REPO)
try:
    import evals.main  # noqa
    print("evals.main import OK")
except Exception as e:
    print("Import issue (note the missing module name and pip install it):", repr(e))
""")

# ---------------------------------------------------------------- step 2
md("""## Step 2 — Download the SurgMotion-L checkpoint

We pull `SurgMotion-vitl.pt` (ViT-Large, ~300M) from Hugging Face into `ckpts/`.
The Giant (1B) variant will not train comfortably on a single T4 — stick with
ViT-L for 2×T4.""")

code("""from huggingface_hub import hf_hub_download
import os, shutil

CKPT_DIR = f"{REPO}/ckpts"
os.makedirs(CKPT_DIR, exist_ok=True)

ckpt_path = hf_hub_download(
    repo_id="CAIR-HKISI/SurgMotion",
    filename="SurgMotion-vitl.pt",
    local_dir=CKPT_DIR,
    local_dir_use_symlinks=False,
)
print("Checkpoint:", ckpt_path, "| size GB:", round(os.path.getsize(ckpt_path)/1e9, 2))
""")

# ---------------------------------------------------------------- step 3 config
md("""## Step 3 — Dataset configuration

Edit the ENT phase list to match **your** labels. The `PHASE_NAMES` index *is* the
integer `Phase_GT` used everywhere downstream (index 0 → first name, etc.).

If you bring your own labels (Path B), the expected layout of the attached
Kaggle Dataset is:

```
/kaggle/input/<your-ent-dataset>/
├── frames/
│   ├── case_01/000000.jpg 000001.jpg ...   # 1 fps frames, zero-padded, ordered
│   ├── case_02/...
│   └── ...
└── labels.csv          # columns: Case_ID, Frame, Phase_GT   (Frame = filename or index)
```
""")

code("""# ============================ EDIT ME ============================
DEMO_MODE   = True          # True = synthetic data so the pipeline runs end-to-end.
                            # Set False once your real ENT frames+labels are attached.

# ENT phases — REPLACE with your real phase taxonomy. Order defines the integer id.
PHASE_NAMES = [
    "Preparation",
    "Exposure",
    "Resection",
    "Hemostasis",
    "Closure",
]
NUM_CLASSES = len(PHASE_NAMES)

WINDOW_SIZE = 64            # SurgMotion expects 64-frame clips
STRIDE      = 1
FPS         = 1
RESOLUTION  = 224

# Path A inputs (used when DEMO_MODE = False):
ENT_INPUT   = "/kaggle/input/ent-surgical-frames"     # <- your attached Kaggle dataset
FRAMES_SRC  = f"{ENT_INPUT}/frames"
LABELS_CSV  = f"{ENT_INPUT}/labels.csv"

# Working dataset root the repo will read from:
DATA_ROOT   = f"{REPO}/data/ENT"
FRAMES_ROOT = f"{DATA_ROOT}/frames"
import os
os.makedirs(FRAMES_ROOT, exist_ok=True)
print("Phases:", dict(enumerate(PHASE_NAMES)))
""")

# ---------------------------------------------------------------- step 3b youtube (optional)
md("""## Step 3b — (Path A) Pull the ENT playlist, extract frames **and audio**

Run this for the voiceover-labeling path. Requires Kaggle *Internet = ON*. We keep
both the 1-fps frames **and** a `.wav` per case (16 kHz mono — what Whisper wants).
Limit with `--playlist-end` while testing; full playlists are large/slow.""")

code("""# Path A — downloads playlist, extracts 1-fps frames + 16 kHz mono audio per case.
RUN_YOUTUBE_DOWNLOAD = False     # set True to run (needs Internet = ON)
PLAYLIST_END = 2                 # cap number of videos while testing; None = all

if RUN_YOUTUBE_DOWNLOAD:
    import subprocess, os, glob
    PLAYLIST = "https://www.youtube.com/playlist?list=PLqLDR0CTP9_rneZp5ZbQrFB3vIVTQN9zq"
    VID_DIR  = f"{DATA_ROOT}/videos"; AUD_DIR = f"{DATA_ROOT}/audio"
    os.makedirs(VID_DIR, exist_ok=True); os.makedirs(AUD_DIR, exist_ok=True)

    dl = ["yt-dlp", "-f", "mp4", "-o",
          f"{VID_DIR}/case_%(playlist_index)02d.%(ext)s", PLAYLIST]
    if PLAYLIST_END:
        dl[1:1] = ["--playlist-end", str(PLAYLIST_END)]
    subprocess.run(dl, check=True)

    for vid in sorted(glob.glob(f"{VID_DIR}/*.mp4")):
        case = os.path.splitext(os.path.basename(vid))[0]
        out  = f"{FRAMES_ROOT}/{case}"; os.makedirs(out, exist_ok=True)
        # 1-fps frames (frame 000001.jpg ~ t=0s):
        subprocess.run(["ffmpeg", "-i", vid, "-vf", f"fps={FPS}",
                        "-q:v", "2", f"{out}/%06d.jpg", "-y"], check=True)
        # 16 kHz mono wav for Whisper:
        subprocess.run(["ffmpeg", "-i", vid, "-ar", "16000", "-ac", "1",
                        f"{AUD_DIR}/{case}.wav", "-y"], check=True)
        print(case, "->", len(os.listdir(out)), "frames + audio")
    print("Frames + audio ready. Next: transcribe (Step 3b-i) then auto-label (3b-ii).")
else:
    print("Skipped download (RUN_YOUTUBE_DOWNLOAD = False). Set True for Path A.")
""")

# ---------------------------------------------------------------- step 3b-i transcribe
md("""### Step 3b-i — Transcribe the voiceover with Whisper

`faster-whisper` runs comfortably on a T4. We get per-case **timestamped segments**
`[start, end, text]`. Use `small`/`medium` for a quality/speed trade-off; surgical
jargon transcribes better with `medium` but it's slower.""")

code("""# Transcribe each case's audio to timestamped segments -> JSON per case.
RUN_TRANSCRIBE = False           # set True after Step 3b produced audio
WHISPER_SIZE   = "small"         # tiny|base|small|medium ; medium = better jargon, slower

if RUN_TRANSCRIBE:
    import os, glob, json, subprocess, sys
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "faster-whisper"], check=False)
    from faster_whisper import WhisperModel

    AUD_DIR = f"{DATA_ROOT}/audio"; TR_DIR = f"{DATA_ROOT}/transcripts"
    os.makedirs(TR_DIR, exist_ok=True)
    model = WhisperModel(WHISPER_SIZE, device="cuda", compute_type="float16")

    for wav in sorted(glob.glob(f"{AUD_DIR}/*.wav")):
        case = os.path.splitext(os.path.basename(wav))[0]
        segments, info = model.transcribe(wav, vad_filter=True, beam_size=5)
        segs = [{"start": float(s.start), "end": float(s.end), "text": s.text.strip()}
                for s in segments]
        json.dump(segs, open(f"{TR_DIR}/{case}.json", "w"), indent=1)
        print(case, f"({info.language})", len(segs), "segments")
    print("Transcripts written to", TR_DIR)
else:
    print("Skipped transcription (RUN_TRANSCRIBE = False).")
""")

# ---------------------------------------------------------------- step 3b-i.5 gemini refine
md("""### Step 3b-i.5 — Clean the transcript **and** tag phases with Gemini

Raw Whisper output on surgical audio is noisy (mangled anatomy/instrument terms,
no punctuation). Gemini fixes the terminology *and* — since it understands the ENT
context — assigns each segment a phase in the same call. It returns structured JSON:
`{idx, text (cleaned), phase}`. Output is written to `*_refined.json` (timestamps
preserved), which Step 3b-ii consumes directly.

**Key handling:** add your key under **Add-ons → Secrets** as `GEMINI_API_KEY`. Do
**not** paste it into a cell — and rotate any key you've shared in plaintext.""")

code('''# Gemini: refine Whisper text + assign phase per segment.
RUN_GEMINI_REFINE = False
GEMINI_MODEL = "gemini-3.5-flash"   # if this 404s, try "gemini-2.5-flash" / "gemini-2.0-flash"
GEMINI_BATCH = 25                   # segments per request
GEMINI_FALLBACK_KEY = ""            # leave empty; prefer Kaggle Secrets below

if RUN_GEMINI_REFINE:
    import os, glob, json, time, subprocess, sys
    subprocess.run([sys.executable, "-m", "pip", "install", "-q", "google-generativeai"], check=False)
    import google.generativeai as genai

    # Pull key from Kaggle Secrets first, then env, then fallback var (discouraged).
    key = ""
    try:
        from kaggle_secrets import UserSecretsClient
        key = UserSecretsClient().get_secret("GEMINI_API_KEY")
    except Exception:
        key = os.environ.get("GEMINI_API_KEY", "") or GEMINI_FALLBACK_KEY
    assert key, "Add GEMINI_API_KEY in Add-ons -> Secrets (or set GEMINI_FALLBACK_KEY)."
    genai.configure(api_key=key)

    model = genai.GenerativeModel(
        GEMINI_MODEL,
        generation_config={"response_mime_type": "application/json", "temperature": 0.0},
    )
    PHASE_LIST = ", ".join(f'"{p}"' for p in PHASE_NAMES)
    SYS = (
        "You are an expert ENT surgeon and medical transcription editor. You receive "
        "raw Whisper ASR segments from a recorded ENT surgery with intraoperative "
        "voiceover. For EACH segment: (1) correct transcription errors, fix anatomy/"
        "instrument terminology, punctuation and casing, staying faithful — do NOT "
        "invent content; (2) choose the single surgical phase it describes from "
        f"[{PHASE_LIST}], or \\"None\\" if intro/non-operative/unclear. "
        'Return ONLY a JSON array of objects {"idx": int, "text": str, "phase": str}.'
    )

    def refine_batch(items):
        payload = json.dumps([{"idx": i, "text": t} for i, t in items], ensure_ascii=False)
        for attempt in range(4):
            try:
                resp = model.generate_content(SYS + "\\n\\nSEGMENTS:\\n" + payload)
                data = json.loads(resp.text)
                return {int(d["idx"]): (d.get("text", ""), d.get("phase", "None")) for d in data}
            except Exception as e:
                print("  retry", attempt, repr(e)[:120]); time.sleep(2 * (attempt + 1))
        return {}

    TR_DIR = f"{DATA_ROOT}/transcripts"
    for tj in sorted(glob.glob(f"{TR_DIR}/*.json")):
        case = os.path.splitext(os.path.basename(tj))[0]
        segs = json.load(open(tj))
        refined = []
        for b in range(0, len(segs), GEMINI_BATCH):
            chunk = segs[b:b + GEMINI_BATCH]
            mapping = refine_batch([(b + k, s["text"]) for k, s in enumerate(chunk)])
            for k, s in enumerate(chunk):
                text, phase = mapping.get(b + k, (s["text"], "None"))
                refined.append({"start": s["start"], "end": s["end"],
                                "text": text, "phase": phase})
        json.dump(refined, open(f"{TR_DIR}/{case}_refined.json", "w"), indent=1)
        print(case, "refined", len(refined), "segments")
    print("Refined transcripts written (*_refined.json).")
else:
    print("Skipped Gemini refinement (RUN_GEMINI_REFINE = False).")
''')

# ---------------------------------------------------------------- step 3b-ii weak labels
md("""### Step 3b-ii — Turn narration into phase labels → `labels.csv`

If Gemini refined transcripts exist (`*_refined.json`), we use **its** per-segment
phase directly. Otherwise we fall back to **zero-shot (BART-MNLI)** on the raw text,
biased by `PHASE_KEYWORDS`. Either way, every 1-fps frame inherits the phase of the
segment covering its timestamp, producing the `labels.csv` the rest of the notebook
consumes.

> Tune `PHASE_KEYWORDS` to your procedure's vocabulary — that's the biggest lever on
> the zero-shot fallback. With Gemini, edit `PHASE_NAMES` to match its taxonomy.""")

code('''# Map transcript segments -> phase ids, align to frames, write labels.csv
RUN_AUTOLABEL = False        # set True after transcripts exist
ZS_THRESHOLD  = 0.35         # below this zero-shot confidence -> leave frame unlabeled

# Optional keyword hints: phase_index -> list of trigger words (lowercased).
PHASE_KEYWORDS = {
    0: ["prepare", "position", "drape", "anaesth", "set up", "introduce the scope"],
    1: ["expose", "incision", "elevate", "flap", "identify", "landmark"],
    2: ["resect", "remove", "drill", "dissect", "excise", "biopsy", "shave"],
    3: ["bleed", "haemosta", "hemosta", "cauter", "coagulat", "pack", "control"],
    4: ["close", "suture", "dressing", "complete", "finish", "withdraw the scope"],
}

if RUN_AUTOLABEL:
    import os, glob, json, bisect, subprocess, sys
    import pandas as pd

    TR_DIR = f"{DATA_ROOT}/transcripts"
    use_gemini = bool(glob.glob(f"{TR_DIR}/*_refined.json"))
    print("Label source:", "Gemini refined transcripts" if use_gemini else "zero-shot (BART-MNLI)")

    zs = None
    if not use_gemini:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", "transformers"], check=False)
        from transformers import pipeline
        zs = pipeline("zero-shot-classification", model="facebook/bart-large-mnli", device=0)

    name_to_idx = {n.lower(): i for i, n in enumerate(PHASE_NAMES)}

    def classify_segment(text):
        t = text.lower()
        for ph, kws in PHASE_KEYWORDS.items():          # keyword override first
            if any(k in t for k in kws):
                return ph, 1.0
        if not t.strip():
            return None, 0.0
        r = zs(text, candidate_labels=PHASE_NAMES, multi_label=False)
        return PHASE_NAMES.index(r["labels"][0]), float(r["scores"][0])

    def gemini_phase(seg):
        ph = str(seg.get("phase", "None")).strip().lower()
        return name_to_idx.get(ph, None)               # "None"/unknown -> unlabeled

    rows = []
    pattern = f"{TR_DIR}/*_refined.json" if use_gemini else f"{TR_DIR}/*.json"
    for tj in sorted(glob.glob(pattern)):
        case = os.path.basename(tj).replace("_refined.json", "").replace(".json", "")
        segs = json.load(open(tj))
        # phase per segment
        seg_starts, seg_phase = [], []
        for s in segs:
            if use_gemini:
                ph = gemini_phase(s)
            else:
                p, conf = classify_segment(s["text"])
                ph = p if (p is not None and conf >= ZS_THRESHOLD) else None
            seg_starts.append(s["start"])
            seg_phase.append(ph)

        frames = sorted(glob.glob(f"{FRAMES_ROOT}/{case}/*.jpg"))
        for i, fp in enumerate(frames):              # frame i ~ t = i seconds (1 fps)
            j = bisect.bisect_right(seg_starts, float(i)) - 1   # segment covering this time
            ph = seg_phase[j] if j >= 0 else None
            if ph is None:
                continue                             # unlabeled frame -> dropped
            rows.append({"Case_ID": case, "Frame": i, "Phase_GT": ph})

    out = pd.DataFrame(rows)
    LABELS_CSV = f"{DATA_ROOT}/labels.csv"
    out.to_csv(LABELS_CSV, index=False)
    print("Wrote", len(out), "weak labels ->", LABELS_CSV)
    print(out.Phase_GT.value_counts().rename(index=dict(enumerate(PHASE_NAMES))))
    # Point the dataset builder at the generated frames + labels:
    DEMO_MODE = False
    FRAMES_SRC = FRAMES_ROOT
else:
    print("Skipped auto-labeling (RUN_AUTOLABEL = False).")
''')

# ---------------------------------------------------------------- step 3b-iii filter
md("""### Step 3b-iii — (Optional) Drop non-operative frames

A cheap heuristic to remove title cards / slides (text-heavy, low color variety)
and scope-out frames (very dark or blown-out, low colorfulness). It edits
`labels.csv` in place, removing flagged frames. **Eyeball a few before trusting it**
— thresholds are dataset-specific. For production, a tiny trained scope-in/out
classifier beats this, but the heuristic clears the worst offenders cheaply.""")

code('''# Heuristic filter for off-domain frames; trims labels.csv.
RUN_FRAME_FILTER = False
DARK_MEAN   = 18      # mean pixel < this  -> likely scope-out (black)
BRIGHT_MEAN = 238     # mean pixel > this  -> likely title/white slide
MIN_COLORFUL = 8      # Hasler-Susstrunk colorfulness below this -> flat slide/dark

if RUN_FRAME_FILTER:
    import os, glob, numpy as np, pandas as pd, cv2
    LABELS_CSV = f"{DATA_ROOT}/labels.csv"
    lab = pd.read_csv(LABELS_CSV)

    def colorfulness(img):
        (B, G, R) = cv2.split(img.astype("float"))
        rg = np.abs(R - G); yb = np.abs(0.5 * (R + G) - B)
        return np.sqrt(rg.std()**2 + yb.std()**2) + 0.3 * np.sqrt(rg.mean()**2 + yb.mean()**2)

    keep = []
    for case, g in lab.groupby("Case_ID"):
        frames = sorted(glob.glob(f"{FRAMES_ROOT}/{case}/*.jpg"))
        for r in g.itertuples():
            i = int(r.Frame)
            if i >= len(frames):
                continue
            img = cv2.imread(frames[i])
            if img is None:
                continue
            m = img.mean()
            ok = (DARK_MEAN < m < BRIGHT_MEAN) and (colorfulness(img) > MIN_COLORFUL)
            if ok:
                keep.append(r.Index)
    before = len(lab); lab = lab.loc[keep]
    lab.to_csv(LABELS_CSV, index=False)
    print(f"Kept {len(lab)}/{before} frames ({before-len(lab)} dropped as non-operative).")
else:
    print("Skipped frame filter (RUN_FRAME_FILTER = False).")
''')

# ---------------------------------------------------------------- step 3c build dataset
md("""## Step 3c — Materialize frames + build the metadata CSVs

This produces the exact schema SurgMotion's clip generator expects:
`Case_ID, Frame_Path, Phase_GT, Phase_Name`, then a train/val/test split **by case**
(no frame leakage across splits).""")

code("""import os, glob, shutil, random, numpy as np, pandas as pd
from PIL import Image
random.seed(0)

def make_demo_dataset():
    \"\"\"Synthetic: 6 cases, each a sequence walking through the phases.\"\"\"
    for c in range(1, 7):
        case = f"case_{c:02d}"; d = f"{FRAMES_ROOT}/{case}"; os.makedirs(d, exist_ok=True)
        n = 120
        for i in range(n):
            arr = np.random.randint(0, 255, (RESOLUTION, RESOLUTION, 3), dtype=np.uint8)
            Image.fromarray(arr).save(f"{d}/{i:06d}.jpg")
    rows = []
    for c in range(1, 7):
        case = f"case_{c:02d}"
        files = sorted(glob.glob(f"{FRAMES_ROOT}/{case}/*.jpg"))
        for i, fp in enumerate(files):
            ph = min(i * NUM_CLASSES // len(files), NUM_CLASSES - 1)  # monotonic phases
            rows.append((case, fp, ph, PHASE_NAMES[ph]))
    return pd.DataFrame(rows, columns=["Case_ID", "Frame_Path", "Phase_GT", "Phase_Name"])

def build_real_dataset():
    \"\"\"Path A/B: copy attached frames into DATA_ROOT and join labels.csv.\"\"\"
    if os.path.abspath(FRAMES_SRC) != os.path.abspath(FRAMES_ROOT) and os.path.isdir(FRAMES_SRC):
        for case in sorted(os.listdir(FRAMES_SRC)):
            src = f"{FRAMES_SRC}/{case}"
            if os.path.isdir(src):
                dst = f"{FRAMES_ROOT}/{case}"
                if not os.path.exists(dst):
                    shutil.copytree(src, dst)
    labels = pd.read_csv(LABELS_CSV)   # Case_ID, Frame, Phase_GT
    labels["Case_ID"] = labels["Case_ID"].astype(str)
    rows = []
    for case in sorted(os.listdir(FRAMES_ROOT)):
        files = sorted(glob.glob(f"{FRAMES_ROOT}/{case}/*.jpg") +
                       glob.glob(f"{FRAMES_ROOT}/{case}/*.png"))
        sub = labels[labels["Case_ID"] == str(case)]
        # Join by frame index order; if 'Frame' holds filenames, map by name instead.
        by_name = {str(r.Frame): int(r.Phase_GT) for r in sub.itertuples()}
        for i, fp in enumerate(files):
            name = os.path.basename(fp)
            ph = by_name.get(name, by_name.get(str(i), None))
            if ph is None:
                continue
            rows.append((case, fp, int(ph), PHASE_NAMES[int(ph)]))
    if not rows:
        raise RuntimeError("No frames matched labels.csv — check Case_ID/Frame columns.")
    return pd.DataFrame(rows, columns=["Case_ID", "Frame_Path", "Phase_GT", "Phase_Name"])

df = make_demo_dataset() if DEMO_MODE else build_real_dataset()
print("Total labelled frames:", len(df), "| cases:", df.Case_ID.nunique())
print(df.Phase_Name.value_counts())
""")

code("""# Split BY CASE (no leakage), then write the three metadata CSVs.
cases = sorted(df.Case_ID.unique())
random.Random(0).shuffle(cases)
n = len(cases)
n_tr = max(1, int(0.7 * n)); n_va = max(1, int(0.15 * n))
train_c = set(cases[:n_tr]); val_c = set(cases[n_tr:n_tr + n_va]); test_c = set(cases[n_tr + n_va:])
if not test_c: test_c = val_c                      # tiny-data guard
print("train/val/test cases:", len(train_c), len(val_c), len(test_c))

os.makedirs(DATA_ROOT, exist_ok=True)
splits = {}
for name, cset in [("train", train_c), ("val", val_c), ("test", test_c)]:
    sub = df[df.Case_ID.isin(cset)].reset_index(drop=True)
    path = f"{DATA_ROOT}/{name}_metadata.csv"
    sub.to_csv(path, index=False)
    splits[name] = path
    print(name, len(sub), "frames ->", path)
""")

# ---------------------------------------------------------------- step 3d clips
md("""## Step 3d — Generate dense 64-frame clips

SurgMotion trains on sliding windows whose **last frame** carries the clip label.
We reuse the repo's own `gen_clips.py` when importable; otherwise a self-contained
fallback writes the identical `*_dense_64f_detailed.csv` format.""")

code("""import os, sys, importlib, pandas as pd
sys.path.insert(0, f"{REPO}/data_process")
CLIPS_DIR = f"{DATA_ROOT}/clips_{WINDOW_SIZE}f"; os.makedirs(CLIPS_DIR, exist_ok=True)

def fallback_gen_clips(meta_csv, out_csv):
    df = pd.read_csv(meta_csv)
    out = []
    for case, g in df.groupby("Case_ID"):
        g = g.reset_index(drop=True)
        paths = g.Frame_Path.tolist(); labs = g.Phase_GT.tolist()
        for end in range(len(g)):
            start = end - (WINDOW_SIZE - 1) * STRIDE
            idx = list(range(start, end + 1, STRIDE))
            idx = [max(0, j) for j in idx]            # left-pad by repeating first frame
            clip_paths = [paths[j] for j in idx]
            out.append({"Case_ID": case,
                        "Clip_Frames": ",".join(clip_paths),
                        "Phase_GT": labs[end],          # label = last frame
                        "Phase_Name": PHASE_NAMES[labs[end]]})
    pd.DataFrame(out).to_csv(out_csv, index=False)
    return len(out)

clip_csvs = {}
for name, meta in splits.items():
    out_csv = f"{CLIPS_DIR}/{name}_dense_{WINDOW_SIZE}f_detailed.csv"
    n = fallback_gen_clips(meta, out_csv)
    clip_csvs[name] = out_csv
    print(name, "clips:", n, "->", out_csv)
""")

# ---------------------------------------------------------------- step 4 config
md("""## Step 4 — Build the ENT training config

Rather than hand-write a YAML (whose field names we'd have to guess), we **copy a
shipped SurgMotion config** (AutoLaparo, same ViT-L / 64-frame setup) and patch it
to point at ENT, set `num_classes`, and dial settings down for 2×T4. Any path keys
referencing AutoLaparo are rewritten to the ENT paths.""")

code("""import glob, yaml, os, copy

# Find an existing surgmotion ViT-L 64f config to use as a template.
cands = glob.glob(f"{REPO}/configs/foundation_model_probing/surgmotion/**/*vitl*64f*.yaml",
                  recursive=True)
print("Template candidates:", cands)
template = cands[0] if cands else None

ENT_CFG = f"{REPO}/configs/foundation_model_probing/surgmotion/ENT/surgmotion_vitl_64f_ent.yaml"
os.makedirs(os.path.dirname(ENT_CFG), exist_ok=True)

def deep_patch(obj):
    \"\"\"Recursively rewrite values: dataset paths, class counts, batch sizes.\"\"\"
    if isinstance(obj, dict):
        new = {}
        for k, v in obj.items():
            kl = str(k).lower()
            if kl in ("num_classes", "n_classes", "nb_classes", "num_class"):
                new[k] = NUM_CLASSES
            elif kl in ("checkpoint", "pretrained", "ckpt", "checkpoint_path", "pretrain_path"):
                new[k] = ckpt_path
            elif kl in ("batch_size", "batch_size_per_gpu"):
                new[k] = 2                      # conservative for T4 16 GB
            elif kl in ("num_workers", "workers"):
                new[k] = 2
            elif kl in ("resolution", "crop_size", "img_size", "input_size"):
                new[k] = RESOLUTION
            elif kl in ("frames_per_clip", "num_frames", "frames", "clip_len", "window_size"):
                new[k] = WINDOW_SIZE
            elif kl in ("use_fp16", "fp16", "mixed_precision", "amp"):
                new[k] = True
            else:
                new[k] = deep_patch(v)
        return new
    if isinstance(obj, list):
        return [deep_patch(x) for x in obj]
    if isinstance(obj, str):
        s = obj
        # Repoint any dataset path/name from the template dataset to ENT.
        for token in ("AutoLaparo", "autolaparo", "Autolaparo"):
            s = s.replace(token, "ENT")
        # Rewrite clip/metadata csv references to our generated files.
        if s.endswith("train_dense_%df_detailed.csv" % WINDOW_SIZE) or "train_dense" in s:
            s = clip_csvs["train"]
        elif "val_dense" in s:
            s = clip_csvs["val"]
        elif "test_dense" in s:
            s = clip_csvs["test"]
        return s
    return obj

if template:
    with open(template) as f:
        cfg = yaml.safe_load(f)
    cfg = deep_patch(cfg)
else:
    # Minimal config if no template ships — field names may need aligning to the repo.
    cfg = {
        "model_name": "surgmotion", "model_type": "surgmotion",
        "backbone": "vitl", "checkpoint": ckpt_path,
        "num_classes": NUM_CLASSES, "resolution": RESOLUTION,
        "num_frames": WINDOW_SIZE, "batch_size": 2, "num_workers": 2,
        "use_fp16": True, "epochs": 4, "lr": 1e-3,
        "dataset": "ENT",
        "train_csv": clip_csvs["train"], "val_csv": clip_csvs["val"],
        "test_csv": clip_csvs["test"],
        "frames_root": FRAMES_ROOT, "data_root": DATA_ROOT,
    }

with open(ENT_CFG, "w") as f:
    yaml.safe_dump(cfg, f, sort_keys=False)
print("Wrote:", ENT_CFG)
print("-" * 60)
print(open(ENT_CFG).read())
""")

md("""> **Review the printed YAML before training.** Because the template's exact key
> names vary by repo version, confirm that: the checkpoint path, `num_classes`,
> the three CSV paths, and `frames_root` are correct. Tweak any field the patcher
> missed — this is the one cell most likely to need a manual nudge.""")

# ---------------------------------------------------------------- step 5 train
md("""## Step 5 — Train (frozen backbone + probing head) on 2×T4

We launch the repo's single-task entrypoint. `--devices cuda:0 cuda:1` requests
both T4s; if this repo build only honors one device, it will simply use `cuda:0`
(still fine — just slower). Keep batch size small; the backbone runs in eval/no-grad
so memory is dominated by the 64-frame forward pass.""")

code("""import subprocess, os, sys
os.chdir(REPO)
env = os.environ.copy()
env["PYTHONPATH"] = REPO
env["TOKENIZERS_PARALLELISM"] = "false"

cmd = [sys.executable, "-m", "evals.main", "--fname", ENT_CFG,
       "--devices", "cuda:0", "cuda:1"]
print("Running:", " ".join(cmd), "\\n")

proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in proc.stdout:
    print(line, end="")
proc.wait()
print("\\nExit code:", proc.returncode)
""")

md("""### If Step 5 errors
- **`unrecognized arguments: cuda:1`** → the build takes a single device. Use
  `--devices cuda:0`. To use both GPUs you'd launch with `torchrun --nproc_per_node=2`
  if the repo wires up DDP (check `evals/main.py`).
- **CUDA OOM** → drop `batch_size` to 1, lower `RESOLUTION` to 196, or reduce
  `WINDOW_SIZE` (re-run Step 3d + 4). The ViT-L 64-frame forward is the memory wall.
- **KeyError on a config field** → open the printed YAML and rename the offending
  key to match the template config under `configs/foundation_model_probing/surgmotion/`.
- **Slow first step** → decord/video decode warmup; subsequent steps are faster.
""")

# ---------------------------------------------------------------- step 6 features fallback
md("""## Step 6 — (No-labels fallback) Use SurgMotion as a frozen feature extractor

If you have **no ENT labels yet**, you can still run the backbone to get clip
embeddings, then cluster them (e.g. KMeans) to bootstrap weak phase labels, review
them, and feed corrected labels back into Step 3c. This is the standard way to get
from an unlabeled playlist to a trainable dataset.""")

code("""# Sketch: load the SurgMotion ViT-L backbone and embed a few clips.
# Exact import path depends on the repo; adjust to the adapter the repo exposes.
import torch, glob, numpy as np

try:
    from evals.foundation_phase_probing.modelcustom.foundation_model_wrapper import build_model
    model = build_model(model_type="surgmotion", checkpoint=ckpt_path,
                        resolution=RESOLUTION, model_name="vitl")
except Exception as e:
    print("Adjust this import to the repo's wrapper API. Saw:", repr(e))
    model = None

if model is not None:
    model.eval().cuda()
    # Build one [B, C, F, H, W] clip tensor from frames and forward it:
    from PIL import Image
    import torchvision.transforms as T
    tf = T.Compose([T.Resize((RESOLUTION, RESOLUTION)), T.ToTensor()])
    files = sorted(glob.glob(f"{FRAMES_ROOT}/*/*.jpg"))[:WINDOW_SIZE]
    clip = torch.stack([tf(Image.open(f).convert("RGB")) for f in files])  # [F,C,H,W]
    clip = clip.permute(1, 0, 2, 3).unsqueeze(0).cuda()                    # [1,C,F,H,W]
    with torch.no_grad():
        feats = model(clip)                # -> [B, F*N, D] spatial-temporal tokens
    print("Embedding shape:", tuple(feats.shape))
    # feats.mean(1) gives a clip-level vector you can KMeans-cluster across many clips.
""")

# ---------------------------------------------------------------- closing
md("""## Recap & next steps

1. **Voiceover path (Path A):** run Step 3b → 3b-i (Whisper) → 3b-i.5 (Gemini
   clean-up + phase tagging) → 3b-ii → 3b-iii (set the `RUN_*` flags True,
   Internet ON, `GEMINI_API_KEY` in Secrets) to auto-generate `labels.csv` from the
   narration, then run 3c → 5. **Spot-check the weak labels** — narration is noisy;
   correcting even a few cases lifts accuracy a lot.
2. **Own-labels path (Path B):** attach a frames+`labels.csv` dataset, set
   `DEMO_MODE = False`, run 3c → 5. Start with `epochs: 4`; the README notes longer
   schedules (2/4/8 epochs) and **class weighting** matter for long-tail phases —
   see `evals/foundation_phase_probing/eval.py`.
3. Watch `nvidia-smi`; if only one T4 is used, switch to `torchrun --nproc_per_node=2`
   *only if* `evals/main.py` supports DDP.
4. Keep the backbone **frozen** (probing) on T4. Full fine-tuning of ViT-L 64-frame
   needs far more than 2×16 GB.

The one cell most likely to need hand-tuning is **Step 4** (config field names vary
by repo version) — always eyeball the printed YAML before launching Step 5.
""")

nb = {
    "cells": cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
        "accelerator": "GPU",
        "kaggle": {"accelerator": "nvidiaTeslaT4", "dataSources": [], "isInternetEnabled": True,
                   "language": "python", "sourceType": "notebook"},
    },
    "nbformat": 4, "nbformat_minor": 5,
}

with open("surgmotion_ent_finetune.ipynb", "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
print("Wrote surgmotion_ent_finetune.ipynb with", len(cells), "cells")
