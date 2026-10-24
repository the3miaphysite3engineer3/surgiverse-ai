"""Builds the ENT corpus + retrieval kernel.

Pipeline: YouTube ENT playlist (+ Drive file, best-effort) -> 1-fps frames +
16kHz audio -> Whisper transcription -> 64s clips with transcript captions ->
REAL SurgMotion embeddings -> S1 (MiniLM query vs clip transcript) vs S2
(InfoNCE, ENT train split) -> ent_results.csv/png.

Embeddings + metadata (video, window, caption, queries) are stored in
**Firebase Firestore** (collection `embeddings`, project surgivideorag) via
the `firebase_store` module; the npz remains as a local cache/fallback.
Requires the Kaggle secret FIREBASE_SERVICE_ACCOUNT.

Ckpt: assumes /kaggle/working/SurgMotion/ckpts/SurgMotion-vitl.pt, else HF secret.
Run: Copy & Edit into a session with ckpt; attach nothing (data downloads at
runtime). Push (code reference): kaggle kernels push -p kaggle_push/ent_kernel
"""
import base64
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
KDIR = os.path.join(HERE, "ent_kernel")

# firebase_store.py is shipped inside the notebook (base64) and staged to
# /kaggle/working at runtime.
with open(os.path.join(HERE, "firebase_store.py"), encoding="utf-8") as _fs:
    FIREBASE_STORE_B64 = base64.b64encode(_fs.read().encode("utf-8")).decode("ascii")

cells = []

def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text})

def code(text):
    cells.append({"cell_type": "code", "metadata": {},
                  "execution_count": None, "outputs": [], "source": text})

md("""# ENT (unseen-specialty) retrieval pilot

Otolaryngology videos the projections never trained on: narrated surgery
audio (Whisper) supplies timestamped queries; 64s clips supply frozen
SurgMotion vectors. S1 = MiniLM query-vs-transcript; S2 = InfoNCE on an
ENT-only train split. Needs internet + GPU. Nothing to attach.
""")

code("""import os, torch
os.environ["WANDB_MODE"] = "disabled"
print("torch:", torch.__version__, "| cuda:", torch.cuda.is_available())
!pip install -q yt-dlp gdown openai-whisper sentence-transformers
print("deps ok")
""")

code("import base64\n"
     "FIREBASE_STORE_SRC = base64.b64decode(\"" + FIREBASE_STORE_B64 + "\").decode(\"utf-8\")\n"
     "with open(\"/kaggle/working/firebase_store.py\", \"w\", encoding=\"utf-8\") as _f:\n"
     "    _f.write(FIREBASE_STORE_SRC)\n"
     "print('firebase_store.py staged:', len(FIREBASE_STORE_SRC), 'bytes')\n")

code("""import os
%cd /kaggle/working
if not os.path.isdir("SurgMotion"):
    !git clone -q https://github.com/CAIR-HKISI/SurgMotion.git
    !pip install -q -e ./SurgMotion
else:
    print("repo present")
CKPT = "/kaggle/working/SurgMotion/ckpts/SurgMotion-vitl.pt"
if os.path.isfile(CKPT):
    print("ckpt: working path, %.3f GB" % (os.path.getsize(CKPT) / 1024**3))
else:
    from kaggle_secrets import UserSecretsClient
    try:
        tok = UserSecretsClient().get_secret("HF_TOKEN") or None
    except Exception:
        tok = None
    assert tok, "Need ckpt at " + CKPT + " or HF_TOKEN secret."
    from huggingface_hub import hf_hub_download
    os.makedirs("/kaggle/working/SurgMotion/ckpts", exist_ok=True)
    CKPT = hf_hub_download(repo_id="CAIR-HKISI/SurgMotion",
                           filename="SurgMotion-vitl.pt", token=tok,
                           local_dir="/kaggle/working/SurgMotion/ckpts")
    print("ckpt: via secret")
""")

code("""import os, subprocess, glob, zipfile
ENT = "/kaggle/working/ent"
os.makedirs(ENT + "/videos", exist_ok=True)
PILOT_VIDEOS = 5  # cap videos for the first run
def valid_video(p):
    if not os.path.isfile(p) or os.path.getsize(p) < 5_000_000:
        return False, "too small: %s bytes" % (os.path.getsize(p) if os.path.isfile(p) else -1)
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "csv=p=0", p], capture_output=True, text=True, timeout=300)
    try:
        d = float(r.stdout.strip())
        return (d > 5, "duration %.1fs" % d)
    except Exception:
        return False, "ffprobe: " + (r.stderr.strip()[-200:] or "no duration")
def sniff(p):
    with open(p, "rb") as f:
        magic = f.read(12)
    if magic[:2] == b"PK":
        return "zip"
    if b"ftyp" in magic[4:]:
        return "mp4"
    return "unknown:" + magic[:8].hex()
DRIVE_ID = "177PH24u5FlqKPpyfVckLd3a6Ke8j25wM"
def absorb(path):
    # Unzip-or-quarantine an invalid download. Returns True if mp4s gained.
    kind = sniff(path)
    print("  sniff", os.path.basename(path)[:40], "->", kind)
    if kind == "zip":
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.lower().endswith(".mp4")]
            print("  zip mp4s:", len(names))
            for n in names:
                dest = os.path.join(ENT + "/videos", os.path.basename(n))
                if not os.path.isfile(dest):
                    with open(dest, "wb") as f:
                        f.write(z.read(n))
        os.remove(path)
        return True
    os.rename(path, path + ".bad")
    print("  quarantined")
    return False
for stale in sorted(glob.glob(ENT + "/videos/*")):
    if stale.endswith(".bad"):
        continue
    ok, _ = valid_video(stale)
    if not ok and os.path.isfile(stale):
        absorb(stale)
dl = ENT + "/drive_download.bin"
if not glob.glob(ENT + "/videos/*.mp4") and not os.path.isfile(dl + ".bad"):
    r = subprocess.run(["gdown", "--id", DRIVE_ID, "-O", dl],
                       capture_output=True, text=True, timeout=3600)
    if os.path.isfile(dl):
        print("drive: %.2f GB, absorbing…" % (os.path.getsize(dl) / 1e9))
        absorb(dl)
    else:
        print("gdown failed:", (r.stderr or "")[-300:])
# 1b) Optional YouTube cookies: attach a private cookies.txt dataset to
# enable age-gated playlist videos (export via incognito window per repo docs).
COOK = glob.glob("/kaggle/input/**/cookies.txt", recursive=True)
print("cookies:", "present" if COOK else "absent (age-gated YT videos will fail)")
# 2) Validate; YouTube leg only if Drive yielded nothing valid.
VIDS = []
for v in sorted(glob.glob(ENT + "/videos/*.mp4")):
    ok, reason = valid_video(v)
    print(" ", os.path.basename(v)[:60], round(os.path.getsize(v) / 1e6, 1), "MB ->", reason)
    if ok:
        VIDS.append(v)
if not VIDS:
    import shutil
    if shutil.which("deno") is None and not os.path.isfile(os.path.expanduser("~/.deno/bin/deno")):
        subprocess.run("curl -fsSL https://deno.land/install.sh | sh",
                       shell=True, capture_output=True, timeout=600)
    db = os.path.expanduser("~/.deno/bin")
    if os.path.isdir(db) and db not in os.environ["PATH"]:
        os.environ["PATH"] = db + os.pathsep + os.environ["PATH"]
    PL = "https://www.youtube.com/playlist?list=PLqLDR0CTP9_rneZp5ZbQrFB3vIVTQN9zq"
    cmd = ["yt-dlp", "-f", "best[height<=720]/best", "--merge-output-format", "mp4",
           "-o", ENT + "/videos/yt_%(playlist_index)02d.%(ext)s",
           "--playlist-start", "1", "--playlist-end", "3"]
    if COOK:
        cmd[1:1] = ["--cookies", COOK[0]]
        print("using cookies for age-gated videos")
    cmd.append(PL)
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    print("yt-dlp rc:", r.returncode, (r.stderr or "")[-500:])
    for v in sorted(glob.glob(ENT + "/videos/*.mp4")):
        ok, reason = valid_video(v)
        if ok:
            VIDS.append(v)
VIDS = VIDS[:PILOT_VIDEOS]
print("pilot videos:", len(VIDS))
assert VIDS, "No valid videos."
""")

code("""import subprocess, os, glob, json
# 1-fps frames + 16kHz mono audio per VALID video (first 20 min each: pilot bound).
# One bad file can't kill the batch.
TRIM = 1200  # seconds per video
META = {}
for v in sorted(glob.glob("/kaggle/working/ent/videos/*.mp4")):
    name = os.path.splitext(os.path.basename(v))[0]
    fdir = f"/kaggle/working/ent/frames/{name}"
    os.makedirs(fdir, exist_ok=True)
    try:
        if not glob.glob(fdir + "/*.jpg"):
            subprocess.run(["ffmpeg", "-t", str(TRIM), "-i", v, "-vf", "fps=1", "-q:v", "2",
                            fdir + "/%06d.jpg", "-y", "-loglevel", "error"], check=True)
            subprocess.run(["ffmpeg", "-t", str(TRIM), "-i", v, "-ar", "16000", "-ac", "1",
                            f"/kaggle/working/ent/audio_{name}.wav", "-y",
                            "-loglevel", "error"], check=True)
        n = len(glob.glob(fdir + "/*.jpg"))
        if n > 0:
            META[name] = n
            print(name, n, "frames")
        else:
            print(name, ": no frames, skipped")
    except subprocess.CalledProcessError as e:
        print(name, ": ffmpeg failed, skipped")
json.dump(META, open("/kaggle/working/ent/meta.json", "w"))
assert META, "No video produced frames."
""")

code("""import whisper, glob, os, json
# Whisper-base transcription per video (GPU if available)
model = whisper.load_model("base")
SEGS = {}
for wav in sorted(glob.glob("/kaggle/working/ent/audio_*.wav")):
    name = os.path.basename(wav)[len("audio_"):-len(".wav")]
    out = f"/kaggle/working/ent/transcript_{name}.json"
    if os.path.isfile(out):
        print(name, ": transcript cached"); continue
    print(name, ": transcribing…", flush=True)
    res = model.transcribe(wav, fp16=False)
    json.dump(res["segments"], open(out, "w"))
    print(name, ":", len(res["segments"]), "segments")
print("done")
""")

code("""import json, glob, os
# Clips: non-overlapping 64s windows; caption = transcript text inside window;
# queries = segments overlapping the clip (gold = that clip).
CLIPS, QUERIES = {}, []
for meta_name in json.load(open("/kaggle/working/ent/meta.json")):
    segs = json.load(open(f"/kaggle/working/ent/transcript_{meta_name}.json"))
    dur = max((s["end"] for s in segs), default=0)
    nwin = max(1, int(dur // 64))
    for w in range(nwin):
        s0, s1 = w * 64, (w + 1) * 64
        inside = [s for s in segs if s["start"] < s1 and s["end"] > s0]
        txt = " ".join(s["text"].strip() for s in inside)
        if len(txt.split()) < 5:
            continue  # unnarrated window: no caption, no queries
        cid = f"{meta_name}:w{w}[{s0}-{s1})"
        CLIPS[cid] = (meta_name, s0)
        for s in inside:
            if len(s["text"].split()) >= 4:
                QUERIES.append({"text": s["text"].strip(), "gold": cid, "vid": meta_name})
print("clips:", len(CLIPS), "| queries:", len(QUERIES))
json.dump({"clips": {k: list(v) for k, v in CLIPS.items()}, "queries": QUERIES},
          open("/kaggle/working/ent/plan.json", "w"))
assert CLIPS and QUERIES, "No narrated windows found."
""")

code("""import torch
from evals.foundation_phase_probing.modelcustom.vit_encoder_multiclip import init_module
from PIL import Image
import numpy as np, os
%cd /kaggle/working/SurgMotion
device = "cuda" if torch.cuda.is_available() else "cpu"
model = init_module(resolution=256, frames_per_clip=64, checkpoint=CKPT,
    model_kwargs={"encoder": {"checkpoint_key": "encoder",
        "img_temporal_dim_size": None, "model_name": "vit_large",
        "patch_size": 16, "tubelet_size": 2, "uniform_power": True,
        "use_rope": True}},
    wrapper_kwargs={"max_frames": 128, "use_pos_embed": False})
model = model.to(device).eval()
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)
def load_clip(name, s0):
    arr = []
    for sec in range(s0, s0 + 64):
        p = f"/kaggle/working/ent/frames/{name}/{sec + 1:06d}.jpg"
        if not os.path.isfile(p):
            continue
        arr.append(np.array(Image.open(p).convert("RGB").resize((256, 256))))
    assert len(arr) >= 8, f"too few frames for {name}@{s0}"
    # sample/pad to exactly 64
    idx = np.linspace(0, len(arr) - 1, 64).astype(int)
    t = torch.from_numpy(np.stack([arr[i] for i in idx])).permute(3, 0, 1, 2)
    t = t.unsqueeze(0).float() / 255.0
    return ((t - MEAN) / STD)
NPZ = "/kaggle/working/ent/surgmotion_ent_embs.npz"
if os.path.isfile(NPZ):
    print("embeddings cached")
else:
    ids, embs = [], []
    items = sorted(CLIPS.items())
    with torch.no_grad():
        for i, (cid, (name, s0)) in enumerate(items):
            try:
                x = load_clip(name, s0).to(device)
                with torch.autocast(device_type="cuda" if device == "cuda" else "cpu",
                                    dtype=torch.bfloat16):
                    out = model([[x]])[0].float().cpu().numpy()
                v = out.mean(axis=1)[0]
                v = v / (np.linalg.norm(v) + 1e-9)
                ids.append(cid); embs.append(v)
            except Exception as e:
                print("  skip", cid, type(e).__name__, str(e)[:120])
            print(f"  {i+1}/{len(items)}", flush=True)
    np.savez(NPZ, ids=np.array(ids), embs=np.stack(embs).astype(np.float32))
    print("saved", NPZ)

# ---- Firebase Firestore upload: embeddings + per-clip metadata ----------
!pip install -q firebase-admin
import sys
sys.path.insert(0, "/kaggle/working")
from firebase_store import build_rows_from_npz, upload_embeddings, write_run_summary
_rows = build_rows_from_npz(NPZ, plan_path="/kaggle/working/ent/plan.json",
                            extra={"specialty": "ent"})
_n = upload_embeddings(_rows, source="ent-pilot", corpus="ent-youtube",
                       model="SurgMotion-vitl 64f meanpool L2")
write_run_summary(source="ent-pilot", count=_n, corpus="ent-youtube",
                  model="SurgMotion-vitl 64f meanpool L2",
                  notes="ent kernel run")
""")

code('''"""ENT S1 vs S2 (MiniLM; 80/20 query split, same-specialty)."""
import json
import numpy as np, pandas as pd, torch, torch.nn as nn
!pip install -q firebase-admin
import sys
sys.path.insert(0, "/kaggle/working")
from firebase_store import load_bank_or_npz
BIDS, B, _metas = load_bank_or_npz(
    "/kaggle/working/ent/surgmotion_ent_embs.npz",
    source="ent-pilot", corpus="ent-youtube")
plan = json.load(open("/kaggle/working/ent/plan.json"))
have = set(BIDS)
E = {c: B[BIDS.index(c)] for c in plan["clips"] if c in have}
clips = [c for c in plan["clips"] if c in have]
pos = {c: i for i, c in enumerate(clips)}
V = np.stack([E[c] for c in clips]).astype(np.float32)
Q = [q for q in plan["queries"] if q["gold"] in have]
caps = {}
for c in clips:
    qs = [q["text"] for q in Q if q["gold"] == c]
    caps[c] = " ".join(qs)
from sentence_transformers import SentenceTransformer
st = SentenceTransformer("all-MiniLM-L6-v2")
Qe = st.encode([q["text"] for q in Q], normalize_embeddings=True).astype(np.float32)
Ce = st.encode([caps[c] for c in clips], normalize_embeddings=True).astype(np.float32)
rng = np.random.default_rng(0)
idx = rng.permutation(len(Q))
tri, tei = idx[:int(0.8 * len(Q))], idx[int(0.8 * len(Q)):]
gold = np.array([pos[Q[i]["gold"]] for i in tei])
S1 = np.argsort(-(Qe[tei] @ Ce.T), axis=1)[:, :10]
Qt = torch.from_numpy(Qe[tri]); Vt = torch.from_numpy(V[np.array([pos[Q[i]["gold"]] for i in tri])])
Pq = nn.Linear(Qt.shape[1], 128, bias=False); Pv = nn.Linear(V.shape[1], 128, bias=False)
opt = torch.optim.Adam(list(Pq.parameters()) + list(Pv.parameters()), lr=3e-3)
for ep in range(40):
    perm = torch.randperm(len(Qt)); tot = 0; nb = 0
    for s in range(0, len(Qt), 256):
        b = perm[s:s + 256]
        if len(b) < 2: continue
        opt.zero_grad()
        zq = nn.functional.normalize(Pq(Qt[b]), dim=1)
        zv = nn.functional.normalize(Pv(Vt[b]), dim=1)
        L = (zq @ zv.T) / 0.07
        t = torch.arange(len(b))
        loss = 0.5 * (nn.functional.cross_entropy(L, t) + nn.functional.cross_entropy(L.T, t))
        loss.backward(); opt.step(); tot += loss.item(); nb += 1
    if (ep + 1) % 10 == 0: print(f"  ep {ep+1} loss={tot/max(nb,1):.4f}", flush=True)
with torch.no_grad():
    Zq = nn.functional.normalize(Pq(torch.from_numpy(Qe[tei])), dim=1).numpy()
    Zv = nn.functional.normalize(Pv(torch.from_numpy(V)), dim=1).numpy()
S2 = np.argsort(-(Zq @ Zv.T), axis=1)[:, :10]
RND = np.stack([rng.choice(len(clips), size=min(10, len(clips)), replace=False) for _ in tei])
def R_(ix, k): return float(np.mean([gold[i] in ix[i, :k] for i in range(len(tei))]))
rows = [{"system": n, "n": len(tei), "R@1": R_(ix, 1), "R@5": R_(ix, 5), "R@10": R_(ix, 10)}
        for n, ix in [("random", RND), ("S1_caption", S1), ("S2_learned_align", S2)]]
res = pd.DataFrame(rows)
print(res.round(4).to_string(index=False))
res.to_csv("/kaggle/working/ent/ent_results.csv", index=False)
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
dd = res.set_index("system")
fig, ax = plt.subplots(figsize=(8, 4))
x = range(len(dd)); w = 0.25
for j, k in enumerate(["R@1", "R@5", "R@10"]):
    ax.bar([i + j * w for i in x], dd[k], width=w, label=k)
ax.set_xticks([i + w for i in x]); ax.set_xticklabels(dd.index, rotation=12, ha="right")
ax.set_ylabel("Recall"); ax.legend(); ax.set_title("ENT unseen-specialty retrieval")
fig.tight_layout(); fig.savefig("/kaggle/working/ent/ent_bars.png", dpi=140)
print("saved ent_results.csv + ent_bars.png")
''')

code('''"""EXPORT for VR-compare: spatial tokens (16x16, time-averaged) + file manifest.
Skips clips already exported. DOWNLOAD to ai/: surgmotion_ent_spatial.npz,
plan.json, transcript_<video>.json (all under /kaggle/working/ent/)."""
import os, glob, json
import numpy as np, torch
D = "/kaggle/working/ent"
SP = f"{D}/surgmotion_ent_spatial.npz"
done = set()
if os.path.isfile(SP):
    try:
        _p = np.load(SP, allow_pickle=True)
        done = set(str(i) for i in _p["ids"])
        print("already exported:", len(done))
    except Exception as e:
        print("rebuilding (unreadable npz):", type(e).__name__)
plan = json.load(open(f"{D}/plan.json"))
todo = [(c, v) for c, v in sorted(plan["clips"].items()) if c not in done]
print("clips to export:", len(todo))
ids, toks = [], []
with torch.no_grad():
    for n, (cid, (name, s0)) in enumerate(todo):
        try:
            x = load_clip(name, s0).to(device)
            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu",
                                dtype=torch.bfloat16):
                out = model([[x]])[0].float().cpu().numpy()[0]  # (8192,1024)
            g = out.reshape(32, 16, 16, 1024).mean(axis=0)      # time-avg -> 16x16
            g = g / (np.linalg.norm(g, axis=-1, keepdims=True) + 1e-9)
            ids.append(cid)
            toks.append(g.astype(np.float32))
        except Exception as e:
            print("  skip", cid[:60], type(e).__name__, str(e)[:100])
        if (n + 1) % 10 == 0:
            print(f"  {n+1}/{len(todo)}", flush=True)
if ids:
    if done:
        _p = np.load(SP, allow_pickle=True)
        ids = list(_p["ids"]) + ids
        toks = [a for a in _p["toks"]] + toks
    np.savez(SP, ids=np.array(ids), toks=np.stack(toks))
    print("saved", SP, np.stack(toks).shape)
print("MANIFEST (download to ai/):")
for p in sorted(glob.glob(D + "/surgmotion_ent_spatial.npz") + glob.glob(D + "/plan.json") +
                glob.glob(D + "/transcript_*.json")):
    print(f"  {os.path.basename(p)} {os.path.getsize(p)/1e6:.1f} MB")
''')

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3",
                                  "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.10"}},
      "nbformat": 4, "nbformat_minor": 5}

os.makedirs(KDIR, exist_ok=True)
with open(os.path.join(KDIR, "ent_pilot.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
with open(os.path.join(KDIR, "kernel-metadata.json"), "w", encoding="utf-8") as f:
    json.dump({"id": "georgtawadrous/ent-pilot",
               "title": "Ent pilot",
               "code_file": "ent_pilot.ipynb",
               "language": "python", "kernel_type": "notebook",
               "is_private": "true", "enable_gpu": "true",
               "enable_internet": "true",
               "dataset_sources": [],
               "competition_sources": [], "kernel_sources": []}, f, indent=1)
print("Wrote", len(cells), "cells to", KDIR)
