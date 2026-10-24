"""ENT-FULL + VR visual validation loop.

1. Encode the ENTIRE ENT corpus (no video cap, no trim cap, resume-safe per-video
   caches): 1fps frames + Whisper transcripts + 64s windows + real ViT-L vectors.
2. VR/sample query: any mp4 attached as input (auto-discovered, corpus excluded)
   is embedded per 64s span and matched top-k against the full ENT bank.
3. Visual verdict pack for Dr. Anas: trimmed review clips (VR span + ENT window
   side by side), exact-moment stills, transcripts, and a review CSV to confirm.
Outputs (downloadable): review.html, review_clips/, review_frames/, vr_review.csv

Embeddings + metadata (video, window, caption, queries) are stored in
**Firebase Firestore** (collection `embeddings`, project surgivideorag) via
the `firebase_store` module; the npz remains as a local cache/fallback.
Requires the Kaggle secret FIREBASE_SERVICE_ACCOUNT.

Push: kaggle kernels push -p kaggle_push/entfull_kernel
"""
import base64
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.dirname(HERE)
KDIR = os.path.join(HERE, "entfull_kernel")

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

md("""# ENT full-memory + VR visual validation

**Flow:** entire ENT corpus → embeddings bank → VR/sample video in → top-k ENT
moments out → side-by-side review pack (video + exact frame + transcript) for
visual confirmation. Long run (hours): every stage resumes from cache.
Attach: a VR/sample mp4 (any dataset, auto-found). Internet + GPU on.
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
    print("ckpt ok")
else:
    from kaggle_secrets import UserSecretsClient
    tok = UserSecretsClient().get_secret("HF_TOKEN")
    assert tok, "Need ckpt or HF_TOKEN secret."
    from huggingface_hub import hf_hub_download
    os.makedirs("/kaggle/working/SurgMotion/ckpts", exist_ok=True)
    CKPT = hf_hub_download(repo_id="CAIR-HKISI/SurgMotion",
                           filename="SurgMotion-vitl.pt", token=tok,
                           local_dir="/kaggle/working/SurgMotion/ckpts")
    print("ckpt via secret")
""")

code("""import os, subprocess, glob, zipfile
ENT = "/kaggle/working/entfull"
os.makedirs(ENT + "/videos", exist_ok=True)
def valid_video(p):
    if not os.path.isfile(p) or os.path.getsize(p) < 5_000_000:
        return False
    r = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration",
                        "-of", "csv=p=0", p], capture_output=True, text=True, timeout=300)
    try:
        return float(r.stdout.strip()) > 5
    except Exception:
        return False
def sniff(p):
    with open(p, "rb") as f:
        m = f.read(12)
    return "zip" if m[:2] == b"PK" else ("mp4" if b"ftyp" in m[4:] else "other")
DRIVE_ID = "177PH24u5FlqKPpyfVckLd3a6Ke8j25wM"
dl = ENT + "/drive_download.bin"
if not glob.glob(ENT + "/videos/*.mp4") and not os.path.isfile(dl + ".bad"):
    r = subprocess.run(["gdown", "--id", DRIVE_ID, "-O", dl],
                       capture_output=True, text=True, timeout=3600)
    if os.path.isfile(dl):
        k = sniff(dl)
        print("drive type:", k, round(os.path.getsize(dl) / 1e9, 2), "GB")
        if k == "zip":
            with zipfile.ZipFile(dl) as z:
                ns = [n for n in z.namelist() if n.lower().endswith(".mp4")]
                print("zip mp4s:", len(ns))
                for n in ns:
                    d = os.path.join(ENT + "/videos", os.path.basename(n))
                    if not os.path.isfile(d):
                        with open(d, "wb") as f:
                            f.write(z.read(n))
            os.remove(dl)
        elif k == "mp4":
            os.rename(dl, ENT + "/videos/drive_ent.mp4")
        else:
            os.rename(dl, dl + ".bad")
VIDS = [v for v in sorted(glob.glob(ENT + "/videos/*.mp4")) if valid_video(v)]
print("corpus videos:", len(VIDS))
assert VIDS, "No valid corpus videos."
""")

code("""import subprocess, os, glob, json
# FULL length (no trim cap). Resume-safe per video.
META = json.load(open(ENT + "/meta.json")) if os.path.isfile(ENT + "/meta.json") else {}
for v in sorted(glob.glob("/kaggle/working/entfull/videos/*.mp4")):
    name = os.path.splitext(os.path.basename(v))[0]
    fdir = f"/kaggle/working/entfull/frames/{name}"
    os.makedirs(fdir, exist_ok=True)
    try:
        if name not in META or not glob.glob(fdir + "/*.jpg"):
            subprocess.run(["ffmpeg", "-i", v, "-vf", "fps=1", "-q:v", "2",
                            fdir + "/%06d.jpg", "-y", "-loglevel", "error"], check=True)
            subprocess.run(["ffmpeg", "-i", v, "-ar", "16000", "-ac", "1",
                            f"/kaggle/working/entfull/audio_{name}.wav", "-y",
                            "-loglevel", "error"], check=True)
        n = len(glob.glob(fdir + "/*.jpg"))
        if n:
            META[name] = n
            print(name, n, "frames", flush=True)
    except subprocess.CalledProcessError:
        print(name, ": ffmpeg failed, skipped")
json.dump(META, open("/kaggle/working/entfull/meta.json", "w"))
assert META, "No frames."
""")

code("""import whisper, glob, os, json
model = whisper.load_model("base")
for wav in sorted(glob.glob("/kaggle/working/entfull/audio_*.wav")):
    name = os.path.basename(wav)[len("audio_"):-len(".wav")]
    out = f"/kaggle/working/entfull/transcript_{name}.json"
    if os.path.isfile(out):
        print(name, ": cached"); continue
    print(name, ": transcribing…", flush=True)
    res = model.transcribe(wav, fp16=False)
    json.dump(res["segments"], open(out, "w"))
    print(name, ":", len(res["segments"]), "segments", flush=True)
""")

code("""import json, glob, os
CLIPS, QUERIES = {}, []
META = json.load(open("/kaggle/working/entfull/meta.json"))
for name in META:
    segs = json.load(open(f"/kaggle/working/entfull/transcript_{name}.json"))
    dur = max((s["end"] for s in segs), default=0)
    for w in range(max(1, int(dur // 64))):
        s0, s1 = w * 64, (w + 1) * 64
        inside = [s for s in segs if s["start"] < s1 and s["end"] > s0]
        if sum(len(s["text"].split()) for s in inside) < 5:
            continue
        cid = f"{name}:w{w}[{s0}-{s1})"
        CLIPS[cid] = (name, s0)
        for s in inside:
            if len(s["text"].split()) >= 4:
                QUERIES.append({"text": s["text"].strip(), "gold": cid, "vid": name})
print("clips:", len(CLIPS), "| queries:", len(QUERIES))
json.dump({"clips": {k: list(v) for k, v in CLIPS.items()}, "queries": QUERIES},
          open("/kaggle/working/entfull/plan.json", "w"))
""")

code("""import torch
from evals.foundation_phase_probing.modelcustom.vit_encoder_multiclip import init_module
from PIL import Image
import numpy as np, os, json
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
plan = json.load(open("/kaggle/working/entfull/plan.json"))
NPZ = "/kaggle/working/entfull/surgmotion_entfull_embs.npz"
done = set()
if os.path.isfile(NPZ):
    _p = np.load(NPZ, allow_pickle=True)
    done = set(str(i) for i in _p["ids"])
    print("cached embeddings:", len(done))
def load_clip(name, s0):
    arr = []
    for sec in range(s0, s0 + 64):
        p = f"/kaggle/working/entfull/frames/{name}/{sec + 1:06d}.jpg"
        if os.path.isfile(p):
            arr.append(np.array(Image.open(p).convert("RGB").resize((256, 256))))
    assert len(arr) >= 8
    idx = np.linspace(0, len(arr) - 1, 64).astype(int)
    t = torch.from_numpy(np.stack([arr[i] for i in idx])).permute(3, 0, 1, 2)
    return (((t.unsqueeze(0).float() / 255.0) - MEAN) / STD)
todo = [(c, v) for c, v in sorted(plan["clips"].items()) if c not in done]
print("to embed:", len(todo))
ids, embs = [], []
with torch.no_grad():
    for n, (cid, (name, s0)) in enumerate(todo):
        try:
            x = load_clip(name, s0).to(device)
            with torch.autocast(device_type="cuda" if device == "cuda" else "cpu",
                                dtype=torch.bfloat16):
                out = model([[x]])[0].float().cpu().numpy()
            v = out.mean(axis=1)[0]
            ids.append(cid)
            embs.append((v / (np.linalg.norm(v) + 1e-9)).astype(np.float32))
        except Exception as e:
            print("  skip", cid[:60], type(e).__name__)
        if (n + 1) % 20 == 0:
            print(f"  {n+1}/{len(todo)}", flush=True)
            np.savez(NPZ + ".part", ids=np.array(ids), embs=np.stack(embs))  # crash-safe
if ids:
    if done:
        _p = np.load(NPZ if os.path.isfile(NPZ) else NPZ + ".part", allow_pickle=True)
        keep = [i for i, c in enumerate(_p["ids"]) if str(c) not in set(ids)]
        ids = [str(c) for c in _p["ids"][keep]] + ids
        embs = [a for a in _p["embs"][keep]] + embs
    np.savez(NPZ, ids=np.array(ids), embs=np.stack(embs))
    print("bank:", NPZ, np.stack(embs).shape)

# ---- Firebase Firestore upload: embeddings + per-clip metadata ----------
!pip install -q firebase-admin
import sys
sys.path.insert(0, "/kaggle/working")
from firebase_store import build_rows_from_npz, upload_embeddings, write_run_summary
if os.path.isfile(NPZ):
    _rows = build_rows_from_npz(NPZ, plan_path="/kaggle/working/entfull/plan.json",
                                extra={"specialty": "ent"})
    _n = upload_embeddings(_rows, source="entfull-vr", corpus="ent-full",
                           model="SurgMotion-vitl 64f meanpool L2")
    write_run_summary(source="entfull-vr", count=_n, corpus="ent-full",
                      model="SurgMotion-vitl 64f meanpool L2",
                      notes="entfull kernel run")
else:
    print("Firestore upload skipped: no embedding bank at", NPZ)
""")

with open(os.path.join(SRC, "surgrag_pilot", "metadata.py"), encoding="utf-8") as _f:
    _md_src = _f.read()
code("%%writefile /kaggle/working/surgrag_pilot/__init__.py\n" + '"""pkg"""\n')
code("%%writefile /kaggle/working/surgrag_pilot/metadata.py\n" + _md_src)

code('''"""VR query + VISUAL verdict pack for Dr. Anas."""
import json, os, glob, subprocess, sys
sys.path.insert(0, "/kaggle/working")
import numpy as np
# VR mp4 = any input video that is NOT the corpus (corpus lives in working, so any input mp4 qualifies)
cands = glob.glob("/kaggle/input/**/*.mp4", recursive=True)
print("candidate query videos:", [os.path.basename(c) for c in cands])
assert cands, "Attach a VR/sample mp4 dataset (or upload the file to a dataset)."
VR = sorted(cands)[0]
print("query:", VR)
import torch, cv2
from PIL import Image
%cd /kaggle/working/SurgMotion
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)
def embed_mp4_span(mp4, t0, dur=64):
    cap = cv2.VideoCapture(mp4)
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    idx = np.linspace(int(t0 * fps), min(int((t0 + dur) * fps), total - 1), 64).astype(int)
    arr = []
    for fi in idx:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, fr = cap.read()
        if ok:
            arr.append(np.array(Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)).resize((256, 256))))
    cap.release()
    while len(arr) < 64:
        arr.append(arr[-1])
    t = torch.from_numpy(np.stack(arr)).permute(3, 0, 1, 2).unsqueeze(0).float() / 255.0
    return (((t - MEAN) / STD).to(device))
cap = cv2.VideoCapture(VR)
DUR = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) / (cap.get(cv2.CAP_PROP_FPS) or 25.0))
cap.release()
print("VR duration (s):", DUR)
d = None
import sys
sys.path.insert(0, "/kaggle/working")
from firebase_store import load_bank_or_npz
BIDS, B, _metas = load_bank_or_npz(
    "/kaggle/working/entfull/surgmotion_entfull_embs.npz",
    source="entfull-vr", corpus="ent-full")
B = B.astype(np.float32)
plan = json.load(open("/kaggle/working/entfull/plan.json"))
# filename-as-metadata: tell the kernel which procedure the VR run simulates
# (e.g. "myringotomy"); ENT clips whose FILENAME matches get +0.15. Leave ""
# for pure-visual ranking.
VR_PROCEDURE = ""
K = 3
OUT = "/kaggle/working/review"
os.makedirs(OUT + "/clips", exist_ok=True)
os.makedirs(OUT + "/frames", exist_ok=True)
rows = []
nspans = max(1, min(int(DUR // 64), 3))  # first 3 VR spans (pilot)
with torch.no_grad():
    for w in range(nspans):
        t0 = w * 64
        x = embed_mp4_span(VR, t0).to(device)
        with torch.autocast(device_type="cuda" if device == "cuda" else "cpu", dtype=torch.bfloat16):
            out = model([[x]])[0].float().cpu().numpy()
        q = out.mean(axis=1)[0]
        q = (q / (np.linalg.norm(q) + 1e-9)).astype(np.float32)
        sims = B @ q
        from surgrag_pilot.metadata import fused_score, explain
        qt = {"procedure": VR_PROCEDURE, "instruments": []}
        fused, boosts, why = [], [], []
        for j, c in enumerate(BIDS):
            nm = plan["clips"][c][0]
            ct = {"procedure": nm.replace("_", " "), "instruments": [],
                  "narrated_words": 99}
            s, parts = fused_score(float(sims[j]), qt, ct)
            fused.append(s)
            boosts.append(round(s - float(sims[j]), 4))
            why.append(explain(parts))
        fused = np.array(fused)
        procm = np.array(boosts)
        top = np.argsort(-fused)[:K]
        # review clip: VR span (re-encode for accurate seek)
        vrf = f"vr_span{w}_{t0}-{t0+64}.mp4"
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(t0), "-i", VR,
                        "-t", "64", vrc := f"{OUT}/clips/{vrf}"], check=False)
        for r, i in enumerate(top):
            cid = BIDS[i]
            name, s0 = plan["clips"][cid]
            src = None
            for cand in glob.glob(f"/kaggle/working/entfull/videos/{name}*.mp4"):
                src = cand
                break
            ecf = f"ent_{w}_{r}_{name}_at{s0}.mp4"
            if src:
                subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-ss", str(s0), "-i", src,
                                "-t", "64", f"{OUT}/clips/{ecf}"], check=False)
            else:
                ecf = ""
            # exact-moment still: middle frame of the ENT window
            frf = f"ent_{w}_{r}_{name}_at{s0 + 32}.jpg"
            jp = f"/kaggle/working/entfull/frames/{name}/{s0 + 32 + 1:06d}.jpg"
            if os.path.isfile(jp):
                import shutil
                shutil.copy(jp, f"{OUT}/frames/{frf}")
            else:
                frf = ""
            # transcript of the moment
            segs = json.load(open(f"/kaggle/working/entfull/transcript_{name}.json"))
            tr = " ".join(s["text"].strip() for s in segs
                          if s["start"] < s0 + 64 and s["end"] > s0)[:500]
            rows.append({"vr_span": f"{t0}-{t0+64}", "rank": r + 1, "ent_clip": cid,
                         "vr_file": vrf, "ent_file": ecf, "frame_file": frf,
                         "ent_video": name, "ent_t0": s0,
                         "sim_visual": round(float(sims[i]), 4),
                         "sim_boost": round(float(procm[i]), 4),
                         "sim": round(float(fused[i]), 4),
                         "match_reason": why[i],
                         "transcript": tr, "clinician_match": "", "notes": ""})
            print(f"VR [{t0}-{t0+64}] -> {cid} visual={float(sims[i]):.3f} | {why[i]}")
import pandas as pd
RDF = pd.DataFrame(rows)
RDF.to_csv(f"{OUT}/vr_review.csv", index=False)
html = ["<html><body><h1>VR vs ENT visual review (Dr. Anas)</h1>",
        "<p>Play each pair. Confirm match (1) or not (0) in the clinician_match column of vr_review.csv.</p>"]
for _, r in RDF.iterrows():
    html.append(f"<hr><h2>VR [{r['vr_span']}] vs {r['ent_clip']} (sim {r['sim']})</h2>")
    html.append(f"<p><b>Transcript of ENT moment:</b> {r['transcript']}</p>")
    if r["frame_file"]:
        html.append(f"<p><b>Exact moment still (t+32s):</b><br><img width=45% src='frames/{r['frame_file']}'></p>")
    html.append(f"<video controls width=45% src='clips/{r['vr_file']}'></video> ")
    if r["ent_file"]:
        html.append(f"<video controls width=45% src='clips/{r['ent_file']}'></video>")
open(f"{OUT}/review.html", "w").write(chr(10).join(html) + chr(10) + "</body></html>")
print("REVIEW PACK:", OUT, "| rows:", len(rows))
print("Files: review.html, vr_review.csv, clips/, frames/ (all downloadable outputs)")
''')

nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3",
                                  "language": "python", "name": "python3"},
                   "language_info": {"name": "python", "version": "3.10"}},
      "nbformat": 4, "nbformat_minor": 5}

os.makedirs(KDIR, exist_ok=True)
with open(os.path.join(KDIR, "entfull_vr.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb, f, indent=1)
with open(os.path.join(KDIR, "kernel-metadata.json"), "w", encoding="utf-8") as f:
    json.dump({"id": "georgtawadrous/entfull-vr",
               "title": "Entfull vr",
               "code_file": "entfull_vr.ipynb",
               "language": "python", "kernel_type": "notebook",
               "is_private": "true", "enable_gpu": "true",
               "enable_internet": "true",
               "dataset_sources": [],
               "competition_sources": [], "kernel_sources": []}, f, indent=1)
print("Wrote", len(cells), "cells to", KDIR)
