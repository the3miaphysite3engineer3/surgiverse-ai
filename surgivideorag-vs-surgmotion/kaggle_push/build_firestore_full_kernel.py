"""Builds the firestore-full Kaggle kernel.

Downloads three surgical datasets straight into a Kaggle session WITHOUT
unpacking the big archives (remote-zip ranged reads / selective member
extraction), computes SurgMotion-vitl 64-frame embeddings, and stores them
in Firestore (project surgivideorag) with per-clip and per-video metadata
(video title + surgery name).

Datasets:
  1. ent.zip (Google Drive, 4.98 GB)      - 37 ENT surgery videos
  2. m2cai16-workflow.zip (S3, 80.6 GB)   - 41 cholecystectomy mp4s + phase labels
  3. CholecT50.zip (S3, 62.7 GB)          - 50 cholecystectomy videos as 1-fps PNGs + labels
  4. cholec80 (attached Kaggle dataset mohaddesehkz/cholec80, split zip
     cholec80.zip.part01..14, ~75 GB)     - 80 cholecystectomy mp4s (25 fps) +
                                           phase annotations (7 phases)

Firestore (via firebase_store.py + Vector fields):
  embeddings/{clip_id}        one doc per 64-frame clip embedding
  embedding_videos/{video}    one doc per video: title, surgery_name, corpus,
                              counts, duration, video-level mean embedding (Vector)
  embedding_runs/{run_id}     run summaries

Setup (Kaggle):
  - Add-ons -> Secrets: HF_TOKEN (SurgMotion-vitl.pt is gated)
  - Add-ons -> Secrets: FIREBASE_SERVICE_ACCOUNT (full service-account JSON)
  - Settings -> Internet ON, GPU on.
  - SMOKE_TEST=True runs 1 video per dataset first; flip False for the full run.

Push: kaggle kernels push -p kaggle_push/firestore_full_kernel
"""
import base64
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
KDIR = os.path.join(HERE, "firestore_full_kernel")

with open(os.path.join(HERE, "firebase_store.py"), encoding="utf-8") as _fs:
    FIREBASE_STORE_B64 = base64.b64encode(_fs.read().encode("utf-8")).decode("ascii")

cells = []


def md(text):
    cells.append({"cell_type": "markdown", "metadata": {}, "source": text})


def code(text):
    cells.append({"cell_type": "code", "metadata": {},
                  "execution_count": None, "outputs": [], "source": text})


# ----------------------------------------------------------------- 0 md
md("""# Firestore full embed: ENT + m2cai16-workflow + CholecT50 -> SurgMotion -> Firestore

Downloads three datasets **without unpacking the big archives** (HTTP-range remote-zip
reads + selective member extraction), computes **SurgMotion-vitl** 64-frame clip
embeddings, and uploads everything to Firestore (project `surgivideorag`):

| collection | contents |
|---|---|
| `embeddings/{clip_id}` | one doc per 64-frame clip: 1024-d vector (`vec_f32_b64` + `embedding` Vector field), video, window, phase/caption, dataset, specialty, split |
| `embedding_videos/{video_id}` | one doc per video: **title, surgery_name**, corpus, clip count, duration, video-level mean embedding |
| `embedding_runs/{run_id}` | one summary per upload run |

Datasets (all read in-place):
1. **ent.zip** (Google Drive, 4.98 GB) - 37 ENT surgery videos, title = surgery name
2. **m2cai16-workflow.zip** (S3, 80.6 GB) - 41 cholecystectomy mp4s + per-frame phase labels (25 fps)
3. **CholecT50.zip** (S3, 62.7 GB) - 50 cholecystectomy videos as 1-fps PNGs + label JSONs
4. **cholec80** (attached dataset `mohaddesehkz/cholec80`, split zip ~75 GB) -
   80 cholecystectomy mp4s (25 fps) + phase annotations, read via split-zip
   concatenation without unpacking (one transient mp4 on disk at a time)

**Setup before running**
- Add-ons -> Secrets: `HF_TOKEN` (SurgMotion-vitl.pt is a gated HF model)
- Add-ons -> Secrets: `FIREBASE_SERVICE_ACCOUNT` (the FULL service-account JSON)
- Add-ons -> Secrets: `R2_S3` (JSON `{"account","key","secret"}` for the
  Kaggle -> Cloudflare R2 evidence-frame upload; embeddings continue without it)
- Settings -> Internet **ON**, accelerator **GPU**.
- Optional but recommended: attach ENT videos as a dataset (`ent.zip` or the loose
  mp4s) — Drive rate-limits ent.zip with 'too many users' errors, and the attached
  copy bypasses Drive entirely. The kernel auto-detects `/kaggle/input/**/ent.zip`
  or mp4s matching the 37 known surgery names.
- `SMOKE_TEST = False` (config cell) runs everything (37+41+50+80 videos,
  several hours on P100/T4x2). Set `True` for a 1-video-per-dataset smoke test
  (~30 min, validates end-to-end incl. Firestore).
- cholec80 needs its dataset attached (Add Data -> `mohaddesehkz/cholec80`); it is
  also declared in kernel-metadata so pushed runs auto-attach it.
- Uploads are idempotent and **resumable**: already-uploaded clip ids are skipped on re-run.""")

# ----------------------------------------------------------------- 1 config
code(r'''# ============================================================
# CONFIG
# ============================================================
import os, shutil

os.environ["WANDB_MODE"] = "disabled"
os.environ["WANDB_SILENT"] = "true"

SOURCE_TAG   = "firestore-full-v1"     # `source` field on every doc
MODEL_TAG    = "SurgMotion-vitl 64f meanpool L2"
EMB_DIM      = 1024
PROJECT_ID   = "surgivideorag"
COLL_EMBS    = "embeddings"            # firebase_store default collection
COLL_VIDEOS  = "embedding_videos"
COLL_RUNS    = "embedding_runs"

SMOKE_TEST   = False   # False: full run (all videos); True: 1 video per dataset (fast validation)
MAX_VIDEOS_PER_DATASET = 1 if SMOKE_TEST else None

WORK = "/kaggle/working"
TMP   = "/kaggle/tmp"            # ephemeral VM disk (NOT saved as output) - transient videos
os.makedirs(WORK, exist_ok=True)
os.makedirs(TMP, exist_ok=True)  # /kaggle/tmp does NOT exist by default -> gdown/open fail without this
WINDOW_S, N_FRAMES, RES = 64.0, 64, 256

# ---- evidence frames (shown on the clinical dashboard) ----
R2_PUBLIC = "https://pub-5b5d16787ce8491a813046fe6c252b22.r2.dev"  # thumbs served here
THUMB_PREFIX = "thumbs/firestore-full-v1"
THUMB_W, THUMB_Q = 512, 72
SAVE_THUMBS = True     # mid-window JPEG per clip -> R2, thumb_url merged into clip doc
BACKFILL_THUMBS = True  # clips already embedded still get thumb_url merged (no re-embed)

# ---- dataset endpoints ----
ENT_DRIVE_ID = "177PH24u5FlqKPpyfVckLd3a6Ke8j25wM"     # ent.zip (4.98 GB)
M2CAI_URL    = "https://s3.unistra.fr/camma_public/datasets/m2cai16/m2cai16-workflow/m2cai16-workflow.zip"
CHOLECT50_URL = "https://s3.unistra.fr/camma_public/datasets/cholect50/CholecT50.zip"
# Note: m2cai16-workflow.zip is publicly readable despite the archived
# credentials (m2cai_workflow / m2cai_workflow_challenge_2016) - the S3
# endpoint rejects Basic-auth on that object, anonymous access works.

# Verified ent.zip member stems (== the 37 videos in surgmotion_ent_embs.npz).
# Fallback when the Drive central-directory scan is rate-limited.
ENT_FALLBACK_STEMS = [
    "Acoustic_neuroma_vestibular_schwannoma_surgery_-_Retrosigmoid_approach",
    "Acoustic_neuroma_vestibular_schwannoma_surgery_-_Translabyrinthine_approach",
    "Adenoidectomy",
    "Anterolateral_thigh_ALT_free_flap_harvest",
    "Bone_anchored_hearing_aid_-_Cochlear_BAHA_Connect",
    "Branchial_cleft_cyst_removal",
    "Cochlear_implant_surgery",
    "Ear_drum_repair_tympanoplasty_with_lateral_graft",
    "Ear_tube_placement_myringotomy",
    "Endoscopic_ear_surgery_-_facial_nerve_hemangioma_removal",
    "Endoscopic_ear_surgery_-_glomus_tympanicum_tympanic_paraganglioma",
    "Endoscopic_pituitary_surgery_-_transsphenoidal_approach",
    "Eustachian_tube_balloon_dilation_for_eustachian_tube_dysfunction",
    "Full_Functional_Endoscopic_Sinus_Surgery_FESS_for_sinusitis",
    "Functional_Endoscopic_Sinus_Surgery_FESS_for_Sinusitis",
    "Meniere_s_disease_-_Labyrinthectomy",
    "Meniere_s_disease_-_endolymphatic_sac_decompression",
    "Microtia_atresia_ear_canal_reconstruction",
    "Obstructive_sleep_apnea_surgery_-_inspire_therapy_surgical_implant",
    "Parotidectomy",
    "Radial_forearm_free_flap_RFFF_harvest",
    "Revision_Stapedectomy_for_otosclerosis",
    "Scapular_tip_free_flap_harvest",
    "Septoplasty_turbinate_reduction_surgery",
    "Sinus_fungus_ball_sphenoid_mycetoma_removal",
    "Stapedectomy_for_otosclerosis",
    "Submandibular_gland_excision",
    "Supraglottoplasty_and_bronchoscopy_for_noisy_breathing",
    "Surgery_for_chronic_rhinitis_runny_nose_-_SP3",
    "TORS_Robotic_resection_of_HPV-related_tongue_and_throat_cancer",
    "TORS_Robotic_resection_of_HPV-related_tonsil_and_throat_cancer",
    "Thyroid_cartilage_reduction_Adam_s_apple_Reduction_tracheal_shave_chondrolaryngoplasty",
    "Thyroidectomy",
    "Tonsillectomy",
    "Tracheostomy",
    "Tympanoplasty_-_Ear_drum_hole_repair",
    "Zenker_s_diverticulum_minimally_invasive_repair",
]

# ---- m2cai16: 8 workflow phases (dataset README / annotation values) ----
M2CAI_PHASES = ["TrocarPlacement", "Preparation", "CalotTriangleDissection",
                "ClippingAndCutting", "GallbladderDissection", "GallbladderPackaging",
                "CleaningAndCoagulation", "GallbladderRetraction"]

# ---- CholecT50 phase captions fallback (label JSON usually provides them) ----
CHOLECT50_FALLBACK_PHASES = ["preparation", "carlot-triangle-dissection", "clipping-and-cutting",
                             "gallbladder-dissection", "gallbladder-packaging",
                             "cleaning-and-coagulation", "gallbladder-extraction"]

# ---- Cholec80 phases (7, dataset README order) ----
CHOLEC80_PHASES = ["Preparation", "CalotTriangleDissection", "ClippingCutting",
                   "GallbladderDissection", "GallbladderPackaging",
                   "CleaningCoagulation", "GallbladderRetraction"]

# ---- per-dataset video metadata -------------------------------------------------
# ENT: the filename IS the surgery name (YouTube titles). Normalized at runtime.
# m2cai16 / CholecT50: all cholecystectomy; ids are not human titles.
def ent_title(filename_stem):
    t = filename_stem.replace("_", " ").strip()
    return (t[0].upper() + t[1:]) if t else t

M2CAI_TITLE = lambda vid: f"m2cai16 workflow video {vid.split('_')[-1]}"
CHOLECT50_TITLE = lambda vid: f"CholecT50 {vid}"
CHOLEC80_TITLE = lambda vid: f"Cholec80 {vid}"

def video_meta_for(corpus, vid, extra=None):
    """Uniform per-video metadata: title + surgery_name (+ extras)."""
    if corpus == "ent-youtube":
        title, surgery = ent_title(vid), ent_title(vid)
    elif corpus == "m2cai16-workflow":
        title, surgery = M2CAI_TITLE(vid), "Cholecystectomy"
    elif corpus == "cholec80":
        title, surgery = CHOLEC80_TITLE(vid), "Cholecystectomy"
    else:  # cholect50
        title, surgery = CHOLECT50_TITLE(vid), "Cholecystectomy"
    meta = {"video_title": title, "surgery_name": surgery}
    if extra:
        meta.update(extra)
    return meta

def _du(path):
    try:
        v = shutil.disk_usage(path)
        return f"{v.used/1e9:.0f}/{v.total/1e9:.0f} GB"
    except Exception:
        return "n/a"

print("disk:", {"/kaggle/working": _du(WORK), "/kaggle/tmp": _du(TMP)})
print("SMOKE_TEST:", SMOKE_TEST, "| max videos/dataset:", MAX_VIDEOS_PER_DATASET)''')

# ----------------------------------------------------------------- 2 firebase + connectivity
code('import base64\n'
     'FIREBASE_STORE_SRC = base64.b64decode("' + FIREBASE_STORE_B64 + '").decode("utf-8")\n'
     'with open("/kaggle/working/firebase_store.py", "w", encoding="utf-8") as _f:\n'
     '    _f.write(FIREBASE_STORE_SRC)\n'
     "print('firebase_store.py staged:', len(FIREBASE_STORE_SRC), 'bytes')\n")

code(r'''# ============================================================
# Firestore connectivity smoke test (fail fast, BEFORE the long compute)
# Credentials: 1) Kaggle secret FIREBASE_SERVICE_ACCOUNT (full JSON)
#              2) env var, 3) serviceAccount.json in cwd,
#              4) attached dataset georgtawadrous/firebase-sa-surgivideorag
# ============================================================
import glob as _glob
_key_from_dataset = _glob.glob("/kaggle/input/firebase-sa-surgivideorag/**/serviceAccount*.json", recursive=True)
if _key_from_dataset and not os.environ.get("FIREBASE_SERVICE_ACCOUNT"):
    os.environ["FIREBASE_SERVICE_ACCOUNT"] = _key_from_dataset[0]  # firebase_store accepts a file path
    print("key staged from attached dataset:", _key_from_dataset[0])

%pip install -q google-cloud-firestore firebase-admin gdown boto3

import sys, time
sys.path.insert(0, "/kaggle/working")
import firebase_store as fstore

try:
    from google.cloud.firestore import Vector, DistanceMeasure
except ImportError:
    from google.cloud.firestore_v1.vector import Vector
    from google.cloud.firestore_v1.base_vector_query import DistanceMeasure

import numpy as np

db = fstore.get_db()
print("Firestore project:", db.project)

from google.api_core.exceptions import ResourceExhausted

# write / read / delete a probe doc -> credentials + network confirmed
try:
    probe = db.collection(COLL_RUNS).document("_probe-connectivity")
    probe.set({"ok": True, "source": SOURCE_TAG, "at": time.strftime("%Y-%m-%d %H:%M:%S")}, merge=True)
    assert probe.get().to_dict()["ok"] is True
    probe.delete()
    print("connectivity: OK (write/read/delete probe doc)")

    for coll in (COLL_EMBS, COLL_VIDEOS, COLL_RUNS):
        n = sum(1 for _ in db.collection(coll).limit(3000).stream())
        print(f"  {coll}: {n} docs (pre-run)")
except ResourceExhausted:
    raise SystemExit(
        "Firestore 429 QUOTA EXCEEDED: this project's free-plan daily read/write "
        "budget is spent (it resets ~midnight US Pacific). Nothing was uploaded or "
        "corrupted - just re-run tomorrow, or enable Blaze billing (our volume is "
        "a few thousand ops, pennies at most). The run is fully resumable.")''')

# ----------------------------------------------------------------- 3 repo + ckpt
code(r'''# ============================================================
# SurgMotion repo + checkpoint
# ============================================================
import os, glob
%cd /kaggle/working
if not os.path.isdir("SurgMotion"):
    !git clone -q https://github.com/CAIR-HKISI/SurgMotion.git
%cd /kaggle/working/SurgMotion
!pip install -q -e . 2>&1 | tail -1

CKPT = "/kaggle/working/SurgMotion/ckpts/SurgMotion-vitl.pt"
if not os.path.isfile(CKPT):
    found = glob.glob("/kaggle/input/**/SurgMotion-vitl.pt", recursive=True)
    if found:
        import shutil
        os.makedirs(os.path.dirname(CKPT), exist_ok=True)
        shutil.copy(found[0], CKPT)
    else:
        tok = None
        try:
            from kaggle_secrets import UserSecretsClient
            tok = UserSecretsClient().get_secret("HF_TOKEN") or None
        except Exception:
            pass
        from huggingface_hub import hf_hub_download
        os.makedirs(os.path.dirname(CKPT), exist_ok=True)
        last_err = None
        for attempt_token, label in ([(tok, "secret")] if tok else []) + [(None, "anonymous")]:
            try:
                print(f"trying HF download ({label}) ...", flush=True)
                CKPT = hf_hub_download(repo_id="CAIR-HKISI/SurgMotion", filename="SurgMotion-vitl.pt",
                                       token=tok, local_dir="/kaggle/working/SurgMotion/ckpts")
                break
            except Exception as e:
                last_err = e
                print(f"  {label} failed: {str(e)[:160]}")
        else:
            raise SystemExit(
                "SurgMotion-vitl.pt unavailable (repo appears gated now). Attach the HF_TOKEN "
                "secret, or upload the checkpoint as a Kaggle dataset and copy it to "
                "/kaggle/working/SurgMotion/ckpts/. Last error: " + str(last_err))
print("checkpoint:", CKPT, f"({os.path.getsize(CKPT)/1024**3:.2f} GB)")''')

# ----------------------------------------------------------------- 4 model
code(r'''# ============================================================
# SurgMotion ViT-L model (exact pipeline from the validated notebooks)
# ============================================================
import torch
from evals.foundation_phase_probing.modelcustom.vit_encoder_multiclip import init_module

%cd /kaggle/working/SurgMotion
device = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", device)

model = init_module(
    resolution=RES,
    frames_per_clip=N_FRAMES,
    checkpoint=CKPT,
    model_kwargs={
        "encoder": {
            "checkpoint_key": "encoder",
            "img_temporal_dim_size": None,
            "model_name": "vit_large",
            "patch_size": 16,
            "tubelet_size": 2,
            "uniform_power": True,
            "use_rope": True,
        }
    },
    wrapper_kwargs={"max_frames": 128, "use_pos_embed": False},
)
model = model.to(device)
model.eval()

IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1, 1)

with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.bfloat16):
    _out = model([[torch.randn(1, 3, N_FRAMES, RES, RES, device=device)]])
print("smoke test OK - raw output shape:", tuple(_out[0].shape))
assert _out[0].shape[-1] == EMB_DIM, f"model last dim {_out[0].shape[-1]} != {EMB_DIM}"
assert _out[0].numel() <= 8192 * EMB_DIM, f"unexpected token map size {_out[0].numel()}"
print("pooled embedding dim: 1024 (mean over token dims)")''')

# ----------------------------------------------------------------- 5 remote-zip tooling
code(r'''# ============================================================
# Remote-zip tooling: HTTP-range reads + streaming member extraction
# (never loads whole archives; one video on disk at a time)
# ============================================================
import io, os, re, struct, zipfile, zlib
import requests


class HttpFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range requests (HEAD + Range fallback)."""

    def __init__(self, url, session=None):
        self.url = url
        self._http = session or requests  # Drive needs its confirm-cookie session
        try:
            r = self._http.head(url, timeout=60, allow_redirects=True)
            r.raise_for_status()
            cl = r.headers.get("Content-Length")
        except Exception:
            cl = None
        if cl is None:
            rr = self._http.get(url, headers={"Range": "bytes=0-0"}, timeout=60, stream=True)
            cr = rr.headers.get("Content-Range", "")
            rr.close()
            m = re.match(r"bytes \d+-(\d+)/(\d+)", cr)
            if not m:
                raise RuntimeError(f"no length/range support for {url}")
            self.length = int(m.group(2))
        else:
            self.length = int(cl)
        self.pos = 0

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.length + offset if whence == 2 else self.pos + offset
        return self.pos

    def tell(self):
        return self.pos

    def readable(self):
        return True

    def read(self, n=-1):
        if n < 0:
            n = self.length - self.pos
        end = min(self.pos + n, self.length) - 1
        if end < self.pos:
            return b""
        r = self._http.get(self.url, headers={"Range": f"bytes={self.pos}-{end}"}, timeout=900)
        r.raise_for_status()
        data = r.content
        self.pos += len(data)
        return data

    def readinto(self, b):
        d = self.read(len(b))
        b[: len(d)] = d
        return len(d)


class RemoteZipMemo:
    """Zip central-directory cache: one ranged scan per URL per session."""

    def __init__(self):
        self._zf = {}

    def zf(self, url, session=None):
        if url not in self._zf:
            print(f"[remote-zip] central directory: {url.rsplit('/', 1)[-1]}", flush=True)
            try:
                self._zf[url] = zipfile.ZipFile(HttpFile(url, session=session))
            except zipfile.BadZipFile as e:
                raise RuntimeError(
                    "remote archive did not return a zip (for Drive this is usually "
                    "the 'too many users / quota exceeded' HTML page) - retry later; "
                    "nothing uploaded, safe to re-run") from e
        return self._zf[url]


RZ = RemoteZipMemo()


class ConcatPartsFile(io.RawIOBase):
    """Present split-zip parts (cholec80.zip.part01..N) as one seekable file.

    Lets zipfile list + extract members without concatenating/unpacking 75 GB.
    Keeps one part handle open; seeks across part boundaries.
    """

    def __init__(self, parts):
        import bisect
        self._bisect = bisect
        self.parts = sorted(parts)
        assert len(self.parts) > 1 or self.parts[0].endswith(".zip"), self.parts
        self.sizes = [os.path.getsize(p) for p in self.parts]
        offs, acc = [], 0
        for s in self.sizes:
            offs.append(acc)
            acc += s
        self.offs, self.length, self.pos = offs, acc, 0
        self._fh, self._fh_idx = None, None

    def _fh_for(self, i):
        if self._fh_idx != i:
            if self._fh is not None:
                self._fh.close()
            self._fh = open(self.parts[i], "rb")
            self._fh_idx = i
        return self._fh

    def seek(self, offset, whence=0):
        self.pos = offset if whence == 0 else self.length + offset if whence == 2 else self.pos + offset
        return self.pos

    def tell(self):
        return self.pos

    def readable(self):
        return True

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.length - self.pos
        out = bytearray()
        while n > 0 and self.pos < self.length:
            i = max(self._bisect.bisect_right(self.offs, self.pos) - 1, 0)
            f = self._fh_for(i)
            f.seek(self.pos - self.offs[i])
            chunk = f.read(min(n, self.offs[i] + self.sizes[i] - self.pos))
            if not chunk:
                break
            out += chunk
            self.pos += len(chunk)
            n -= len(chunk)
        return bytes(out)

    def readinto(self, b):
        d = self.read(len(b))
        b[: len(d)] = d
        return len(d)

    def close(self):
        try:
            if self._fh is not None:
                self._fh.close()
        finally:
            self._fh, self._fh_idx = None, None
            super().close()


_ZIP_LFH = struct.Struct("<IHHHHHIIIHH")


def extract_remote_member(remote_url, member_name, local_path, chunk=32 << 20,
                          session=None):
    """Stream ONE zip member out of a remote archive to local_path.

    Ranged-reads only the member's local header + payload (32 MB chunks,
    constant memory), then zlib-streams decompression for DEFLATED members.
    """
    zf = RZ.zf(remote_url, session=session)
    info = zf.getinfo(member_name)
    f = zf.fp
    f.seek(info.header_offset)
    lfh = f.read(_ZIP_LFH.size)
    sig, _ver, _flags, _comp, _t, _d, _crc, _cs, _us, nlen, elen = _ZIP_LFH.unpack(lfh)
    if sig != 0x04034B50:
        raise RuntimeError(f"bad local header for {member_name}")
    f.read(nlen + elen)
    data_start = info.header_offset + _ZIP_LFH.size + nlen + elen

    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    if info.compress_type == zipfile.ZIP_STORED:
        def gen():
            pos, remaining = data_start, info.compress_size
            while remaining > 0:
                n = min(chunk, remaining)
                f.seek(pos)
                buf = f.read(n)
                if not buf:
                    break
                pos += len(buf)
                remaining -= len(buf)
                yield buf
        with open(local_path, "wb") as out:
            for buf in gen():
                out.write(buf)
    else:  # DEFLATED: stream-decompress
        f.seek(data_start)
        d = zlib.decompressobj(-15)
        remaining = info.compress_size
        with open(local_path, "wb") as out:
            while remaining > 0:
                buf = f.read(min(chunk, remaining))
                if not buf:
                    break
                remaining -= len(buf)
                out.write(d.decompress(buf))
            out.write(d.flush())
    got = os.path.getsize(local_path)
    if got != info.file_size:
        raise RuntimeError(f"size mismatch {member_name}: {got} != {info.file_size}")
    return local_path


_DRIVE = {}  # file_id -> {"session": requests.Session, "url": resolved download URL}


def drive_download_url(file_id):
    """Resolve a big-file Google Drive download URL (confirm-token flow).

    Resolved ONCE per file per session and cached: every call used to mint a
    fresh uuid while dropping the confirm cookies, so ranged reads landed on
    HTML warning pages (-> BadZipFile). The persistent session keeps cookies
    so all Range GETs hit the real file.
    """
    ent = _DRIVE.setdefault(file_id, {"session": requests.Session()})
    if ent.get("url") is None:
        s = ent["session"]
        r1 = s.get(f"https://drive.google.com/uc?export=download&id={file_id}", timeout=60)
        r1.raise_for_status()
        if "too many users" in r1.text.lower():
            raise RuntimeError("Google Drive quota exceeded for this file "
                               "('too many users have viewed or downloaded') - "
                               "retry later; nothing uploaded, safe to re-run")
        m = re.search(r'name="confirm" value="([^"]+)"', r1.text)
        m2 = re.search(r'name="uuid" value="([^"]+)"', r1.text)
        dl = f"https://drive.usercontent.google.com/download?id={file_id}&export=download&confirm={m.group(1) if m else 't'}"
        if m2:
            dl += f"&uuid={m2.group(1)}"
        ent["url"] = dl
    return ent["url"]


def drive_http_session(file_id):
    """Persistent session holding the Drive confirm cookies for ranged reads."""
    return _DRIVE.setdefault(file_id, {"session": requests.Session()})["session"]


def normalize_name(s):
    s = re.sub(r"^\d+[ .\-_]*", "", str(s).strip())
    s = re.sub(r"\s*\(.*?\)\s*", "", s)
    s = re.sub(r"\s*[\[\{].*?[\]\}]\s*", "", s)
    s = re.sub(r"[\\/:*?\"<>|]+", "_", s)
    s = re.sub(r"[_\s]+", "_", s).strip("_")
    return s or "video"


print("remote-zip tooling ready")''')

# ----------------------------------------------------------------- 6 preprocessing
code(r'''# ============================================================
# Preprocessing: 64-frame windows -> SurgMotion embeddings + phase metadata
# ============================================================
import json, math, time
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from collections import Counter


# ---------------- frame sampling + normalization ----------------
def sample_window_frames(cap, s0, s1, want=N_FRAMES, min_frames=8):
    """Decode [s0,s1)s from an open cv2 capture, keeping only `want` evenly
    spaced frames (grab/retrieve -> memory stays tiny even at 25 fps)."""
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not fps or not total:
        return None
    start_f, end_f = int(s0 * fps), min(int(s1 * fps), total)
    span = end_f - start_f
    if span < min_frames:
        return None
    keep = {int(round(x)) for x in np.linspace(start_f, end_f - 1, min(want, span))}
    cap.set(cv2.CAP_PROP_POS_FRAMES, start_f)
    out, i = [], start_f
    while i < end_f:
        if not cap.grab():
            break
        if i in keep:
            ok, fr = cap.retrieve()
            if ok:
                out.append(fr)
        i += 1
    return np.stack(out) if len(out) >= min_frames else None


def frames_to_input(frames_bgr):
    """(n,H,W,3) uint8 BGR -> (1,3,64,256,256) ImageNet-normalized float tensor."""
    n = frames_bgr.shape[0]
    idx = torch.linspace(0, n - 1, N_FRAMES).round().long().clamp_(0, n - 1)
    x = torch.from_numpy(frames_bgr[idx.numpy()])
    x = x.flip(-1).contiguous()                            # BGR -> RGB (torch tensors reject negative strides)
    x = x.permute(0, 3, 1, 2).float().div_(255.0)          # (n,3,H,W)
    x = F.interpolate(x, size=(RES, RES), mode="bilinear", align_corners=False, antialias=True)
    x = x.permute(1, 0, 2, 3).unsqueeze(0)                 # (1,3,n,H,W)
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return x


def surgmotion_embed_clip(frames_bgr):
    """(n,H,W,3) uint8 BGR -> (1024,) float32 L2-normalized embedding."""
    x = frames_to_input(frames_bgr).to(device)
    with torch.no_grad(), torch.autocast(device_type=device, dtype=torch.bfloat16):
        out = model([[x]])
    t = out[0].float()  # (1, T_tokens, 1024) token map: mean-pool, never ravel
    emb = t.reshape(-1, t.shape[-1]).mean(dim=0)  # -> (1024,)
    assert emb.numel() == EMB_DIM, f"embed dim {emb.numel()} != {EMB_DIM}"
    emb = emb.cpu().numpy().astype(np.float32)
    n = float(np.linalg.norm(emb)) or 1.0
    return (emb / n).astype(np.float32)


# ---------------- phase helpers ----------------
def parse_m2cai_phases(zf, txt_name):
    """m2cai16 annotation txt: 'Frame<TAB>Phase' rows -> ({frame: phase_name}, n)."""
    with zf.open(txt_name) as fh:
        rows = fh.read().decode("utf-8", "replace").strip().splitlines()
    out = {}
    for ln in rows[1:]:
        parts = ln.split()
        if len(parts) >= 2:
            try:
                out[int(parts[0])] = parts[1].strip()
            except ValueError:
                continue
    return out, len(out)


def majority_phase_m2cai(phase_map, f0, f1):
    labels = [phase_map[f] for f in range(f0, min(f1, len(phase_map))) if f in phase_map]
    if not labels:
        return None, None
    top, _ = Counter(labels).most_common(1)[0]
    pid = M2CAI_PHASES.index(top) if top in M2CAI_PHASES else None
    return pid, top


def cholect50_phase_map(label_json):
    """CholecT50 label JSON -> ({frame: phase_id}, {phase_id: name}, fps)."""
    cats = label_json.get("categories", {}).get("phase", {})
    names = {int(k): v for k, v in cats.items()} or dict(enumerate(CHOLECT50_FALLBACK_PHASES))
    fmap = {}
    for fr, rows in label_json.get("annotations", {}).items():
        if rows:
            fmap[int(fr)] = int(rows[-1][-1])   # last column = phase id (verified)
    return fmap, names, int(label_json.get("fps", 1))


def majority_phase_cholect(fmap, f0, f1):
    ids = [fmap[f] for f in range(f0, min(f1, len(fmap))) if f in fmap]
    if not ids:
        return None, None
    pid, _ = Counter(ids).most_common(1)[0]
    return pid, pid


def parse_cholec80_phases(zf, txt_name):
    """Cholec80 phase txt (adaptive): 'frame phase' rows | single int per line
    (frame-ordered) | phase names. Returns ({frame: phase_name}, n)."""
    with zf.open(txt_name) as fh:
        content = fh.read().decode("utf-8", "replace").strip().splitlines()
    data = [ln.strip() for ln in content if ln.strip() and re.search(r"\d", ln.strip())]
    out = {}
    if data and len(re.findall(r"-?\d+", data[0])) >= 2:
        for ln in data:  # 'frame phase [name...]' rows
            nums = re.findall(r"-?\d+", ln)
            a, b = int(nums[0]), int(nums[1])
            rest = re.sub(r"^-?\d+\s+-?\d+\s*", "", ln).strip()
            if rest and re.search(r"[A-Za-z]", rest):
                out[a] = rest.split()[0]
            else:
                out[a] = b
    else:
        for f, ln in enumerate(data):  # one label per line, frame-ordered
            nums = re.findall(r"-?\d+", ln)
            words = re.findall(r"[A-Za-z][A-Za-z_ ]*", ln)
            if nums and not words:
                out[f] = int(nums[0])
            elif words:
                out[f] = words[-1].strip()
    norm = {}
    for f, p in out.items():
        if isinstance(p, int) and 0 <= p < len(CHOLEC80_PHASES):
            norm[f] = CHOLEC80_PHASES[p]
        else:
            norm[f] = str(p)
    return norm, len(norm)


def majority_phase_cholec80(phase_map, f0, f1):
    labels = [phase_map[f] for f in range(f0, f1) if f in phase_map]
    if not labels:
        return None, None
    top, _ = Counter(labels).most_common(1)[0]
    pid = CHOLEC80_PHASES.index(top) if top in CHOLEC80_PHASES else None
    return pid, top


def phase_caption(pid, pname):
    if pname is None:
        return None, None
    return pid, f"surgical phase {pname}"


# ---------------- windowing ----------------
def windows_for(duration_s, step=WINDOW_S, min_tail=8.0):
    # Floor division drops a short tail (e.g. 128-180s of a 3-min video).
    # Keep a partial final window when >= min_tail (matches the 8-frame
    # minimum in sample_window_frames / the cholect50 png path).
    n = max(1, int(duration_s // step))
    wins = [(i * step, i * step + step) for i in range(n)]
    if duration_s - n * step >= min_tail:
        wins.append((n * step, float(duration_s)))
    return wins


# ---------------- plan builders ----------------
def plan_ent(max_videos=None):
    """ent.zip (37 mp4s, title = surgery name). Member list resolution order:
    1) already-downloaded local zip, 2) ranged central-directory scan,
    3) verified fallback stem list (== surgmotion_ent_embs.npz videos)."""
    stems, source = None, None
    local = os.path.join(TMP, "ent.zip")
    if os.path.isfile(local) and os.path.getsize(local) > 1_000_000_000:
        with zipfile.ZipFile(local) as zf:
            stems = sorted(os.path.splitext(os.path.basename(i.filename))[0]
                           for i in zf.infolist()
                           if i.filename.lower().endswith(".mp4") and not i.filename.endswith(".part"))
        source = "local zip"
    if stems is None:
        try:
            durl = drive_download_url(ENT_DRIVE_ID)
            zf = RZ.zf(durl, session=drive_http_session(ENT_DRIVE_ID))
            stems = sorted(os.path.splitext(os.path.basename(i.filename))[0]
                           for i in zf.infolist()
                           if i.filename.lower().endswith(".mp4") and not i.filename.endswith(".part"))
            source = "remote central directory"
        except Exception as e:
            print(f"[ENT] central-directory scan unavailable ({type(e).__name__}); using verified fallback list")
    if stems is None or not stems:
        stems, source = ENT_FALLBACK_STEMS, "fallback list"
    if source == "remote central directory" and len(stems) < 10:
        # Drive ranged listing truncated / quota page parsed as zip:
        # fall back to the verified 37-video list instead of silently embedding 1 video.
        print(f"[ENT] WARNING: remote scan returned only {len(stems)} mp4s, using fallback list (37)")
        stems, source = ENT_FALLBACK_STEMS, "fallback list"
    full_n = len(stems)
    if max_videos:
        stems = stems[:max_videos]
    print(f"[ENT] member list from {source}: {full_n} videos (processing {len(stems)})")
    plan = {"corpus": "ent-youtube", "kind": "mp4",
            "specialty": "ent", "videos": [], "_zip_url": "drive",
            "_drive_id": ENT_DRIVE_ID}
    for stem in stems:
        vid = normalize_name(stem)
        plan["videos"].append({"video_id": vid, "member": f"YouTube/{stem}.mp4",
                               "title": ent_title(stem), "surgery_name": ent_title(stem)})
    return plan


def plan_m2cai(max_videos=None):
    """m2cai16-workflow.zip from S3: 41 mp4s + phase txts (25 fps). Public."""
    zf = RZ.zf(M2CAI_URL)
    vids = []
    for split, prefix in (("train", "train_dataset/workflow_video_"),
                          ("test", "test_dataset/test_workflow_video_")):
        for i in zf.infolist():
            if i.filename.startswith(prefix) and i.filename.endswith(".mp4"):
                stem = os.path.splitext(os.path.basename(i.filename))[0]
                vids.append({"video_id": stem, "member": i.filename,
                             "txt_member": i.filename.replace(".mp4", ".txt"),
                             "split": split, "fps": 25})
    vids.sort(key=lambda v: (v["split"], v["video_id"]))
    if max_videos:
        vids = vids[:max_videos]
    return {"corpus": "m2cai16-workflow", "kind": "mp4", "url": M2CAI_URL,
            "specialty": "laparoscopy", "videos": vids, "_zip_url": M2CAI_URL}


def plan_cholect50(max_videos=None):
    """CholecT50.zip from S3: 50 videos as 1-fps PNG dirs + label JSONs."""
    zf = RZ.zf(CHOLECT50_URL)
    vids = {}
    for i in zf.infolist():
        m = re.match(r"CholecT50/videos/(VID\d+)/(\d{6})\.png$", i.filename)
        if m:
            vids.setdefault(m.group(1), []).append((int(m.group(2)), i.filename))
    have_labels = {i.filename for i in zf.infolist()
                   if re.match(r"CholecT50/labels/VID\d+\.json$", i.filename)}
    plan_v = []
    for vid in sorted(vids):
        plan_v.append({"video_id": vid, "frames": sorted(vids[vid]),
                       "label_member": f"CholecT50/labels/{vid}.json",
                       "label_available": f"CholecT50/labels/{vid}.json" in have_labels,
                       "fps": 1})
    if max_videos:
        plan_v = plan_v[:max_videos]
    return {"corpus": "cholect50", "kind": "png", "url": CHOLECT50_URL,
            "specialty": "laparoscopy", "videos": plan_v, "_zip_url": CHOLECT50_URL}


def plan_cholec80(max_videos=None):
    """cholec80 from the attached Kaggle dataset (mohaddesehkz/cholec80):
    split zip cholec80.zip.part01..N read via ConcatPartsFile (no unpack of
    75 GB). 80 mp4s at 25 fps + phase annotation txts matched by video number.
    Split label follows the conventional 01-40 train / 41-80 test split."""
    import glob as _glob
    cands = _glob.glob("/kaggle/input/**/cholec80.zip.part01", recursive=True) + \
        _glob.glob("/kaggle/input/**/cholec80.zip", recursive=True)
    assert cands, "Attach the cholec80 dataset (Add Data -> mohaddesehkz/cholec80)."
    base = sorted(cands)[0]
    if base.endswith(".part01"):
        prefix = base[: -len(".part01")]
        parts = sorted(_glob.glob(prefix + ".part*"))
        assert len(parts) >= 2, f"split zip incomplete: {len(parts)} parts"
        print(f"[CHOLEC80] split zip: {len(parts)} parts "
              f"({sum(os.path.getsize(p) for p in parts) / 1e9:.1f} GB, unpacked on the fly)")
    else:
        parts = [base]
        print(f"[CHOLEC80] single zip: {os.path.getsize(base) / 1e9:.1f} GB")
    zf = zipfile.ZipFile(ConcatPartsFile(parts))
    mp4s = [i.filename for i in zf.infolist()
            if i.filename.lower().endswith(".mp4") and "__MACOSX" not in i.filename]
    phs = [i.filename for i in zf.infolist()
           if "phase" in i.filename.lower() and i.filename.lower().endswith(".txt")
           and "__MACOSX" not in i.filename]
    zf.close()
    print(f"[CHOLEC80] archive members: {len(mp4s)} mp4s, {len(phs)} phase txts")

    def _num(s):
        m = re.search(r"(\d+)", os.path.splitext(os.path.basename(s))[0])
        return int(m.group(1)) if m else None

    txt_by_num = {}
    for t in phs:
        n = _num(t)
        if n is not None:
            txt_by_num.setdefault(n, t)
    vids = []
    for m in sorted(mp4s, key=lambda m: (_num(m) is None, _num(m) or 0, m)):
        n = _num(m)
        stem = os.path.splitext(os.path.basename(m))[0]
        vids.append({"video_id": stem, "member": m,
                     "txt_member": txt_by_num.get(n),
                     "split": "train" if (n is not None and n <= 40) else "test",
                     "fps": 25})
    missing = sum(1 for v in vids if v["txt_member"] is None)
    if missing:
        print(f"[CHOLEC80] WARNING: {missing}/{len(vids)} videos without a phase txt "
              f"(those windows get generic captions)")
    if max_videos:
        vids = vids[:max_videos]
    return {"corpus": "cholec80", "kind": "mp4",
            "specialty": "laparoscopy", "videos": vids, "_parts": parts}


print("preprocessing ready")''')

# ----------------------------------------------------------------- 7 embedding + upload engine
code(r'''# ============================================================
# Embedding + upload engine (shared by all three datasets)
# ============================================================
def _zipfile_for(plan):
    if plan.get("_local_zip"):
        return zipfile.ZipFile(plan["_local_zip"])
    return RZ.zf(plan["url"])


def ensure_ent_zip_local():
    """ent.zip -> local file via gdown (resumable). The confirm-token ranged
    flow is flaky, so for reliable member extraction we prefer the local copy."""
    local = os.path.join(TMP, "ent.zip")
    os.makedirs(os.path.dirname(local), exist_ok=True)
    if os.path.isfile(local) and os.path.getsize(local) > 4_000_000_000:
        return local
    import gdown
    print("[ENT] downloading ent.zip via gdown (~4.98 GB) ...", flush=True)
    gdown.download(id=ENT_DRIVE_ID, output=local, quiet=False, resume=True)
    if not os.path.isfile(local) or os.path.getsize(local) < 1_000_000_000:
        raise RuntimeError("gdown failed to fetch ent.zip - re-run this cell")
    return local


def extract_member(plan, member_name, local_path):
    """Extract one zip member to local_path (local zip or ranged remote zip)."""
    if plan.get("_local_zip"):
        import shutil as _sh
        with zipfile.ZipFile(plan["_local_zip"]) as zf, \
                zf.open(member_name) as srcf, open(local_path, "wb") as out:
            _sh.copyfileobj(srcf, out, length=32 << 20)
        return local_path
    if plan.get("_parts"):  # attached split zip (cholec80): concat on the fly
        import shutil as _sh
        with zipfile.ZipFile(ConcatPartsFile(plan["_parts"])) as zf, \
                zf.open(member_name) as srcf, open(local_path, "wb") as out:
            _sh.copyfileobj(srcf, out, length=32 << 20)
        return local_path
    if plan["_zip_url"] == "drive":
        fid = plan.get("_drive_id", ENT_DRIVE_ID)
        return extract_remote_member(drive_download_url(fid), member_name,
                                     local_path,
                                     session=drive_http_session(fid))
    return extract_remote_member(plan["_zip_url"], member_name, local_path)


def existing_clip_ids(corpus):
    """Resumability: clip ids already in Firestore for source+corpus."""
    from google.cloud.firestore_v1.base_query import FieldFilter
    ids = set()
    for doc in db.collection(COLL_EMBS) \
            .where(filter=FieldFilter("source", "==", SOURCE_TAG)) \
            .where(filter=FieldFilter("corpus", "==", corpus)) \
            .select("clip_id").stream():
        ids.add(doc.id)
    return ids


_R2 = {"client": None, "tried": False}


def _r2_client():
    """boto3 S3 client for R2. Creds: Kaggle secret R2_S3 (JSON
    {account, key, secret}) or env R2_ACCOUNT_ID / AWS keys."""
    import json as _json
    raw = None
    try:
        from kaggle_secrets import UserSecretsClient
        raw = UserSecretsClient().get_secret("R2_S3") or None
    except Exception:
        raw = None
    cfg = _json.loads(raw) if raw else {}
    account = cfg.get("account") or os.environ.get("R2_ACCOUNT_ID")
    key = cfg.get("key") or os.environ.get("AWS_ACCESS_KEY_ID")
    secret = cfg.get("secret") or os.environ.get("AWS_SECRET_ACCESS_KEY")
    if not all([account, key, secret]):
        return None
    import boto3
    from botocore.config import Config
    return boto3.client("s3", endpoint_url=f"https://{account}.r2.cloudflarestorage.com",
                        aws_access_key_id=key, aws_secret_access_key=secret,
                        region_name="auto", config=Config(signature_version="s3v4"))


def r2():
    if not _R2["tried"]:
        _R2["tried"] = True
        try:
            _R2["client"] = _r2_client()
            print("[THUMB] R2 client ready" if _R2["client"] else
                  "[THUMB] no R2 creds (secret R2_S3 / env) - embeddings continue without thumbs")
        except Exception as e:
            print(f"[THUMB] R2 unavailable ({type(e).__name__}) - embeddings continue without thumbs")
    return _R2["client"]


def thumb_key_for(cid):
    import re as _re
    return f"{THUMB_PREFIX}/{_re.sub(r'[^A-Za-z0-9._-]+', '_', cid)}.jpg"


def filmstrip(frames_bgr, tiles=4, tile=160):
    """Contact sheet of the EXACT decoded rows fed toward SurgMotion
    (up to 16 evenly spaced of the sampled frames, BGR kept for cv2 JPEG)."""
    import numpy as _np
    n = int(frames_bgr.shape[0])
    k = min(tiles * tiles, n)
    idx = _np.linspace(0, n - 1, k).round().astype(int)
    cells = [cv2.resize(frames_bgr[int(j)], (tile, tile),
                        interpolation=cv2.INTER_AREA) for j in idx]
    while len(cells) < tiles * tiles:
        cells.append(_np.zeros_like(cells[0]))
    return cv2.vconcat([cv2.hconcat(cells[r * tiles:(r + 1) * tiles])
                        for r in range(tiles)])


def upload_evidence(cid, frames_bgr):
    """Exact-RAG-frames filmstrip -> R2. Returns public URL or None."""
    if not SAVE_THUMBS:
        return None, None
    s3 = r2()
    if s3 is None:
        return None, None
    sheet = filmstrip(frames_bgr)
    ok, buf = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, THUMB_Q])
    if not ok:
        return None, None
    key = thumb_key_for(cid)
    s3.put_object(Bucket="surgvideorag", Key=key, Body=buf.tobytes(),
                  ContentType="image/jpeg", CacheControl="public, max-age=31536000")
    return f"{R2_PUBLIC}/{key}", int(frames_bgr.shape[0])


def attach_vector_fields(rows, collection=COLL_EMBS):
    """Second pass: add the native `embedding` Vector field (find_nearest kNN)."""
    from firebase_admin import firestore as fsmod
    n, batch, bn = 0, db.batch(), 0
    for cid, vec, _meta in rows:
        v = Vector([float(x) for x in np.asarray(vec, dtype=np.float32).ravel()])
        batch.set(db.collection(collection).document(fstore.doc_id(cid)),
                  {"embedding": v, "vector_attached_at": fsmod.SERVER_TIMESTAMP}, merge=True)
        n += 1; bn += 1
        if bn >= 400:
            batch.commit(); batch, bn = db.batch(), 0
    if bn:
        batch.commit()
    return n


def upsert_video_doc(video_id, *, corpus, specialty, n_clips, duration_s=None,
                     split=None, video_embedding=None, extra=None):
    """embedding_videos/{video_id}: title, surgery_name, counts, mean embedding."""
    from firebase_admin import firestore as fsmod
    meta = video_meta_for(corpus, video_id, extra)
    doc = {
        "video_id": video_id, "corpus": corpus, "specialty": specialty,
        "clip_count": int(n_clips), "source": SOURCE_TAG, "embedding_model": MODEL_TAG,
        "video_title": meta["video_title"], "surgery_name": meta["surgery_name"],
        "uploaded_at": fsmod.SERVER_TIMESTAMP,
    }
    if duration_s is not None:
        doc["duration_s"] = round(float(duration_s), 2)
    if split:
        doc["split"] = split
    if extra:
        doc.update({k: v for k, v in extra.items() if k not in doc})
    if video_embedding is not None:
        doc["embedding"] = Vector([float(x) for x in np.asarray(video_embedding, dtype=np.float32).ravel()])
        doc["dim"] = int(len(video_embedding))
    db.collection(COLL_VIDEOS).document(fstore.doc_id(video_id)).set(doc, merge=True)


def write_video_docs(plan, new_rows, done_ids):
    """One embedding_videos doc per video. clip_count = existing (done_ids) + new."""
    new_by_vid, new_vecs = Counter(), {}
    for cid, vec, meta in new_rows:
        vid = meta.get("video_id") or cid.rsplit(":", 1)[0]
        new_by_vid[vid] += 1
        new_vecs.setdefault(vid, []).append(vec)
    vmeta = {v["video_id"]: v for v in plan["videos"]}
    n_docs = 0
    for vid in sorted(set(new_by_vid) | {c.rsplit(":", 1)[0] for c in done_ids}):
        existing_n = sum(1 for c in done_ids if c.rsplit(":", 1)[0] == vid)
        vm = vmeta.get(vid, {})
        mean = None
        if new_vecs.get(vid):
            mean = np.mean(np.stack([np.asarray(v, dtype=np.float32) for v in new_vecs[vid]]), axis=0)
            mean = mean / (float(np.linalg.norm(mean)) or 1.0)
        upsert_video_doc(
            vid, corpus=plan["corpus"], specialty=plan["specialty"],
            n_clips=existing_n + new_by_vid.get(vid, 0),
            duration_s=vm.get("duration_s"), split=vm.get("split"),
            video_embedding=mean,
        )
        n_docs += 1
    return n_docs


def process_dataset(plan, *, tag, max_videos=None, upload=True):
    """Extract -> embed -> upload, one video at a time. Resumable per clip."""
    t0 = time.time()
    done = existing_clip_ids(plan["corpus"]) if upload else set()
    videos = plan["videos"][:max_videos] if max_videos else plan["videos"]
    print(f"[{tag}] {len(videos)} videos | {len(done)} clips already in Firestore (skipped)")

    zf = _zipfile_for(plan) if plan["kind"] == "png" else None
    all_rows = []
    tmp_dir = os.path.join(TMP, "videos")
    os.makedirs(tmp_dir, exist_ok=True)

    for vi, v in enumerate(videos, 1):
        vid, t_v = v["video_id"], time.time()
        local_mp4 = None
        cap = None
        from_input = False  # attached-dataset files are read in place, never deleted
        try:
            # ---- open the video (transient local file for mp4 corpora)
            if plan["kind"] == "mp4":
                if plan.get("_mp4_dir_map"):
                    stem0 = next((s for s in plan["_mp4_dir_map"]
                                  if normalize_name(s) == vid), None)
                    if stem0 is None:
                        raise RuntimeError(f"{vid} not in attached dataset")
                    local_mp4 = plan["_mp4_dir_map"][stem0]
                    from_input = True
                else:
                    local_mp4 = os.path.join(tmp_dir, vid + ".mp4")
                    if not os.path.isfile(local_mp4):
                        extract_member(plan, v["member"], local_mp4)
                cap = cv2.VideoCapture(local_mp4)
                if not cap.isOpened():
                    raise RuntimeError(f"cv2 cannot open {local_mp4}")
                fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
                total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                duration = total / fps if fps and total else 0.0
                v["fps"], v["duration_s"] = fps, duration
            else:  # cholect50
                with zf.open(v["label_member"]) as fh:
                    label_json = json.loads(fh.read())
                fmap, pnames, fps = cholect50_phase_map(label_json)
                v["fps"] = fps
                v["duration_s"] = duration = float(len(v["frames"]))

            wins = windows_for(duration)

            # ---- embed each 64 s window
            rows_v = []
            n_backfill = 0
            for w_i, (s0, s1) in enumerate(wins):
                cid = f"{vid}:clip{w_i}[{int(s0)}-{int(s1)})"
                skip_embed = cid in done
                if skip_embed and not BACKFILL_THUMBS:
                    continue
                if plan["kind"] == "mp4":
                    frames = sample_window_frames(cap, s0, s1)
                else:
                    sel = [name for idx, name in v["frames"] if s0 <= idx < s1]
                    if not sel:
                        continue
                    imgs = []
                    for name in sel:
                        a = np.frombuffer(zf.open(name).read(), np.uint8)
                        img = cv2.imdecode(a, cv2.IMREAD_COLOR)
                        if img is not None:
                            imgs.append(img)
                    frames = np.stack(imgs) if len(imgs) >= 8 else None
                if frames is None:
                    continue
                if skip_embed:
                    # evidence backfill only: no GPU forward pass, just merge filmstrip URL
                    try:
                        tu, _n = upload_evidence(cid, frames)
                        if tu:
                            db.collection(COLL_EMBS).document(fstore.doc_id(cid)).set(
                                {"thumb_url": tu, "evidence_n_frames": _n}, merge=True)
                            n_backfill += 1
                    except Exception:
                        pass
                    continue
                emb = surgmotion_embed_clip(frames)

                if plan["corpus"] == "m2cai16-workflow":
                    pid, pname = majority_phase_m2cai(v["phase_map"], int(s0 * v["fps"]), int(s1 * v["fps"]))
                elif plan["corpus"] == "cholect50":
                    pid, pname = majority_phase_cholect(fmap, int(s0), int(s1))
                    pname = pnames.get(pname)
                elif plan["corpus"] == "cholec80" and v.get("phase_map"):
                    pid, pname = majority_phase_cholec80(v["phase_map"], int(s0 * v["fps"]), int(s1 * v["fps"]))
                else:
                    pid, pname = None, None
                pid, cap_txt = phase_caption(pid, pname)

                meta = {"video_id": vid, "start_s": float(s0), "end_s": float(s1),
                        "caption": cap_txt or plan["corpus"] + " video segment", "window": w_i}
                if pid is not None:
                    meta["phase"] = pid
                if v.get("split"):
                    meta["split"] = v["split"]
                try:
                    tu, _n = upload_evidence(cid, frames)
                    if tu:
                        meta["thumb_url"] = tu
                        meta["evidence_n_frames"] = _n
                except Exception:
                    pass
                rows_v.append((cid, emb, meta))

            # ---- upload this video's clips (per-video checkpoint)
            if upload and rows_v:
                n = fstore.upload_embeddings(rows_v, source=SOURCE_TAG, model=MODEL_TAG,
                                             corpus=plan["corpus"], verbose=False)
                nv = attach_vector_fields(rows_v)
                print(f"[{tag}] ({vi}/{len(videos)}) {vid}: {n} clips +{nv} vectors "
                      f"+{n_backfill} thumb backfills ({time.time()-t_v:.0f}s)", flush=True)
            elif rows_v:
                print(f"[{tag}] ({vi}/{len(videos)}) {vid}: {len(rows_v)} windows (upload off)")
            else:
                print(f"[{tag}] ({vi}/{len(videos)}) {vid}: nothing new (all clips already stored, "
                      f"+{n_backfill} evidence backfills)")
            all_rows.extend(rows_v)
        except Exception as e:
            # fault isolation: one broken video must not kill the run
            print(f"[{tag}] ({vi}/{len(videos)}) {vid}: FAILED - {type(e).__name__}: {str(e)[:180]}", flush=True)
        finally:
            if cap is not None:
                cap.release()
            if local_mp4 and not from_input and os.path.isfile(local_mp4):
                os.remove(local_mp4)   # transient: one video on disk at a time

    if upload and (all_rows or done):
        n_docs = write_video_docs(plan, all_rows, done)
        print(f"[{tag}] embedding_videos: {n_docs} docs upserted")
    print(f"[{tag}] DONE: {len(all_rows)} new clip embeddings in {time.time()-t0:.0f}s")
    return all_rows


print("engine ready")''')

# ----------------------------------------------------------------- 8 index status
code(r'''# ============================================================
# Vector index status for `embeddings` (deployed via firestore.indexes.json)
# ============================================================
try:
    from google.cloud.firestore_admin_v1 import FirestoreAdminClient
    from google.cloud.firestore_admin_v1.types import Index as AdminIndex
    # Explicit service-account creds: ADC has no GCE metadata server on Kaggle
    # and fails with noisy metadata.google.internal tracebacks.
    admin = FirestoreAdminClient(credentials=fstore.admin_credentials())
    parent = f"projects/{db.project}/databases/(default)/collectionGroups/{COLL_EMBS}"
    found = False
    for idx in admin.list_indexes(request={"parent": parent}):
        f = idx.fields[-1] if idx.fields else None
        if f and f.field_path == "embedding" and f.vector_config:
            found = True
            print(f"embeddings vector index: dim={f.vector_config.dimension} state={AdminIndex.State(idx.state).name}")
    if not found:
        print("no vector index on `embeddings` yet - deploy firestore.indexes.json:")
        print("  firebase deploy --only firestore:indexes --project surgivideorag")
        print("(b64 vectors + metadata upload fine regardless; kNN needs the index READY)")
except Exception as e:
    print("index check skipped:", type(e).__name__, str(e)[:150])''')

# ----------------------------------------------------------------- 9 ENT
code(r'''# ============================================================
# DATASET 1/3: ENT videos (ent.zip, 37 mp4s, title = surgery)
# ============================================================
plan_e = plan_ent(max_videos=MAX_VIDEOS_PER_DATASET)
# Quota-proof path first: ent.zip or loose ENT mp4s attached as a Kaggle
# dataset bypass Drive entirely (Drive blocks ent.zip with 'too many users').
_ds_zip = [p for p in glob.glob("/kaggle/input/**/ent.zip", recursive=True)
           if os.path.isfile(p) and os.path.getsize(p) > 1_000_000_000]
_ds_mp4 = {}
for _p in glob.glob("/kaggle/input/**/*.mp4", recursive=True):
    _ds_mp4.setdefault(os.path.splitext(os.path.basename(_p))[0], _p)
_mp_map = {}
for _stem in ENT_FALLBACK_STEMS:
    for _cand in (_stem, normalize_name(_stem)):
        if _cand in _ds_mp4:
            _mp_map[_stem] = _ds_mp4[_cand]
            break
if _ds_zip:
    plan_e["_local_zip"] = _ds_zip[0]
    print("[ENT] using attached ent.zip (Drive bypassed):", _ds_zip[0])
elif _mp_map:
    _order = list(_mp_map)[:MAX_VIDEOS_PER_DATASET] if MAX_VIDEOS_PER_DATASET else list(_mp_map)
    plan_e["_mp4_dir_map"] = {s: _mp_map[s] for s in _order}
    plan_e["videos"] = [{"video_id": normalize_name(s), "member": None,
                         "title": ent_title(s), "surgery_name": ent_title(s)}
                        for s in _order]
    print(f"[ENT] using {len(plan_e['videos'])} attached mp4s (Drive bypassed)")
else:
    print("[ENT] no attached dataset; using Drive")
    # local copy once (gdown, resumable); falls back to ranged Drive reads if it fails
    try:
        plan_e["_local_zip"] = ensure_ent_zip_local()
        print("[ENT] local zip ready:", plan_e["_local_zip"])
    except Exception as _e:
        print(f"[ENT] gdown unavailable ({type(_e).__name__}: {str(_e)[:120]}) - using ranged Drive reads")
print(f"ENT plan: {len(plan_e['videos'])} videos")
for v in plan_e["videos"]:
    print("  -", v["video_id"], "|", v["title"])

rows_ent = process_dataset(plan_e, tag="ENT")
print("ENT clip rows this run:", len(rows_ent))''')

# ----------------------------------------------------------------- 10 m2cai16
code(r'''# ============================================================
# DATASET 2/3: m2cai16-workflow (S3 zip, 41 cholecystectomy mp4s + phases)
# ============================================================
plan_m = plan_m2cai(max_videos=MAX_VIDEOS_PER_DATASET)
print(f"m2cai16 plan: {len(plan_m['videos'])} videos")
# pre-parse phase maps once per video (cheap, from the remote zip)
_zfm = RZ.zf(plan_m["url"])
for v in plan_m["videos"]:
    v["phase_map"], _n = parse_m2cai_phases(_zfm, v["txt_member"])
    print("  -", v["video_id"], f"({v['split']}, {len(v['phase_map'])} annotated frames)")

rows_m2 = process_dataset(plan_m, tag="M2CAI16")
print("m2cai16 clip rows this run:", len(rows_m2))''')

# ----------------------------------------------------------------- 11 CholecT50
code(r'''# ============================================================
# DATASET 3/3: CholecT50 (S3 zip, 50 cholecystectomy videos as 1-fps PNGs)
# ============================================================
plan_t = plan_cholect50(max_videos=MAX_VIDEOS_PER_DATASET)
print(f"CholecT50 plan: {len(plan_t['videos'])} videos")
for v in plan_t["videos"]:
    print("  -", v["video_id"], f"({len(v['frames'])} frames, labels={v['label_available']})")

rows_t50 = process_dataset(plan_t, tag="CHOLECT50")
print("CholecT50 clip rows this run:", len(rows_t50))''')

# ----------------------------------------------------------------- 12 cholec80
code(r'''# ============================================================
# DATASET 4/4: cholec80 (attached split zip, 80 mp4s @25fps + phase labels)
# ============================================================
plan_c80 = plan_cholec80(max_videos=MAX_VIDEOS_PER_DATASET)
print(f"cholec80 plan: {len(plan_c80['videos'])} videos")
# pre-parse phase maps once per video (cheap txt reads from the split zip)
_zfc = zipfile.ZipFile(ConcatPartsFile(plan_c80["_parts"]))
for v in plan_c80["videos"]:
    if v.get("txt_member"):
        v["phase_map"], _n = parse_cholec80_phases(_zfc, v["txt_member"])
        print("  -", v["video_id"], f"({v['split']}, {_n} annotated frames)")
    else:
        v["phase_map"] = {}
        print("  -", v["video_id"], f"({v['split']}, NO phase txt)")
_zfc.close()

rows_c80 = process_dataset(plan_c80, tag="CHOLEC80")
print("cholec80 clip rows this run:", len(rows_c80))''')

# ----------------------------------------------------------------- 13 run summary
code(r'''# ============================================================
# Run summary -> embedding_runs/{run_id}
# ============================================================
total_new = len(rows_ent) + len(rows_m2) + len(rows_t50) + len(rows_c80)
rid = fstore.write_run_summary(
    source=SOURCE_TAG,
    corpus="ent-youtube+m2cai16-workflow+cholect50+cholec80",
    collection=COLL_EMBS,
    model=MODEL_TAG,
    count=total_new,
    notes=(f"SMOKE_TEST={SMOKE_TEST}; ent.zip (Drive), m2cai16-workflow (S3), "
           "CholecT50 (S3), cholec80 (attached split zip); remote-zip ranged reads; "
           "per-video docs in embedding_videos with video_title + surgery_name"),
    run_id=f"{SOURCE_TAG}-{time.strftime('%Y%m%d-%H%M%S')}",
)
print("run summary:", rid, "| new clip embeddings this run:", total_new)''')

# ----------------------------------------------------------------- 14 verify + kNN
code(r'''# ============================================================
# Verify in Firestore + kNN demo
# ============================================================
for coll in (COLL_EMBS, COLL_VIDEOS, COLL_RUNS):
    n = sum(1 for _ in db.collection(coll).stream())
    print(f"{coll}: {n} docs")

from google.cloud.firestore_v1.base_query import FieldFilter
print("\n-- sample clip docs --")
for doc in db.collection(COLL_EMBS) \
        .where(filter=FieldFilter("source", "==", SOURCE_TAG)).limit(3).stream():
    d = doc.to_dict()
    slim = {k: d.get(k) for k in ("clip_id", "corpus", "video_id", "start_s", "end_s",
                                  "caption", "phase", "split", "dim")}
    slim["has_vector"] = "embedding" in d
    slim["has_b64"] = "vec_f32_b64" in d
    print(doc.id, slim)

print("\n-- sample video docs (title + surgery name) --")
for doc in db.collection(COLL_VIDEOS) \
        .where(filter=FieldFilter("source", "==", SOURCE_TAG)).limit(5).stream():
    d = doc.to_dict()
    print(f"  {doc.id:<38} title={d.get('video_title')!r} surgery={d.get('surgery_name')!r} "
          f"clips={d.get('clip_count')} corpus={d.get('corpus')}")

pool = rows_ent + rows_m2 + rows_t50 + rows_c80
if pool:
    qcid, qvec, _qm = pool[0]
    print(f"\nkNN query: {qcid}")
    try:
        res = (db.collection(COLL_EMBS)
               .find_nearest(vector_field="embedding",
                             query_vector=Vector([float(x) for x in np.asarray(qvec, dtype=np.float32).ravel()]),
                             distance_measure=DistanceMeasure.COSINE,
                             limit=5)
               .stream())
        for s in res:
            d = s.to_dict()
            print(f"  {d.get('clip_id', s.id):<58} {d.get('corpus')} "
                  f"[{d.get('start_s')}-{d.get('end_s')}]s")
        M = np.stack([np.asarray(v, dtype=np.float32).ravel() for _, v, _ in pool])
        sims = M @ np.asarray(qvec, dtype=np.float32)
        print("  local numpy top-5 (this run's pool):",
              [pool[i][0] for i in np.argsort(-sims)[:5]])
    except Exception as e:
        print("  find_nearest failed:", str(e)[:200])
        print("  -> the `embeddings` vector index may still be CREATING; retry later.")
        print("     (all vectors + metadata are already stored and queryable via b64)")''')

# ----------------------------------------------------------------- 15 md docs
md("""## Notes & next steps

**Firestore data model** (project `surgivideorag`)

- `embeddings/{clip_id}` — `clip_id` like `Cochlear_implant_surgery:clip3[192-256)` or
  `workflow_video_05:clip2[128-192)`; fields: `source=firestore-full-v1`, `corpus`
  (`ent-youtube` / `m2cai16-workflow` / `cholect50` / `cholec80`), `embedding_model`, `video_id`,
  `start_s`, `end_s`, `caption` (e.g. `surgical phase CalotTriangleDissection`), `phase`,
  `specialty`, `split` (m2cai train/test, cholec80 01-40 train / 41-80 test), `dim=1024`, `vec_f32_b64`,
  **`embedding` (Firestore Vector)**
- `embedding_videos/{video_id}` — **`video_title`**, **`surgery_name`**, `corpus`,
  `specialty`, `clip_count`, `duration_s`, `split`, video-level mean **`embedding` (Vector)**
- `embedding_runs/{run_id}` — run summaries

**kNN**: `find_nearest` (COSINE) on either collection once the `embeddings` 1024-d flat
vector index is READY (already deployed via `firebase deploy --only firestore:indexes`).

**Why no full unzip**: archives are read over HTTP ranges — central directory + only the
members needed. A 62-81 GB zip costs the same bandwidth as its few extracted windows,
and only ONE transient video file exists on disk at a time (`/kaggle/tmp`, auto-cleaned).

**Resumability**: clip ids already in Firestore (per corpus) are skipped, so an
interrupted full run continues where it stopped. Video docs always reflect
existing + new counts.

**Surgery names**: ENT titles = YouTube titles (they are the surgery names).
m2cai16/CholecT50 are cholecystectomy; edit `M2CAI_TITLE` / `CHOLECT50_TITLE` in the
config cell to inject richer titles.

**Full run**: set `SMOKE_TEST = False`, Run all. Expect several hours on P100/T4:
~37+41+50+80 videos ≈ 2.5-2.7k windows (64 s + partial tails ≥ 8 s, so no
video end is ever dropped), each ≈ 5-10 s of GPU forward + window I/O.

**cholec80**: the attached `mohaddesehkz/cholec80` dataset is a split zip
(`cholec80.zip.part01..14`, ~75 GB). `ConcatPartsFile` presents the parts as one
seekable file so `zipfile` lists/extracts members with zero unpacking — one
transient mp4 on disk at a time, same as the remote-zip datasets.""")

# ----------------------------------------------------------------- write kernel
os.makedirs(KDIR, exist_ok=True)
nb = {"cells": cells,
      "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                   "language_info": {"name": "python"}},
      "nbformat": 4, "nbformat_minor": 5}
with open(os.path.join(KDIR, "firestore_full_embed.ipynb"), "w", encoding="utf-8") as f:
    json.dump(nb, f, ensure_ascii=False, indent=1)

meta = {"id": "georgtawadrous/firestore-full-embed",
        "title": "Firestore full embed",
        "code_file": "firestore_full_embed.ipynb",
        "language": "python",
        "kernel_type": "notebook",
        "is_private": "true",
        "enable_gpu": "false",  # TEMP: weekly GPU quota exhausted; backfill needs no GPU.
        "enable_internet": "true",  # Flip back to true before the full embed run.
        "dataset_sources": ["georgtawadrous/firebase-sa-surgivideorag",
                            "mohaddesehkz/cholec80"],
        "competition_sources": [],
        "kernel_sources": []}
with open(os.path.join(KDIR, "kernel-metadata.json"), "w", encoding="utf-8") as f:
    json.dump(meta, f, indent=1)

print(f"kernel written: {KDIR}")
print(f"cells: {len(cells)} ({sum(1 for c in cells if c['cell_type']=='markdown')} md / {sum(1 for c in cells if c['cell_type']=='code')} code)")
