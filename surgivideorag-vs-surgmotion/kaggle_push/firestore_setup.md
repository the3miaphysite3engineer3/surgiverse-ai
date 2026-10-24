# Firebase Firestore — Embedding Store

SurgMotion clip embeddings + metadata are now stored in **Firestore**
(project `surgivideorag`) instead of only `.npz` files. The `.npz` remains
as a local cache / offline fallback on the kernels.

## Data model

### `embeddings/{clip_id}` — one document per clip embedding

| field | type | meaning |
|---|---|---|
| `clip_id` | string | original id, e.g. `VID01:clip0[1493-1557)` or `Acoustic_neuroma_...:w0[0-64)` |
| `source` | string | producing pipeline: `realemb-pilot` / `ent-pilot` / `entfull-vr` / `jigsaws-pilot` / `endofm-pilot` / `knownbench-autolaparo` |
| `corpus` | string | dataset tag: `cholect45-ssgqa` / `ent-youtube` / `ent-full` / `jigsaws` / `endofm-cholecT45` / `autolaparo` |
| `embedding_model` | string | e.g. `SurgMotion-vitl 64f meanpool L2` |
| `video_id` | string | source video (from `plan.json` or parsed from clip id) |
| `start_s`, `end_s` | number | 64 s clip window in seconds |
| `caption` | string | text linked to the clip (Whisper transcript / SSG-QA questions / gesture / `surgical phase {p}`) |
| `query_count` | number | how many queries map to this clip |
| `gesture` | string | jigsaws only: gesture label for the clip |
| `phase` | number | AutoLaparo only: workflow phase id for the clip |
| `specialty` | string | `ent` / `laparoscopy` / `drylab` |
| `split` | string | optional `train` / `test` |
| `dim` | number | vector dimension (1024) |
| `vec_dtype` | string | `float32_le` |
| `vec_f32_b64` | string | base64 little-endian float32 vector (~5.5 KB at dim 1024) |
| `uploaded_at` | timestamp | server time |

Doc id = sanitized clip id (only `/` rewritten, bare `.`/`..` prefixed).
Uploads are idempotent (`merge=True`): re-running refreshes metadata,
never duplicates.

### `embedding_runs/{run_id}` — one summary per upload run

`source`, `corpus`, `embedding_model`, `count`, `notes`, `created_at`.

## One-time setup (per Google account)

1. Firebase console → project **surgivideorag** → **Project settings →
   Service accounts → Generate new private key** → download JSON.
2. The service account needs **Editor** (or at least
   `roles/datastore.user`) on the project.
3. Kaggle: **Add-ons → Secrets → Add a new secret** → name
   `FIREBASE_SERVICE_ACCOUNT`, value = the **full JSON content** (or the
   JSON string pasted as-is).
4. Deploy the updated rules (public read, admin-only writes):
   `firebase deploy --only firestore:rules` from `surgVideoRAG-firebase/`,
   or paste in console → Firestore → Rules.

## What changed in the kernels

Shared module: `kaggle_push/firebase_store.py` (shipped into the notebooks
base64-encoded and staged to `/kaggle/working/firebase_store.py`).

- `build_realemb_kernel.py` → `realemb_kernel/realemb_pilot.ipynb`
  upload after saving `surgmotion_embs.npz`
  (`source=realemb-pilot`, `corpus=cholect45-ssgqa`,
  `specialty=laparoscopy`); eval cell loads Firestore-first via
  `load_bank_or_npz` with npz fallback.
- `build_ent_kernel.py` → `ent_kernel/ent_pilot.ipynb`
  (`source=ent-pilot`, `corpus=ent-youtube`, `specialty=ent`); same
  Firestore-first eval. Spatial-token export cell unchanged (local npz —
  16×16×1024 tokens/clip ≈ 1 MB, not suitable for Firestore docs).
- `build_entfull_kernel.py` → `entfull_kernel/entfull_vr.ipynb`
  (`source=entfull-vr`, `corpus=ent-full`, `specialty=ent`); VR query cell
  loads the bank Firestore-first. Also fixes a latent build bug that broke
  the final review.html cell (`"\n"` inside a `'''` string literal).
- `build_jigsaws_kernel.py` → `jigsaws_kernel/jigsaws_pilot.ipynb`
  (`source=jigsaws-pilot`, `corpus=jigsaws`, `specialty=drylab`);
  per-clip metadata = video stem, `[t0-t1)` window, gesture caption +
  query text/count from `plan.json`. Eval cell loads Firestore-first.
- `build_endofm_kernel.py` → `endofm_kernel/endofm_pilot.ipynb`
  (`source=endofm-pilot`, `corpus=endofm-cholecT45`,
  `specialty=laparoscopy`); no `plan.json` on this kernel, so `video_id`
  is parsed from the mp4 basename. Eval cell loads Firestore-first.
- `build_knownbench_kernel.py` → `knownbench_kernel/knownbench_skills.ipynb`
  (`source=knownbench-autolaparo`, `corpus=autolaparo`,
  `specialty=laparoscopy`); ids are `{vi}:{w}`, per-clip metadata =
  video stem, 64 s window, phase id + `surgical phase {p}` caption.
  The npz stays as crash-safe local cache; Firestore is the primary store.

Push after rebuilding: `kaggle kernels push -p kaggle_push/realemb_kernel`
(and `ent_kernel`, `entfull_kernel`, `jigsaws_kernel`, `endofm_kernel`,
`knownbench_kernel`).

## Backfill the existing local banks

```powershell
cd surgivideorag-vs-surgmotion\kaggle_push
pip install firebase-admin numpy

# SSG-QA / CholecT45 pilot bank (22 clips)
python backfill_firestore.py --npz ..\results_real\surgmotion_embs.npz `
  --source realemb-pilot --corpus cholect45-ssgqa --specialty laparoscopy

# ENT pilot bank (191 clips)
python backfill_firestore.py --npz ..\results_ent\surgmotion_ent_embs.npz `
  --source ent-pilot --corpus ent-youtube --specialty ent
```

Credentials (any one): `--credentials path\to\serviceAccount.json`,
`$env:FIREBASE_SERVICE_ACCOUNT = '<json-or-path>'`, or
`gcloud auth application-default login`.
Add `--plan path\to\plan.json` if you have the kernel's plan file for exact
caption metadata (video/window are parsed from clip ids regardless).

## Reading the bank back (any Python client)

```python
from firebase_store import load_bank_or_npz
ids, embs, metas = load_bank_or_npz("fallback.npz",
                                    source="entfull-vr", corpus="ent-full")
# or directly:
from firebase_admin import firestore
for doc in firestore.client().collection("embeddings")\
        .where("source", "==", "ent-pilot").stream():
    d = doc.to_dict(); clip, meta = d["clip_id"], d
```

## Notes & limits

- Vectors are base64 float32 (~5.5 KB/doc at dim 1024); Firestore allows
  1 MiB/doc → up to ~150 dims×1000s of docs fine. A few thousand clips
  ≈ a few MB total — free tier comfortably covers the pilots.
- Admin SDK writes bypass security rules; client-side writes to
  `embeddings*` are denied by rules (public read only).
- Fires no retrieval-quality regressions: `load_bank_or_npz` falls back to
  the npz automatically if Firestore is unreachable or the secret is
  missing, so kernels keep running offline.
