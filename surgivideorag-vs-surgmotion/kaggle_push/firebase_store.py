"""Firestore embedding store for SurgVideoRAG kernels.

Storage layout
--------------
embeddings/{clip_id}      one document per clip embedding:
    clip_id         str   original clip id, e.g. "VID01:clip0[120-184)"
    source          str   kernel/pipeline id, e.g. "entfull-vr"
    corpus          str   dataset tag, e.g. "ent-full"
    embedding_model str   encoder id, e.g. "SurgMotion-vitl 64f meanpool L2"
    video_id        str   source video name (from plan.json / clip id)
    start_s, end_s  float clip window in seconds (parsed from clip id)
    caption         str   text associated with the clip (Whisper / SSG-QA)
    query_count     int   number of queries mapped to the clip
    split           str   optional: train / test / val
    specialty       str   optional: ent / laparoscopy / ...
    dim             int   vector dimension
    vec_dtype       str   "float32_le"
    vec_f32_b64     str   base64 of little-endian float32 vector
    uploaded_at     server timestamp
embedding_runs/{run_id}   one summary doc per upload run.

Auth: Firebase **service account** with Editor role.
- Kaggle: Add-ons -> Secrets -> add FIREBASE_SERVICE_ACCOUNT and paste the
  FULL service-account JSON (Firebase console -> Project settings ->
  Service accounts -> Generate new private key).
- Local: set FIREBASE_SERVICE_ACCOUNT (JSON string or file path), drop a
  serviceAccount.json in the cwd, or use Application Default Credentials.

Vectors are stored base64 float32 (~5.5 KB/doc at dim=1024) — a few
thousand clips is a few MB, far below Firestore's 1 MiB/doc limit.
The 16x16 spatial-token exports (256 vectors/clip) are NOT stored here.
"""
import base64
import json
import os
import re
import time

COLLECTION = "embeddings"
RUNS_COLLECTION = "embedding_runs"
_DOC_BAD = re.compile(r"[/#]")

_FS_DB = None


def _load_credentials_json():
    raw = None
    try:  # Kaggle user secret (Add-ons -> Secrets)
        from kaggle_secrets import UserSecretsClient
        raw = UserSecretsClient().get_secret("FIREBASE_SERVICE_ACCOUNT")
    except Exception:
        pass
    if not raw:
        raw = os.environ.get("FIREBASE_SERVICE_ACCOUNT")
    if raw and os.path.isfile(raw):  # allow passing a file path
        with open(raw, encoding="utf-8") as f:
            raw = f.read()
    if not raw and os.path.isfile("serviceAccount.json"):
        with open("serviceAccount.json", encoding="utf-8") as f:
            raw = f.read()
    if not raw:
        raise RuntimeError(
            "No Firebase credentials found. Add the Kaggle secret "
            "FIREBASE_SERVICE_ACCOUNT (full service-account JSON), or set the "
            "FIREBASE_SERVICE_ACCOUNT env var / drop serviceAccount.json in cwd.")
    return raw


def get_db():
    """Initialise firebase_admin once and return a Firestore client."""
    global _FS_DB
    if _FS_DB is not None:
        return _FS_DB
    import firebase_admin
    from firebase_admin import credentials, firestore
    try:
        app = firebase_admin.get_app()
    except ValueError:
        app = firebase_admin.initialize_app(
            credentials.Certificate(json.loads(_load_credentials_json())))
    _FS_DB = firestore.client(app)
    return _FS_DB


def service_account_info():
    """Parsed service-account dict from the same secret resolution as get_db.

    Raises the same RuntimeError when no key is configured.
    """
    return json.loads(_load_credentials_json())


def admin_credentials(scopes=("https://www.googleapis.com/auth/cloud-platform",
                               "https://www.googleapis.com/auth/datastore")):
    """google-auth Credentials for non-Admin-SDK clients (e.g. FirestoreAdminClient).

    Pass explicitly — never rely on Application Default Credentials inside
    Kaggle, where there is no GCE metadata server and ADC falls back to
    Compute Engine credentials that fail noisily.
    """
    from google.oauth2 import service_account
    return service_account.Credentials.from_service_account_info(
        service_account_info(), scopes=list(scopes))


def doc_id(clip_id):
    """Firestore-safe document id for a clip id ('/' is forbidden, and a bare
    '.' or '..' is invalid as a full document id)."""
    out = _DOC_BAD.sub("_", str(clip_id))
    if out in (".", ".."):
        out = "_" + out
    return out


def vec_to_b64(vec):
    import numpy as np
    return base64.b64encode(
        np.asarray(vec, dtype="<f4").ravel().tobytes()).decode("ascii")


def b64_to_vec(s):
    import numpy as np
    return np.frombuffer(base64.b64decode(s), dtype="<f4")


def build_rows_from_arrays(ids, embs, metas=None, extra=None):
    """Generic row builder from parallel arrays.

    ids: iterable of clip ids (str)
    embs: (N, dim) array-like
    metas: optional list[dict] or dict {clip_id: meta_dict} with per-clip
        metadata (video_id, start_s, end_s, caption, query_count, ...).
    extra: optional global meta dict merged into every row (overridden by
        per-clip keys).
    Returns list[(clip_id, vector, meta_dict)].
    """
    import numpy as np
    ids = [str(i) for i in ids]
    embs = np.asarray(embs)
    rows = []
    for k, cid in enumerate(ids):
        meta = {}
        if isinstance(metas, dict):
            meta.update(metas.get(cid) or {})
        elif metas is not None:
            try:
                m = metas[k]
                if isinstance(m, dict):
                    meta.update(m)
            except Exception:
                pass
        if extra:
            base = dict(extra)
            base.update(meta)
            meta = base
        rows.append((cid, embs[k], meta))
    return rows


def _clip_entry_to_meta(cid, entry):
    """Normalise one plan.json clip entry to a metadata dict.

    Handles the shapes produced by the kernels:
    - [vid, start]                       (realemb / ent / entfull)
    - [mp4_path, t0_float, gesture]      (jigsaws)
    - {"video_id"/"vid"/"video", "start_s"/"start"/"t0", ...} (dict form)
    - plain string video id
    """
    import os
    meta = {}
    if entry is None:
        return meta
    if isinstance(entry, dict):
        vid = (entry.get("video_id") or entry.get("vid")
               or entry.get("video") or entry.get("name"))
        if vid is not None:
            meta["video_id"] = os.path.splitext(
                os.path.basename(str(vid)))[0]
        for sk, dk in (("start_s", "start_s"), ("start", "start_s"),
                       ("t0", "start_s"), ("end_s", "end_s"),
                       ("end", "end_s"), ("t1", "end_s")):
            if entry.get(sk) is not None and dk not in meta:
                try:
                    meta[dk] = float(entry[sk])
                except Exception:
                    pass
        for ck in ("caption", "text", "gesture", "phase_text"):
            if entry.get(ck):
                meta["caption"] = str(entry[ck])[:900]
                break
        for pk in ("phase", "gesture_label", "procedure"):
            if entry.get(pk) is not None and pk not in meta:
                meta[pk] = entry[pk]
        return meta
    if isinstance(entry, (list, tuple)):
        if len(entry) >= 3 and isinstance(entry[0], str) and \
                entry[0].lower().endswith((".mp4", ".avi", ".mov", ".mkv")):
            # jigsaws: [mp4_path, t0, gesture]
            stem = os.path.splitext(os.path.basename(entry[0]))[0]
            meta["video_id"] = stem
            try:
                meta["start_s"] = float(entry[1])
            except Exception:
                pass
            if len(entry) > 2 and entry[2] is not None:
                meta["gesture"] = str(entry[2])[:200]
                if "caption" not in meta:
                    meta["caption"] = str(entry[2])[:900]
            return meta
        if len(entry) >= 1:
            v = entry[0]
            meta["video_id"] = os.path.splitext(
                os.path.basename(str(v)))[0] if isinstance(v, str) and \
                ("/" in str(v) or str(v).lower().endswith(
                    (".mp4", ".avi", ".mov", ".mkv"))) else v
        if len(entry) >= 2:
            try:
                meta["start_s"] = float(entry[1])
            except Exception:
                pass
        return meta
    meta["video_id"] = entry
    return meta


def build_rows_from_npz(npz_path, plan_path=None, extra=None,
                        per_clip=None):
    """Turn a surgmotion_embs.npz bank (+ optional plan.json) into upload rows.

    Each row is (clip_id, vector, meta_dict). Metadata resolution order:
    plan.json clips/queries -> clip-id pattern `{name}:w{n}[t0-t1)`.
    `per_clip` is an optional {clip_id: meta_dict} merged last (highest
    priority) — use it for corpus-specific fields like phase / gesture.
    """
    import numpy as np
    d = np.load(npz_path, allow_pickle=True)
    ids = [str(i) for i in d["ids"]]
    embs = np.asarray(d["embs"])
    plan = None
    if plan_path and os.path.isfile(plan_path):
        with open(plan_path, encoding="utf-8") as f:
            plan = json.load(f)
    queries_by_gold = {}
    if plan:
        for q in plan.get("queries", []):
            queries_by_gold.setdefault(q.get("gold"), []).append(
                str(q.get("text", "")).strip())
    win_re = re.compile(r"\[(-?[\d.]+)-(-?[\d.]+)\)")
    clips = (plan.get("clips", {}) if plan else {}) or {}
    rows = []
    for k, cid in enumerate(ids):
        m = win_re.search(cid)
        t0, t1 = (float(m.group(1)), float(m.group(2))) if m else (None, None)
        entry_meta = _clip_entry_to_meta(
            cid, clips.get(cid) if cid in clips else None)
        vid = entry_meta.pop("video_id", None)
        if vid is None and ":" in cid:
            vid = cid.split(":", 1)[0]
        if vid is None and "." in cid:
            # endofm-style bare filenames: "00001.mp4" -> video "00001"
            import os as _os
            vid = _os.path.splitext(_os.path.basename(cid))[0]
        qs = queries_by_gold.get(cid) or []
        entry_caption = entry_meta.pop("caption", "")
        meta = {
            "video_id": vid,
            "start_s": entry_meta.pop("start_s", t0),
            "end_s": entry_meta.pop("end_s", t1),
            "caption": " ".join(qs[:3])[:900] if qs else entry_caption,
            "query_count": len(qs),
        }
        meta.update(entry_meta)
        if extra:
            for ek, ev in extra.items():
                meta.setdefault(ek, ev)
        if per_clip and cid in per_clip and isinstance(
                per_clip[cid], dict):
            meta.update(per_clip[cid])
        rows.append((cid, embs[k], meta))
    return rows


def upload_embeddings(rows, collection=COLLECTION, source=None, model=None,
                      corpus=None, batch_size=400, skip_existing=False,
                      verbose=True):
    """Upload (clip_id, vector, meta) rows to Firestore.

    Idempotent per clip_id: existing docs are merged/updated, so re-running
    a kernel refreshes metadata instead of duplicating documents.
    """
    from firebase_admin import firestore as fsmod
    db = get_db()
    coll = db.collection(collection)
    if skip_existing:
        existing = {doc.id for doc in coll.select("clip_id").stream()}
        before = len(rows)
        rows = [r for r in rows if doc_id(r[0]) not in existing]
        if verbose:
            print(f"skip_existing: {before - len(rows)} already stored, "
                  f"{len(rows)} to upload")
    n, t_start = 0, time.time()
    batch, batch_n = db.batch(), 0

    def _commit(b, count):
        nonlocal n
        b.commit()
        n += count
        if verbose and count >= batch_size:
            print(f"  {n} docs ({time.time() - t_start:.0f}s)", flush=True)

    for cid, vec, meta in rows:
        doc = {
            "clip_id": str(cid),
            "source": source,
            "corpus": corpus,
            "embedding_model": model,
            "dim": int(len(vec)),
            "vec_dtype": "float32_le",
            "vec_f32_b64": vec_to_b64(vec),
            "uploaded_at": fsmod.SERVER_TIMESTAMP,
        }
        if meta:
            doc.update(meta)
        batch.set(coll.document(doc_id(cid)), doc, merge=True)
        batch_n += 1
        if batch_n >= batch_size:
            _commit(batch, batch_n)
            batch, batch_n = db.batch(), 0
    if batch_n:
        _commit(batch, batch_n)
    if verbose:
        print(f"Firestore: wrote {n} docs to {collection} "
              f"(source={source}, corpus={corpus}, model={model})")
    return n


def write_run_summary(source, count, collection=COLLECTION, corpus=None,
                      model=None, notes=None, run_id=None):
    """Write an embedding_runs/{run_id} summary doc for the upload."""
    from firebase_admin import firestore as fsmod
    db = get_db()
    rid = run_id or f"{source or 'run'}-{time.strftime('%Y%m%d-%H%M%S')}"
    db.collection(RUNS_COLLECTION).document(rid).set({
        "run_id": rid,
        "source": source,
        "collection": collection,
        "corpus": corpus,
        "embedding_model": model,
        "count": int(count),
        "notes": notes,
        "created_at": fsmod.SERVER_TIMESTAMP,
    })
    return rid


def fetch_bank(collection=COLLECTION, source=None, corpus=None, verbose=True):
    """Load an embedding bank from Firestore.

    Returns (clip_ids, matrix (N, dim) float32, metas list[dict]) — the
    drop-in replacement for np.load(...npz) on the retrieval side.
    """
    import numpy as np
    from google.cloud.firestore_v1.base_query import FieldFilter
    db = get_db()
    q = db.collection(collection)
    if source:
        q = q.where(filter=FieldFilter("source", "==", source))
    if corpus:
        q = q.where(filter=FieldFilter("corpus", "==", corpus))
    ids, vecs, metas = [], [], []
    for doc in q.stream():
        data = doc.to_dict()
        if "vec_f32_b64" not in data:
            continue
        ids.append(data.get("clip_id", doc.id))
        vecs.append(b64_to_vec(data["vec_f32_b64"]))
        metas.append(data)
    if verbose:
        print(f"Firestore bank: {len(ids)} vectors from {collection}"
              + (f" (source={source})" if source else ""))
    return ids, (np.stack(vecs).astype(np.float32) if vecs
                 else np.zeros((0, 0), np.float32)), metas


def load_bank_or_npz(npz_path, collection=COLLECTION, source=None, corpus=None):
    """Firestore-first bank load with npz fallback (for retrieval/eval cells).

    Returns (ids list, embs (N, dim) float32, metas list[dict]). Raises only
    if BOTH Firestore and the npz file are unavailable.
    """
    try:
        ids, embs, metas = fetch_bank(collection=collection, source=source,
                                      corpus=corpus, verbose=False)
        if ids:
            print(f"bank: Firestore {collection} (source={source}, "
                  f"corpus={corpus}) — {len(ids)} vectors")
            return ids, embs, metas
        print(f"Firestore bank empty — falling back to {npz_path}")
    except Exception as e:
        print(f"Firestore load failed ({type(e).__name__}) — falling back to npz")
    import numpy as np
    d = np.load(npz_path, allow_pickle=True)
    ids = [str(i) for i in d["ids"]]
    embs = np.asarray(d["embs"], dtype=np.float32)
    print(f"bank: npz {npz_path} — {len(ids)} vectors")
    return ids, embs, [{} for _ in ids]
