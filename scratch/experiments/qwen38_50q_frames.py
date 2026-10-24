"""RemoteZip frame fetcher (same as eval_visual_ssgqa): exact Q frame + neighbor
middle frames, cached to benchmarks/frames/{VID}/{frame}.png (shared cache)."""
import re
from qwen38_50q_bank import FRAME_DIR, ZIP_URL, FPS

_rz = None
_table = None

def _open():
    global _rz, _table
    if _rz is not None:
        return _rz, _table
    from remotezip import RemoteZip
    _rz = RemoteZip(ZIP_URL)
    _table = {}
    for inf in _rz.infolist():
        m = re.search(r"(VID\d+)/0*(\d+)\.png$", inf.filename)
        if m:
            _table[(m.group(1), int(m.group(2)))] = inf.filename
    return _rz, _table

def cached_frame(zv, f):
    p = FRAME_DIR / zv / f"{f}.png"
    if p.exists():
        return p.read_bytes()
    return None

def store_frame(zv, f, raw):
    p = FRAME_DIR / zv
    p.mkdir(parents=True, exist_ok=True)
    (p / f"{f}.png").write_bytes(raw)

def fetch_frame(zv, f):
    """Exact frame bytes, cache-first then France. Returns None if absent."""
    hit = cached_frame(zv, f)
    if hit is not None:
        return hit, False
    rz, table = _open()
    name = table.get((zv, f))
    if name is None:
        return None, True
    raw = rz.read(name)
    store_frame(zv, f, raw)
    return raw, False

def neighbor_frame(h):
    """Middle frame of a bank clip: (start_s+end_s)/2 * FPS. Returns (raw|None, missed)."""
    try:
        hzv = h.get("video_id") or ""
        ms = int(round((h.get("start_s") or 0) * FPS))
        me = int(round((h.get("end_s") or 0) * FPS))
        mf = (ms + me) // 2
        raw, _ = fetch_frame(hzv, mf)
        return raw, False if raw is not None else True
    except Exception:
        return None, True
