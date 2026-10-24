"""SurgCoT loader: normalize HF wanggui/SurgCoT QAs for RAG evaluation.

Source: https://huggingface.co/datasets/wanggui/SurgCoT (Q/data.json, chat format).
Cached at surgvideorag/benchmarks/surgcot_data.json (download once).

Each record -> {id, question, reference, video, source, procedure}.
No official task labels/splits in this release; procedure parsed from video path.
"""
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
CACHE = HERE / "surgcot_data.json"
HF_URL = "https://huggingface.co/datasets/wanggui/SurgCoT/resolve/main/Q/data.json"


def fetch(force=False):
    if CACHE.exists() and not force:
        return CACHE
    import urllib.request
    req = urllib.request.Request(HF_URL, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=600) as r:
        raw = r.read()
    CACHE.write_bytes(raw)
    return CACHE


def load():
    d = json.loads(CACHE.read_text(encoding="utf-8"))
    out = []
    for i, x in enumerate(d):
        msgs = x.get("messages") or []
        q = next((m.get("content", "") for m in msgs if m.get("role") == "user"), "")
        a = next((m.get("content", "") for m in msgs if m.get("role") == "assistant"), "")
        if not q or not a:
            continue
        vid = (x.get("videos") or ["?"])[0].replace("\\", "/")
        parts = vid.split("/")
        try:
            j = parts.index("dataset")
            source, procedure = parts[j + 1], parts[j + 2]
        except (ValueError, IndexError):
            source, procedure = "?", "?"
        out.append({"id": f"surgcot-{i}", "question": q, "reference": a,
                    "video": vid, "source": source, "procedure": procedure})
    return out


def is_chole(r):
    p = (r["procedure"] or "").lower()
    return "chole" in p or "cholestectomy" in p
