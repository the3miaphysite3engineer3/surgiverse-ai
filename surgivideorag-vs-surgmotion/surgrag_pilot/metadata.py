"""Clinical metadata for embeddings: extraction + fused retrieval scoring.

Cosine similarity alone ignores everything clinicians know (which procedure,
which instruments, whether anyone narrates). This module tags each clip and
fuses tags with cosine into one transparent score WITH a breakdown, so the LLM
can narrate *why* a moment matched.
"""
from __future__ import annotations
import re

ENT_INSTRUMENTS = ["speculum", "myringotomy knife", "suction", "tympanostomy tube",
                   "forceps", "curette", "endoscope", "microdebrider", "drill",
                   "balloon", "catheter", "needle", "syringe", "scalpel", "implant",
                   "electrode", "prosthesis", "stapes", "laser", "cautery", "bipolar"]
CHOLE_INSTRUMENTS = ["grasper", "hook", "clipper", "clip applier", "scissors",
                     "stapler", "needle driver", "forceps", "cautery", "hook",
                     "bipolar", "bag", "specimen"]
ENT_PHASES = ["inspection", "visualisation", "visualization", "incision",
              "aspiration", "suctioning", "insertion", "placement", "removal",
              "dissection", "exposure", "closure", "clearance", "creation",
              "displacement", "irrigation", "hemostasis", "suturing"]


def _hits(text: str, vocab: list[str]) -> list[str]:
    t = text.lower()
    return [v for v in vocab if re.search(r"\b" + re.escape(v) + r"s?\b", t)]


def tag_clip(    transcript: str, video_name: str = "", t0: float = 0.0,
             duration: float = 1.0) -> dict:
    """Transcript + filename -> tags. Filename carries the procedure label."""
    import os as _os
    proc = re.sub(r"_+", " ", _os.path.splitext(video_name)[0]).strip()
    ent = _hits(transcript, ENT_INSTRUMENTS)
    ch = _hits(transcript, CHOLE_INSTRUMENTS)
    return {"video_file": video_name, "procedure": proc,
            "instruments": sorted(set(ent + ch)),
            "phases": sorted(set(_hits(transcript, ENT_PHASES))),
            "narrated_words": len(transcript.split()),
            "position": round(t0 / max(duration, 1e-6), 3)}


def fused_score(cos: float, query_tags: dict | None, clip_tags: dict,
                w_proc: float = 0.15, w_instr: float = 0.20,
                w_narr: float = 0.05) -> tuple[float, dict]:
    """cosine + interpretable bonuses. Returns (score, breakdown dict)."""
    score, parts = cos, {"cosine": round(cos, 4)}
    if query_tags:
        qp = (query_tags.get("procedure") or "").lower().strip()
        cp = (clip_tags.get("procedure") or "").lower().strip()
        if qp and cp and (qp == cp or qp in cp or cp in qp):
            score += w_proc
            parts["procedure_match"] = w_proc
        qi, ci = set(query_tags.get("instruments", [])), set(clip_tags.get("instruments", []))
        if qi and ci:
            ov = len(qi & ci) / max(len(qi | ci), 1)
            score += w_instr * ov
            parts["instrument_overlap"] = round(w_instr * ov, 4)
    if clip_tags.get("narrated_words", 0) >= 5:
        score += w_narr
        parts["narrated"] = w_narr
    parts["total"] = round(score, 4)
    return score, parts


def explain(parts: dict) -> str:
    bits = [f"visual similarity {parts.get('cosine', 0):.2f}"]
    if "procedure_match" in parts:
        bits.append("same procedure")
    if "instrument_overlap" in parts:
        bits.append(f"shared instruments (+{parts['instrument_overlap']:.2f})")
    if "narrated" in parts:
        bits.append("narrated moment")
    return "; ".join(bits)
