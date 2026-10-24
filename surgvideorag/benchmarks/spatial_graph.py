# -*- coding: utf-8 -*-
"""Deterministic spatial-relation resolution over Set-of-Mark metadata.

Parses SSG-QA question structure:
    head entity ("What color is [the] white thing that is left of the grasper")
    relation chain ("left of X", "above Y", "within Z")
and resolves both against detector objects (canon, centroid, bbox, avg_rgb).

Returns for each question:
    head      - best-matching object list (directed-crop target)
    rels      - [(rel, ref_object)]
    survivors - objects passing all relation constraints (graph vote)
Confidence rules are strict: unresolved descriptors -> empty result (no vote).
"""
import re

# descriptor vocab -----------------------------------------------------------
COLORS = {
    "white": (225, 225, 225), "silver": (180, 185, 190), "gray": (155, 155, 155),
    "grey": (155, 155, 155), "black": (45, 45, 45), "red": (175, 70, 65),
    "brown": (125, 88, 58), "yellow": (205, 185, 90), "green": (85, 135, 75),
    "purple": (125, 75, 135), "pink": (205, 125, 135), "dark": (80, 55, 45),
    "orange": (215, 145, 65),
}
REGIONS = {
    # name -> (x_range, y_range) in fractional frame coords
    "top-left": ((0.0, 0.34), (0.0, 0.5)), "top-mid": ((0.33, 0.67), (0.0, 0.5)),
    "top-right": ((0.66, 1.01), (0.0, 0.5)), "bottom-left": ((0.0, 0.34), (0.5, 1.01)),
    "bottom-mid": ((0.33, 0.67), (0.5, 1.01)), "bottom-right": ((0.66, 1.01), (0.5, 1.01)),
    "top": (None, (0.0, 0.45)), "bottom": (None, (0.55, 1.01)),
    "left": ((0.0, 0.4), None), "right": ((0.6, 1.01), None),
    "center": ((0.3, 0.7), (0.3, 0.7)), "middle": ((0.3, 0.7), (0.3, 0.7)),
}
TOOLS = {"grasper", "hook", "clipper", "scissors", "bipolar", "irrigator",
         "specimenbag", "clip", "instrument", "tool"}
ANATS = {"liver", "gallbladder", "gut", "omentum", "fat", "cystic_plate",
         "cystic_duct", "abdominal_wall_cavity", "pancreas", "anatomy",
         "organ", "tissue"}
THINGS = {"thing", "object", "one", "target", "structure", "instrument",
          "anatomy", "tool", "grasper", "hook", "clipper", "liver",
          "gallbladder", "gut", "omentum", "fat"}

REL_PAT = re.compile(
    r"\b(left of|right of|above|below|inside|within|next to|near)\s+"
    r"(?:the |a |an )?((?:[a-z][a-z_\-]*\s+){0,3}[a-z][a-z_\-]*)")
HEAD_PATS = [
    re.compile(r"what (?:color|colour) is (?:the |a |an )?"
               r"((?:[a-z][a-z_\-]*\s+){0,3}[a-z][a-z_\-]*)"),
    re.compile(r"what number of (?:[a-z][a-z_\-]*\s+){0,3}[a-z][a-z_\-]*"),
    re.compile(r"how many (?:[a-z][a-z_\-]*\s+){0,3}[a-z][a-z_\-]*"),
    re.compile(r"(?:which|what) (?:tool|instrument|target|anatomy)s? "
               r"(?:is|are|was|were)?" ),
]
NP_SPLIT = re.compile(r"[^a-z_\-]+")

_COLOR_DIST_MAX = 95.0


def _color_match(obj, word):
    rgb = obj.get("avg_rgb")
    if not rgb or word not in COLORS:
        return False
    ref = COLORS[word]
    d = sum((a - b) ** 2 for a, b in zip(rgb, ref)) ** 0.5
    return d < _COLOR_DIST_MAX


def _region_match(obj, word):
    if word not in REGIONS:
        return False
    (x0, x1), (y0, y1) = REGIONS[word]
    cx, cy = obj["centroid"]
    ok = True
    if x0 is not None:
        ok = ok and x0 <= cx <= x1
    if y0 is not None:
        ok = ok and y0 <= cy <= y1
    return ok


def _concept_match(obj, word):
    c = obj.get("canon", "")
    return word in c or c in word


def resolve_np(text, objs):
    """Filter objects by every recognized attribute token in the phrase.

    STRICT: once any attribute token is recognized, an emptied candidate set
    means UNRESOLVED ([]) - no fallback to all objects (misdirected crops).
    Descriptors with no recognizable attribute ("thing") are unresolved too.
    """
    toks = [t for t in NP_SPLIT.split((text or "").lower()) if t]
    cands = None
    for t in toks:
        if t in COLORS:
            m = [o for o in (cands if cands is not None else objs)
                 if _color_match(o, t)]
            if not m:
                return []
            cands = m
        elif t in REGIONS:
            m = [o for o in (cands if cands is not None else objs)
                 if _region_match(o, t)]
            if not m:
                return []
            cands = m
        elif t in TOOLS or t in ANATS:
            m = [o for o in (cands if cands is not None else objs)
                 if _concept_match(o, t)]
            if not m:
                return []
            cands = m
    if cands is None:
        return []
    return sorted(cands, key=lambda o: -o.get("score", 0))


def _apply_rel(objs, rel, ref):
    rcx, rcy = ref["centroid"]
    rb = ref["bbox"]

    def contains(inner, outer):
        return (inner[0] >= outer[0] - 4 and inner[1] >= outer[1] - 4 and
                inner[2] <= outer[2] + 4 and inner[3] <= outer[3] + 4)

    keep = []
    for o in objs:
        if o["id"] == ref["id"]:
            continue
        cx, cy = o["centroid"]
        b = o["bbox"]
        if rel == "left of":
            ok = cx < rcx - 0.02
        elif rel == "right of":
            ok = cx > rcx + 0.02
        elif rel == "above":
            ok = cy < rcy - 0.02
        elif rel == "below":
            ok = cy > rcy + 0.02
        elif rel in ("inside", "within"):
            ok = contains(b, rb)
        else:  # next to / near
            ok = abs(cx - rcx) < 0.45 and abs(cy - rcy) < 0.45
        if ok:
            keep.append(o)
    return keep


def parse_question(q, objs):
    """Return dict(head, rels, survivors, deriv). All may be empty."""
    ql = (q or "").lower().replace("?", "").replace(",", " , ")
    rels, survivors = [], list(objs)
    deriv = []
    for m in REL_PAT.finditer(ql):
        rel, np_text = m.group(1), m.group(2).strip()
        np_text = re.sub(r"\s+(and|then|that|which|is|are|the)\b.*$", "", np_text).strip()
        refs = resolve_np(np_text, objs)
        if not refs:
            continue
        ref = refs[0]
        survivors = _apply_rel(survivors, rel, ref)
        rels.append((rel, ref))
        deriv.append(f"{rel} #{ref['id']} {ref['canon']}")
    # head entity: text right after the question stem, before first relation
    head = []
    hm = HEAD_PATS[0].search(ql) or re.search(
        r"is there (?:a |an |the )?((?:[a-z][a-z_\-]*\s+){0,2}[a-z][a-z_\-]*)", ql)
    if hm:
        head = resolve_np(hm.group(1), objs)
    if not head and rels:
        head = [rels[0][1]]
    return {"head": head[:2], "rels": rels, "survivors": survivors,
            "deriv": "; ".join(deriv)}


def graph_summary(q, objs):
    """Compact context line for prompts; '' when nothing resolved."""
    g = parse_question(q, objs)
    if not g["rels"] and not g["head"]:
        return "", g
    parts = []
    if g["head"]:
        parts.append("head: " + ", ".join(
            f"#{o['id']} {o['canon']}" for o in g["head"]))
    if g["deriv"]:
        parts.append("relations: " + g["deriv"])
    if g["survivors"]:
        parts.append("objects passing: " + ", ".join(
            f"#{o['id']} {o['canon']}" for o in g["survivors"][:6]))
    return ("SPATIAL GRAPH (deterministic, from detector geometry - detector "
            "may miss objects, always verify visually on IMAGE 2): "
            + " | ".join(parts) + "\n"), g
