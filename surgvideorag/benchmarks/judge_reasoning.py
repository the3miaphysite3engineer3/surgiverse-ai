"""Strict reasoning judge (haiku; never the answerer).

Per logged answer row: 0/1/2 scale.
  correctness (synonym-aware): color/tool-finish synonyms allowed;
      anatomy IDs and counts exact, no exceptions.
  grounding (0/1): reasoning/answer cites something checkable (frame detail,
      moment id, keyframe timestamp). No citation = half credit max.
  penalty: invented specifics (measurements, named vessels/structures absent
      from frame+moments, counts never enumerated) force 0 overall.

Usage:
  set SOVEREIGNEG_API_KEY=sk-...
  python judge_reasoning.py --infile visual_ssgqa.jsonl --out judged.jsonl [--n 50]
"""
import argparse
import json
import os
import re
import sys
import time

SYS = """You grade a surgical VQA answer against its reference. Reply with EXACTLY
ONE line in this shape (no line breaks anywhere):
SCORE=X CORRECT=yes/no NOTE=<one short reason, no line breaks>
Rubric (apply in order):
1. SYNONYMS allowed: silver≈gray/metallic/white-instrument, brown≈reddish-brown/dark-red,
   red≈pink/reddish, white≈whitish/pale. Everything else must match the reference's
   clinical meaning.
2. NO MERCY: anatomy IDs (liver≠gallbladder, cystic_plate≠liver) and counts (1≠2, 0≠1)
   must be exactly right, or CORRECT=no and SCORE=0.
3. GROUNDING: the answer's reasoning must cite something checkable (a visible frame
   detail, a retrieved moment id, a keyframe timestamp). Right phrase with zero
   grounding caps at SCORE=1.
4. HALLUCINATION PENALTY: any specific claim absent from the frame description and
   retrieved moments (measurements like "5-9 mm", named vessels/structures never
   mentioned, counts never enumerated) forces SCORE=0 even if the final phrase matches.
SCORE=2 needs: correct claim + grounding + no invented specifics."""


def parse_verdict(txt):
    txt = (txt or "").replace("\n", " ")
    ms = re.search(r"SCORE\s*[:=]\s*([012])", txt, re.I)
    mc = re.search(r"CORRECT\s*[:=]\s*(yes|no)", txt, re.I)
    mn = re.search(r"NOTE\s*[:=]\s*(.+)", txt, re.I)
    if not ms or not mc:
        return None
    score = int(ms.group(1))
    correct = "yes" if mc.group(1).lower() == "yes" else "no"
    if score == 2 and correct != "yes":
        score = 1
    return score, correct, (mn.group(1).strip()[:200] if mn else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--infile", default="visual_ssgqa.jsonl")
    ap.add_argument("--out", default="judged.jsonl")
    ap.add_argument("--n", type=int, default=0)
    ap.add_argument("--model", default="deepseek-v4-flash-0731")
    args = ap.parse_args()

    from openai import OpenAI
    client = OpenAI(api_key=os.environ["SOVEREIGNEG_API_KEY"],
                    base_url="https://backend.sovereigneg.com/v1")
    rows = [json.loads(l) for l in open(args.infile, encoding="utf-8")]
    if args.n:
        rows = rows[:args.n]
    done = set()
    try:
        with open(args.out, encoding="utf-8") as f:
            for line in f:
                try:
                    done.add(json.loads(line)["key"])
                except ValueError:
                    pass
    except FileNotFoundError:
        pass
    out = open(args.out, "a", encoding="utf-8")
    for i, r in enumerate(rows):
        key = f"{r.get('vid')}:{r.get('frame')}:{r.get('arm', '?')}:{r.get('q', '')[:40]}"
        if key in done:
            continue
        ev = "; ".join(f"{e[0]}" for e in (r.get("evidence") or [])[:5])
        user = (f"Question: {r.get('q')}\nReference: {r.get('ref')}\n"
                f"Answer: {r.get('answer')}\nReasoning/trace: {r.get('reasoning') or r.get('vis')}\n"
                f"Retrieved evidence ids: {ev or '(none)'}")
        score, correct, note = 0, "no", "judge-failed"
        for attempt in range(4):
            try:
                kw = {} if args.model.startswith("claude-") else {"temperature": 0.0}
                resp = client.chat.completions.create(
                    model=args.model, max_tokens=200,
                    messages=[{"role": "system", "content": SYS},
                              {"role": "user", "content": user}], **kw)
                txt = (resp.choices[0].message.content or "").strip()
                if not txt:
                    continue
                parsed = parse_verdict(txt)
                if parsed is None:
                    note = f"UNPARSED {txt[:80]!r}"
                    continue
                score, correct, note = parsed
                break
            except Exception as e:
                if attempt == 3:
                    note = f"ERROR {str(e)[:80]}"
                time.sleep(2 * (attempt + 1))
        out.write(json.dumps({"key": key, "vid": r.get("vid"), "frame": r.get("frame"),
                              "arm": r.get("arm"), "score": score, "correct": correct,
                              "note": note, "exact": bool(r.get("correct"))}) + "\n")
        out.flush()
        print(f"[{i+1}/{len(rows)}] {r.get('arm')} {r.get('vid')}:{r.get('frame')} "
              f"score={score} correct={correct} exact={r.get('correct')} :: {note[:80]}")
        time.sleep(0.3)
    out.close()


if __name__ == "__main__":
    raise SystemExit(main())
