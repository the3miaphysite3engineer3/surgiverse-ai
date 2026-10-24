# -*- coding: utf-8 -*-
"""Semantic-only judge for eval_visual_ssgqa_v2.py rows.

Correctness ONLY (synonym-aware). Grounding/hallucination are deliberately
NOT judged here - that's a separate metric (tip #9: separate answer
correctness from provenance quality).
"""
import argparse
import json
import os
import re
import time

SYS = """You grade a surgical VQA answer against its reference. Reply with EXACTLY
ONE line in this shape (no line breaks anywhere):
SCORE=X CORRECT=yes/no NOTE=<one short reason, no line breaks>
Rubric (semantic correctness only):
1. SYNONYMS allowed: silver~gray/metallic, brown~reddish-brown/dusky, red~pink,
   white~pale/whitish. Verb forms match (grasping=grasp, clipping=clip).
2. Anatomy must be semantically right (liver != gallbladder).
3. Counts must match exactly.
4. Ignore wording/formatting differences; judge only the factual claim.
SCORE=2 correct claim; SCORE=1 partially correct; SCORE=0 wrong."""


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
    ap.add_argument("--infile", default="visual_ssgqa_v2.jsonl")
    ap.add_argument("--out", default="judged_semantic_v2.jsonl")
    ap.add_argument("--model", default="deepseek-v4-flash-0731")
    args = ap.parse_args()

    from openai import OpenAI
    client = OpenAI(api_key=os.environ["SOVEREIGNEG_API_KEY"],
                    base_url="https://backend.sovereigneg.com/v1")
    rows = [json.loads(l) for l in open(args.infile, encoding="utf-8")]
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
        key = f"{r.get('vid')}:{r.get('frame')}:{r.get('q', '')[:40]}"
        if key in done:
            continue
        user = (f"Question: {r.get('q')}\nReference: {r.get('ref')}\n"
                f"Answer: {r.get('final')}\n"
                f"Question type: {r.get('qtype')}\n"
                f"Perception JSON: {str(r.get('perception'))[:300]}\n"
                f"Bank k-NN prediction: {r.get('bank_pred') or '(none)'}")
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
                              "qtype": r.get("qtype"), "score": score, "correct": correct,
                              "note": note, "exact": bool(r.get("correct"))}) + "\n")
        out.flush()
        time.sleep(0.2)
    out.close()
    print("judge done")


if __name__ == "__main__":
    raise SystemExit(main())
