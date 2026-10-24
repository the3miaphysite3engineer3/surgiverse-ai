"""Caption expansion via SovereignEG API -> Supabase Postgres (script version of the Kaggle notebook).

Turns 2-4 word bank captions into 1-2 factual sentences saved as `caption_detailed`
on the `embeddings` table. Grounding rule: expand using ONLY the given facts.

  pip install openai "psycopg[binary]"
  set SOVEREIGNEG_API_KEY=sk-...
  set DATABASE_URL=postgresql://postgres.<ref>:<pw>@aws-0-<region>.pooler.supabase.com:6543/postgres?sslmode=require
  python caption_rewrite_sovereigneg.py --corpus cholec80 --max 5     # smoke
  python caption_rewrite_sovereigneg.py --all                         # full run

DeepSeek caches repeated prefixes AUTOMATICALLY (per SovereignEG docs): nothing to
mark, just read cached_tokens back. prompt_cache_key is optional routing affinity.
Do NOT add Claude-style cache_control or GPT-5.6 prompt_cache_breakpoint here.
"""

import argparse
import json
import os
import sys
import time

BASE_URL = "https://backend.sovereigneg.com/v1"

SYSTEM = (
    "You expand a terse surgical-video label into 1-2 plain factual sentences. "
    "RULES: use ONLY the facts given. Never invent anatomy, instruments, "
    "actions, or findings. If a fact is missing, say nothing about it. "
    "No preamble, output only the sentences."
)


def expand(client, model, facts, cache_key):
    for attempt in range(4):
        try:
            r = client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": SYSTEM},
                    {"role": "user", "content": "Facts: " + json.dumps(facts)},
                ],
                temperature=0.2,
                max_tokens=120,
                extra_body={"prompt_cache_key": cache_key},
            )
            txt = (r.choices[0].message.content or "").strip()[:600]
            d = getattr(r.usage, "prompt_tokens_details", None)
            cached = (getattr(d, "cached_tokens", 0) or 0) if d else 0
            return txt, cached
        except Exception as e:
            if "402" in str(e):
                raise RuntimeError(
                    "out of SovereignEG credit (402) - top up and rerun; progress is saved"
                )
            if attempt == 3:
                raise
            time.sleep(3 * (attempt + 1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.environ.get("SOVEREIGNEG_MODEL", "deepseek-v3"))
    ap.add_argument("--source", default=None)
    ap.add_argument("--corpus", default=None)
    ap.add_argument("--max", type=int, default=5)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--cache-key", default="caption-rewrite-v1")
    ap.add_argument("--sleep", type=float, default=0.3)
    ap.add_argument("--out", default="caption_detailed.jsonl")
    ap.add_argument("--smoke-only", action="store_true")
    ap.add_argument("--qa", type=int, default=10)
    args = ap.parse_args()

    try:
        from openai import OpenAI
    except ImportError:
        print("pip install openai", file=sys.stderr)
        return 1
    try:
        import psycopg
    except ImportError:
        print('pip install "psycopg[binary]"', file=sys.stderr)
        return 1

    api_key = os.environ.get("SOVEREIGNEG_API_KEY")
    db_url = os.environ.get("DATABASE_URL")
    if not api_key:
        print("Set SOVEREIGNEG_API_KEY env var", file=sys.stderr)
        return 1
    if not db_url:
        print("Set DATABASE_URL env var (use the :6543 pooler string, not :5432)", file=sys.stderr)
        return 1

    model_tag = "sovereigneg-" + args.model
    client = OpenAI(api_key=api_key, base_url=BASE_URL)

    # Smoke test first: fail fast on bad key/model before touching the DB.
    txt, cached = expand(
        client, args.model,
        {"caption": "surgical phase ClippingCutting", "specialty": "general surgery"},
        args.cache_key,
    )
    print("SMOKE:", txt[:200], f"(cached={cached})")
    if len(txt) < 12:
        print("smoke rewrite too short - check model id", file=sys.stderr)
        return 1
    if args.smoke_only:
        return 0

    conn = psycopg.connect(db_url)
    print("supabase connected, model_tag =", model_tag)

    filt = ["caption IS NOT NULL AND btrim(caption) <> ''"]
    params: list = []
    if not args.force:
        filt.append("(caption_detailed IS NULL OR btrim(caption_detailed) = '')")
    if args.source:
        filt.append("source = %s")
        params.append(args.source)
    if args.corpus:
        filt.append("corpus = %s")
        params.append(args.corpus)
    where = "WHERE " + " AND ".join(filt)
    limit = 10**9 if args.all else args.max
    q = (
        "SELECT id, caption, phase_name, phase, step, label, specialty, video_id, data "
        "FROM embeddings " + where + " ORDER BY id LIMIT %s"
    )
    rows = conn.execute(q, (*params, int(limit))).fetchall()

    vids = list({r[7] for r in rows if r[7]})
    title_by_vid: dict = {}
    if vids:
        for vid, vt, sn in conn.execute(
            "SELECT video_id, video_title, surgery_name FROM embedding_videos "
            "WHERE video_id = ANY(%s)", (vids,)):
            title_by_vid[vid or ""] = {"video_title": vt, "surgery_name": sn}
        for _id, vt, sn in conn.execute(
            "SELECT id, video_title, surgery_name FROM embedding_videos "
            "WHERE id = ANY(%s)", (vids,)):
            title_by_vid.setdefault(_id, {"video_title": vt, "surgery_name": sn})

    todo = []
    for cid, cap, pn, ph, st, lb, sp, vid, _data in rows:
        cap = (cap or "").strip()
        if not cap:
            continue
        t = title_by_vid.get(vid or "", {})
        facts = {
            "phase": pn or (str(ph) if ph is not None else None),
            "step": st, "label": lb, "specialty": sp,
            "surgery": t.get("surgery_name"), "caption": cap,
        }
        todo.append((cid, {k: v for k, v in facts.items() if v}))
    print("clips to expand:", len(todo))
    if todo:
        print(todo[0])

    out = open(args.out, "a", encoding="utf-8")
    done, fail, cached_total = 0, 0, 0
    for doc_id, facts in todo:
        try:
            txt, cached = expand(client, args.model, facts, args.cache_key)
            if len(txt) < 12:
                raise ValueError("empty/short rewrite")
        except Exception as e:
            fail += 1
            print("FAIL", doc_id, str(e)[:150])
            time.sleep(2)
            continue
        conn.execute(
            "UPDATE embeddings SET caption_detailed=%s, caption_model=%s, "
            "caption_source=%s WHERE id=%s",
            (txt, model_tag, "sovereigneg-" + args.model, doc_id),
        )
        cached_total += cached or 0
        if done % 25 == 0:
            conn.commit()
        out.write(json.dumps({"id": doc_id, "caption_detailed": txt}) + "\n")
        out.flush()
        done += 1
        if done % 25 == 0:
            print("expanded %d/%d (fail %d, cached_tokens %d)"
                  % (done, len(todo), fail, cached_total))
        time.sleep(args.sleep)
    conn.commit()
    out.close()
    print("done: %d expanded, %d failed, cached_tokens=%d" % (done, fail, cached_total))

    if args.qa and done:
        n = 0
        with open(args.out, encoding="utf-8") as f:
            lines = f.readlines()[-max(args.qa, 10):]
        for line in lines:
            try:
                o = json.loads(line)
            except ValueError:
                continue
            r = conn.execute(
                "SELECT caption, caption_detailed FROM embeddings WHERE id=%s",
                (o["id"],)).fetchone()
            if not r:
                continue
            print("ORIG:", (r[0] or "")[:120])
            print("NEW :", (r[1] or o["caption_detailed"])[:260])
            print("-" * 60)
            n += 1
            if n >= args.qa:
                break
    conn.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
