"""Caption expansion via SovereignEG API -> Supabase via REST (no DATABASE_URL needed).

Same goal as caption_rewrite_sovereigneg.py but talks to Supabase over HTTPS
(PostgREST, IPv4-friendly) instead of direct Postgres :5432 (IPv6-only on this
project, unreachable from Kaggle/IPv4-only networks). Needs the *secret* key.

  pip install openai supabase
  set SOVEREIGNEG_API_KEY=sk-...
  set SUPABASE_SECRET_KEY=sb_secret_...
  python caption_rewrite_sovereigneg_rest.py --max 5   # smoke + tiny batch
  python caption_rewrite_sovereigneg_rest.py --all     # full run

Grounding rule: expand using ONLY the given facts.
DeepSeek caches repeated prefixes AUTOMATICALLY: just read cached_tokens back.
"""

import argparse
import json
import os
import sys
import time

BASE_URL = "https://backend.sovereigneg.com/v1"
SUPABASE_URL = "https://aqjwzhvguijyhjvkagzw.supabase.co"

SYSTEM = (
    "You are a surgical-video captioner. Expand the given facts into 1-2 plain "
    "factual sentences describing what this clip shows. "
    "RULES: "
    "1) Name the procedure and anatomy whenever the facts state them "
    "(video_title, surgery, transcript). Be specific: 'retrosigmoid resection "
    "of a vestibular schwannoma', not 'an otolaryngology procedure'. "
    "2) The transcript excerpt is narration overlapping this clip's own time "
    "window - use it to ground actions, anatomy, and instruments. If part of "
    "the transcript is clearly intro/outro boilerplate, ignore that part. "
    "3) NEVER invent anatomy, instruments, actions, or findings not present in "
    "the facts. If a fact is missing, say nothing about it. "
    "4) NEVER write generic filler: no 'this is a video segment', no mention "
    "of YouTube, no bare specialty label as the whole sentence. "
    "5) No preamble, no quotes, output only the sentences."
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
    ap.add_argument("--model", default=os.environ.get("SOVEREIGNEG_MODEL", "deepseek-v4-flash-0731"))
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
    ap.add_argument("--ids", default=None,
                    help="comma-separated embedding ids to redo (implies --force for those rows)")
    args = ap.parse_args()

    try:
        from openai import OpenAI
    except ImportError:
        print("pip install openai", file=sys.stderr)
        return 1
    try:
        from supabase import create_client
    except ImportError:
        print("pip install supabase", file=sys.stderr)
        return 1

    api_key = os.environ.get("SOVEREIGNEG_API_KEY")
    secret = os.environ.get("SUPABASE_SECRET_KEY")
    if not api_key:
        print("Set SOVEREIGNEG_API_KEY env var", file=sys.stderr)
        return 1
    if not secret:
        print("Set SUPABASE_SECRET_KEY env var (sb_secret_..., not the publishable key)",
              file=sys.stderr)
        return 1

    model_tag = "sovereigneg-" + args.model
    client = OpenAI(api_key=api_key, base_url=BASE_URL)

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

    sb = create_client(SUPABASE_URL, secret)
    print("supabase connected, model_tag =", model_tag)

    q = (sb.table("embeddings")
         .select("id,caption,phase_name,phase,step,label,specialty,video_id,start_s,end_s,data")
         .not_.is_("caption", "null").neq("caption", ""))
    if not args.force:
        q = q.or_("caption_detailed.is.null,caption_detailed.eq.")
    if args.source:
        q = q.eq("source", args.source)
    if args.corpus:
        q = q.eq("corpus", args.corpus)
    limit = 100000 if args.all else args.max
    if args.ids:
        want = [i.strip() for i in args.ids.split(",") if i.strip()]
        rows = []
        for i in range(0, len(want), 100):
            rows += (sb.table("embeddings")
                     .select("id,caption,phase_name,phase,step,label,specialty,video_id,start_s,end_s,data")
                     .in_("id", want[i:i + 100]).execute().data or [])
    else:
        rows = q.order("id").limit(limit).execute().data or []

    vids = list({r["video_id"] for r in rows if r.get("video_id")})
    title_by_vid: dict = {}
    if vids:
        for o in (sb.table("embedding_videos")
                  .select("video_id,video_title,surgery_name")
                  .in_("video_id", vids).execute().data or []):
            title_by_vid[o.get("video_id") or ""] = o
        for o in (sb.table("embedding_videos")
                  .select("id,video_title,surgery_name")
                  .in_("id", vids).execute().data or []):
            title_by_vid.setdefault(o.get("id"), o)

    todo = []
    transcripts: dict = {}  # video_id -> segments (fetched once per video)

    def transcript_slice(vid, start_s, end_s, pad=8.0, max_chars=900):
        if vid not in transcripts:
            r = (sb.table("video_transcripts").select("segments")
                 .eq("video_id", vid).limit(1).execute().data or [])
            transcripts[vid] = (r[0].get("segments") or []) if r else []
        segs = transcripts.get(vid) or []
        if start_s is None or end_s is None:
            picked = segs[:6]  # no timing: fall back to the opening narration
        else:
            picked = [s for s in segs
                      if (s.get("t0", 1e9) < end_s + pad and s.get("t1", -1e9) > start_s - pad)]
            picked = picked[:8]
        txt = " ".join((s.get("text") or "").strip() for s in picked).strip()
        return txt[:max_chars] if len(txt) > 40 else ""

    for o in rows:
        cap = (o.get("caption") or "").strip()
        if not cap:
            continue
        vid = o.get("video_id") or ""
        t = title_by_vid.get(vid, {})
        facts = {
            "phase": o.get("phase_name") or (str(o["phase"]) if o.get("phase") is not None else None),
            "step": o.get("step"), "label": o.get("label"),
            "specialty": o.get("specialty"),
            "surgery": t.get("surgery_name"), "video_title": t.get("video_title"),
            "caption": cap,
        }
        if vid:
            facts["transcript"] = transcript_slice(vid, o.get("start_s"), o.get("end_s"))
        todo.append((o["id"], {k: v for k, v in facts.items() if v}))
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
        for attempt in range(3):
            try:
                sb.table("embeddings").update({
                    "caption_detailed": txt, "caption_model": model_tag,
                    "caption_source": "sovereigneg-" + args.model,
                }).eq("id", doc_id).execute()
                break
            except Exception as e:
                if attempt == 2:
                    raise
                time.sleep(2 * (attempt + 1))
        cached_total += cached or 0
        out.write(json.dumps({"id": doc_id, "caption_detailed": txt}) + "\n")
        out.flush()
        done += 1
        if done % 25 == 0:
            print("expanded %d/%d (fail %d, cached_tokens %d)"
                  % (done, len(todo), fail, cached_total))
        time.sleep(args.sleep)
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
            r = (sb.table("embeddings").select("caption,caption_detailed")
                 .eq("id", o["id"]).limit(1).execute().data or [{}])[0]
            print("ORIG:", (r.get("caption") or "")[:120])
            print("NEW :", (r.get("caption_detailed") or o["caption_detailed"])[:260])
            print("-" * 60)
            n += 1
            if n >= args.qa:
                break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
