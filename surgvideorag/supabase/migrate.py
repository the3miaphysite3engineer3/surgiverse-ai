"""Firestore (surgivideorag) -> Supabase Postgres, full transfer.

Tables/columns: see supabase/schema.sql (apply it first via psql).
Vectors: Firestore Vector -> pgvector literal. vec_f32_b64 is dropped
(byte-derivable from the vector); `data` jsonb keeps everything else.

Usage:
  set DATABASE_URL=postgresql://postgres:<DB_PASSWORD>@db.aqjwzhvguijyhjvkagzw.supabase.co:5432/postgres
  python migrate.py            # dry run: counts + transform preview
  python migrate.py --apply    # write (upsert by id, resume-safe)
Needs: pip install firebase-admin psycopg[binary]
"""
import argparse
import datetime
import json
import os
import sys

TABLES = ["embedding_runs", "embedding_videos", "embeddings",
          "surgmotion_clips", "surgmotion_entities", "tester_feedback",
          "todos", "users", "validation_tasks", "video_transcripts"]


def conv(v):
    if isinstance(v, datetime.datetime):
        return v.isoformat()
    if isinstance(v, dict):
        return {k: conv(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [conv(x) for x in v]
    try:
        if type(v).__name__ == "Vector":
            return [float(x) for x in v]
    except Exception:
        pass
    if isinstance(v, bytes):
        return {"__bytes_len": len(v)}
    return v


def to_float(x, default=None):
    try:
        return float(x) if x is not None else default
    except (TypeError, ValueError):
        return default


def to_int(x, default=None):
    try:
        return int(x) if x is not None else default
    except (TypeError, ValueError):
        return default


def vec_lit(v):
    if not v:
        return None
    return "[" + ",".join(repr(float(x)) for x in v) + "]"


def rows_for(coll, docs):
    """ -> (columns, [tuples]) per collection. `data` excludes vector payloads."""
    out = []
    for doc_id, o in docs:
        data = {k: conv(v) for k, v in o.items()
                if k not in ("embedding", "vec_f32_b64")}
        data_json = json.dumps(data, ensure_ascii=False)
        emb = vec_lit(o.get("embedding"))
        if coll == "embeddings":
            out.append((doc_id, o.get("clip_id"), o.get("source"), o.get("corpus"),
                        o.get("video_id"), to_float(o.get("start_s")), to_float(o.get("end_s")),
                        o.get("caption"), o.get("caption_detailed"), o.get("caption_model"),
                        o.get("caption_source"), o.get("auto_caption"),
                        to_float(o.get("phase")), o.get("phase_name"), o.get("step"),
                        o.get("label"), o.get("split"), o.get("specialty"),
                        o.get("thumb_url"), to_int(o.get("evidence_n_frames")),
                        to_int(o.get("dim")), o.get("embedding_model"), emb,
                        json.dumps(conv(o.get("ssgqa_keyframes")) ) if o.get("ssgqa_keyframes") else None,
                        to_int(o.get("ssgqa_n")),
                        conv(o.get("uploaded_at")), conv(o.get("vector_attached_at")),
                        data_json))
        elif coll == "embedding_videos":
            out.append((doc_id, o.get("video_id"), o.get("corpus"), o.get("specialty"),
                        to_int(o.get("clip_count")), to_float(o.get("duration_s")),
                        o.get("split"), o.get("video_title"), o.get("surgery_name"),
                        o.get("embedding_model"), to_int(o.get("dim")), emb,
                        conv(o.get("uploaded_at")), data_json))
        elif coll == "embedding_runs":
            out.append((o.get("run_id", doc_id), o.get("source"), o.get("collection"),
                        o.get("corpus"), o.get("embedding_model"), to_int(o.get("count")),
                        o.get("notes"), conv(o.get("created_at")), data_json))
        elif coll == "surgmotion_clips":
            out.append((doc_id, o.get("video"), o.get("kind"), o.get("dataset"),
                        to_int(o.get("index")), to_float(o.get("start_s")),
                        to_float(o.get("end_s")), to_float(o.get("duration_s")),
                        to_int(o.get("dim")), o.get("model"),
                        o.get("l2_normalized") in (True, "True", "true", 1),
                        json.dumps(conv(o.get("anatomy"))), json.dumps(conv(o.get("tools"))),
                        json.dumps(conv(o.get("sample_questions"))),
                        to_int(o.get("num_annotation_files")),
                        o.get("annotation_stem_min"), o.get("annotation_stem_max"),
                        o.get("qa_dir"), o.get("source_file"), emb,
                        conv(o.get("updated_at")), data_json))
        elif coll == "surgmotion_entities":
            out.append((doc_id, o.get("video"), o.get("kind"), o.get("dataset"),
                        to_int(o.get("index")), to_float(o.get("start_s")),
                        to_float(o.get("end_s")), to_float(o.get("duration_s")),
                        to_int(o.get("dim")), o.get("model"),
                        o.get("l2_normalized") in (True, "True", "true", 1),
                        o.get("source_file"), emb, conv(o.get("updated_at")), data_json))
        elif coll == "video_transcripts":
            out.append((o.get("video_id", doc_id), o.get("corpus"), o.get("lang"),
                        o.get("source"), o.get("model"), to_int(o.get("n_segments")),
                        json.dumps(conv(o.get("segments"))), data_json))
        elif coll == "validation_tasks":
            out.append((doc_id, o.get("backend"), o.get("kind"), o.get("storage_path"),
                        o.get("r2_key"), o.get("r2_url"), o.get("file_name"),
                        to_int(o.get("file_bytes")), to_float(o.get("query_t_s")),
                        o.get("note"), o.get("surgery_video_id"), o.get("surgery_name"),
                        o.get("validator"), o.get("validator_email"),
                        o.get("validator_role"), o.get("source"), o.get("status"),
                        conv(o.get("createdAt")), data_json))
        else:  # tester_feedback, users, todos
            out.append((doc_id, data_json))
    return out


COLS = {
    "embeddings": "(id,clip_id,source,corpus,video_id,start_s,end_s,caption,caption_detailed,caption_model,caption_source,auto_caption,phase,phase_name,step,label,split,specialty,thumb_url,evidence_n_frames,dim,embedding_model,embedding,ssgqa_keyframes,ssgqa_n,uploaded_at,vector_attached_at,data)",
    "embedding_videos": "(id,video_id,corpus,specialty,clip_count,duration_s,split,video_title,surgery_name,embedding_model,dim,embedding,uploaded_at,data)",
    "embedding_runs": "(run_id,source,collection,corpus,embedding_model,count,notes,created_at,data)",
    "surgmotion_clips": "(id,video,kind,dataset,index,start_s,end_s,duration_s,dim,model,l2_normalized,anatomy,tools,sample_questions,num_annotation_files,annotation_stem_min,annotation_stem_max,qa_dir,source_file,embedding,updated_at,data)",
    "surgmotion_entities": "(id,video,kind,dataset,index,start_s,end_s,duration_s,dim,model,l2_normalized,source_file,embedding,updated_at,data)",
    "video_transcripts": "(video_id,corpus,lang,source,model,n_segments,segments,data)",
    "validation_tasks": "(id,backend,kind,storage_path,r2_key,r2_url,file_name,file_bytes,query_t_s,note,surgery_video_id,surgery_name,validator,validator_email,validator_role,source,status,created_at,data)",
    "tester_feedback": "(id,data)",
    "users": "(id,data)",
    "todos": "(id,data)",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true")
    ap.add_argument("--sa", default="surgivideorag-vs-surgmotion/surgVideoRAG-firebase/serviceAccount.json")
    ap.add_argument("--only", default="")
    args = ap.parse_args()

    import firebase_admin
    from firebase_admin import credentials, firestore
    firebase_admin.initialize_app(credentials.Certificate(args.sa))
    fdb = firestore.client()

    wanted = [t for t in TABLES if not args.only or t == args.only]
    dump = {}
    for coll in wanted:
        docs = [(d.id, d.to_dict()) for d in fdb.collection(coll).stream()]
        dump[coll] = rows_for(coll, docs)
        print(f"{coll}: {len(docs)} docs -> {len(dump[coll])} rows", flush=True)
    if not args.apply:
        print("DRY RUN — pass --apply with DATABASE_URL set to write")
        return 0

    import psycopg
    dsn = os.environ.get("DATABASE_URL")
    if not dsn:
        print("Set DATABASE_URL first (postgresql://postgres:<pw>@db.aqjwzhvguijyhjvkagzw.supabase.co:5432/postgres)")
        return 1
    with psycopg.connect(dsn) as conn:
        for coll in wanted:
            rows = dump[coll]
            if not rows:
                continue
            ncols = len(rows[0])
            placeholders = "(" + ",".join(["%s"] * ncols) + ")"
            with conn.cursor() as cur:
                for i in range(0, len(rows), 200):
                    chunk = rows[i:i + 200]
                    cur.execute(
                        f"INSERT INTO {coll} {COLS[coll]} VALUES " +
                        ",".join([placeholders] * len(chunk)) +
                        " ON CONFLICT (id) DO UPDATE SET data = EXCLUDED.data"
                        if coll not in ("embedding_runs", "video_transcripts") else
                        f"INSERT INTO {coll} {COLS[coll]} VALUES " +
                        ",".join([placeholders] * len(chunk)) +
                        f" ON CONFLICT ({'run_id' if coll == 'embedding_runs' else 'video_id'}) DO UPDATE SET data = EXCLUDED.data",
                        [v for r in chunk for v in r])
            conn.commit()
            print(f"  {coll}: wrote {len(rows)}", flush=True)
        with conn.cursor() as cur:
            for coll in wanted:
                pk = {"embedding_runs": "run_id", "video_transcripts": "video_id"}.get(coll, "id")
                cur.execute(f"SELECT count(*) FROM {coll}")
                print(f"  verify {coll}: {cur.fetchone()[0]} rows (pk {pk})")
    print("DONE")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
