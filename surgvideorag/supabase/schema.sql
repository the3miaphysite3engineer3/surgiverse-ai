-- SurgiVerse SurgVideoRAG Firestore -> Supabase schema.
-- Run with a direct Postgres connection (psql / migrate.py).
-- Notes:
--   * embedding Vectors -> pgvector vector(1024), cosine HNSW (app uses
--     dot() on L2-normalized vectors = cosine).
--   * vec_f32_b64 is NOT copied (byte-derivable from the vector column).
--   * every table also keeps a `data` jsonb full-fidelity copy MINUS the
--     vector payload, so no metadata is lost to schema drift.

create extension if not exists vector;

-- ---------- retrieval core ----------
create table if not exists embeddings (
  id                text primary key,
  clip_id           text,
  source            text,
  corpus            text,
  video_id          text,
  start_s           double precision,
  end_s             double precision,
  caption           text,
  caption_detailed  text,
  caption_model     text,
  caption_source    text,
  auto_caption      text,
  phase             double precision,
  phase_name        text,
  step              text,
  label             text,
  split             text,
  specialty         text,
  thumb_url         text,
  evidence_n_frames integer,
  dim               integer,
  embedding_model   text,
  embedding         vector(1024),
  ssgqa_keyframes   jsonb,
  ssgqa_n           integer,
  uploaded_at       timestamptz,
  vector_attached_at timestamptz,
  data              jsonb default '{}'::jsonb
);
create index if not exists embeddings_corpus_idx on embeddings (corpus);
create index if not exists embeddings_video_idx on embeddings (video_id);
create index if not exists embeddings_source_idx on embeddings (source);
create index if not exists embeddings_vec_hnsw on embeddings
  using hnsw (embedding vector_cosine_ops);

create table if not exists embedding_videos (
  id              text primary key,
  video_id        text,
  corpus          text,
  specialty       text,
  clip_count      integer,
  duration_s      double precision,
  split           text,
  video_title     text,
  surgery_name    text,
  embedding_model text,
  dim             integer,
  embedding       vector(1024),
  uploaded_at     timestamptz,
  data            jsonb default '{}'::jsonb
);
create index if not exists embedding_videos_corpus_idx on embedding_videos (corpus);

create table if not exists embedding_runs (
  run_id          text primary key,
  source          text,
  collection      text,
  corpus          text,
  embedding_model text,
  count           integer,
  notes           text,
  created_at      timestamptz,
  data            jsonb default '{}'::jsonb
);

-- ---------- legacy surgmotion banks ----------
create table if not exists surgmotion_clips (
  id                text primary key,
  video             text,
  kind              text,
  dataset           text,
  index             integer,
  start_s           double precision,
  end_s             double precision,
  duration_s        double precision,
  dim               integer,
  model             text,
  l2_normalized     boolean,
  anatomy           jsonb,
  tools             jsonb,
  sample_questions  jsonb,
  num_annotation_files integer,
  annotation_stem_min  text,
  annotation_stem_max  text,
  qa_dir            text,
  source_file       text,
  embedding         vector(1024),
  updated_at        timestamptz,
  data              jsonb default '{}'::jsonb
);
create index if not exists surgmotion_clips_vec_hnsw on surgmotion_clips
  using hnsw (embedding vector_cosine_ops);

create table if not exists surgmotion_entities (
  id            text primary key,
  video         text,
  kind          text,
  dataset       text,
  index         integer,
  start_s       double precision,
  end_s         double precision,
  duration_s    double precision,
  dim           integer,
  model         text,
  l2_normalized boolean,
  source_file   text,
  embedding     vector(1024),
  updated_at    timestamptz,
  data          jsonb default '{}'::jsonb
);
create index if not exists surgmotion_entities_vec_hnsw on surgmotion_entities
  using hnsw (embedding vector_cosine_ops);

-- ---------- app state ----------
create table if not exists video_transcripts (
  video_id    text primary key,
  corpus      text,
  lang        text,
  source      text,
  model       text,
  n_segments  integer,
  segments    jsonb,
  data        jsonb default '{}'::jsonb
);

create table if not exists validation_tasks (
  id                text primary key,
  backend           text,
  kind              text,
  storage_path      text,
  r2_key            text,
  r2_url            text,
  file_name         text,
  file_bytes        bigint,
  query_t_s         double precision,
  clip_start_s      double precision,
  clip_end_s        double precision,
  note              text,
  surgery_video_id  text,
  surgery_name      text,
  validator         text,
  validator_email   text,
  validator_role    text,
  source            text,
  status            text,
  created_at        timestamptz,
  data              jsonb default '{}'::jsonb
);

-- ---------- small / irregular collections: full-fidelity jsonb ----------
create table if not exists tester_feedback (
  id   text primary key,
  data jsonb not null default '{}'::jsonb
);

create table if not exists users (
  id   text primary key,
  data jsonb not null default '{}'::jsonb
);

create table if not exists todos (
  id   text primary key,
  data jsonb not null default '{}'::jsonb
);
