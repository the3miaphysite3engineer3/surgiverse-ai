-- Supabase cutover part 2: writes table, RLS mirror of firestore.rules,
-- server-side vector retrieval (replaces in-browser dot() over base64).
--
-- Posture mirror (pilot): catalog tables public-read; feedback/tasks/
-- validations/users insert+update open, no deletes. NOTE: unlike Firestore
-- rules, this does not enforce per-user scoping (no Supabase Auth in the
-- app — Firebase Auth gates the UI). Tighten with Supabase Auth or a
-- write-proxy before opening the URL beyond the pilot group.

-- ---------- doctor/tester results (auto-created by Firestore before) ----------
create table if not exists clinical_validations (
  id                  text primary key default gen_random_uuid()::text,
  query_clip_id       text,
  result_clip_id      text,
  rating              text,
  comment             text,
  validator           text,
  validator_email     text,
  validator_role      text,
  source              text,
  status              text,
  stage               text,
  query_thumb         text,
  result_thumb        text,
  similarity          double precision,
  answer              text,
  answer_model        text,
  answer_usage        jsonb,
  prompt              text,
  context_clip_ids    jsonb,
  context_text        text,
  frame_descriptions  text,
  approved_from_tester text,
  approvedby          text,
  createdat           timestamptz default now()
);
create index if not exists clinical_validations_query_idx on clinical_validations (query_clip_id);
create index if not exists clinical_validations_created_idx on clinical_validations (createdat desc);

-- ---------- server timestamps where the client used serverTimestamp() ----------
alter table validation_tasks alter column created_at set default now();
alter table embedding_runs alter column created_at set default now();

-- ---------- RLS (mirror pilot posture) ----------
alter table embeddings enable row level security;
alter table embedding_videos enable row level security;
alter table embedding_runs enable row level security;
alter table surgmotion_clips enable row level security;
alter table surgmotion_entities enable row level security;
alter table video_transcripts enable row level security;
alter table todos enable row level security;
alter table tester_feedback enable row level security;
alter table users enable row level security;
alter table validation_tasks enable row level security;
alter table clinical_validations enable row level security;

do $$
declare t text;
begin
  foreach t in array array['embeddings','embedding_videos','embedding_runs','surgmotion_clips','surgmotion_entities','video_transcripts','todos'] loop
    execute format('drop policy if exists public_read on %I', t);
    execute format('create policy public_read on %I for select using (true)', t);
  end loop;
  foreach t in array array['tester_feedback','users','validation_tasks','clinical_validations'] loop
    execute format('drop policy if exists pilot_read on %I', t);
    execute format('create policy pilot_read on %I for select using (true)', t);
    execute format('drop policy if exists pilot_insert on %I', t);
    execute format('create policy pilot_insert on %I for insert with check (true)', t);
    execute format('drop policy if exists pilot_update on %I', t);
    execute format('create policy pilot_update on %I for update using (true)', t);
  end loop;
  execute 'drop policy if exists todos_write on todos';
  execute 'create policy todos_write on todos for all using (true) with check (true)';
end $$;

-- ---------- server-side vector retrieval ----------
-- match by stored clip id (Firestore-clip queries). Returns display
-- metadata WITHOUT the vector; client merges into its bank by id.
create or replace function match_clips_by_id(
  q_id text, k int default 5,
  corpora text[] default null,
  exclude_video text default null,
  scope_mode text default 'all',
  scope_ref text default null
)
returns table (
  id text, clip_id text, corpus text, video_id text,
  start_s double precision, end_s double precision,
  caption text, caption_detailed text, auto_caption text,
  phase double precision, phase_name text, step text, label text,
  split text, specialty text, thumb_url text,
  evidence_n_frames integer, ssgqa_keyframes jsonb, ssgqa_n integer,
  score double precision
)
language sql stable as $$
  with q as (select embedding as qv from embeddings where id = q_id limit 1)
  select e.id, e.clip_id, e.corpus, e.video_id, e.start_s, e.end_s,
    e.caption, e.caption_detailed, e.auto_caption,
    e.phase, e.phase_name, e.step, e.label, e.split, e.specialty,
    e.thumb_url, e.evidence_n_frames, e.ssgqa_keyframes, e.ssgqa_n,
    (1 - (e.embedding <=> (select qv from q))) as score
  from embeddings e
  where e.id <> q_id
    and (corpora is null or e.corpus = any (corpora))
    and (exclude_video is null or e.video_id <> exclude_video)
    and (scope_mode <> 'corpus' or scope_ref is null or e.corpus = scope_ref)
    and (scope_mode <> 'surgery' or scope_ref is null or e.video_id = scope_ref)
  order by e.embedding <=> (select qv from q)
  limit k;
$$;

-- match by raw 1024-d vector (on-device WebGPU queries). q_vec as text '[...]'.
create or replace function match_clips_by_vector(
  q_vec text, k int default 5,
  corpora text[] default null,
  exclude_video text default null,
  scope_mode text default 'all',
  scope_ref text default null
)
returns table (
  id text, clip_id text, corpus text, video_id text,
  start_s double precision, end_s double precision,
  caption text, caption_detailed text, auto_caption text,
  phase double precision, phase_name text, step text, label text,
  split text, specialty text, thumb_url text,
  evidence_n_frames integer, ssgqa_keyframes jsonb, ssgqa_n integer,
  score double precision
)
language sql stable as $$
  select e.id, e.clip_id, e.corpus, e.video_id, e.start_s, e.end_s,
    e.caption, e.caption_detailed, e.auto_caption,
    e.phase, e.phase_name, e.step, e.label, e.split, e.specialty,
    e.thumb_url, e.evidence_n_frames, e.ssgqa_keyframes, e.ssgqa_n,
    (1 - (e.embedding <=> q_vec::vector)) as score
  from embeddings e
  where (corpora is null or e.corpus = any (corpora))
    and (exclude_video is null or e.video_id <> exclude_video)
    and (scope_mode <> 'corpus' or scope_ref is null or e.corpus = scope_ref)
    and (scope_mode <> 'surgery' or scope_ref is null or e.video_id = scope_ref)
  order by e.embedding <=> q_vec::vector
  limit k;
$$;
