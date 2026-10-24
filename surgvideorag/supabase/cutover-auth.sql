-- Supabase Auth cutover: replace pilot-open policies with
-- authenticated-only (restores the old Firestore request.auth != null
-- posture now that the app signs in via Supabase Auth).
-- users rows are self-scoped: insert/update only your own id.

do $$
declare t text;
begin
  foreach t in array array['embeddings','embedding_videos','embedding_runs','surgmotion_clips','surgmotion_entities','video_transcripts','todos','tester_feedback','users','validation_tasks','clinical_validations'] loop
    execute format('drop policy if exists public_read on %I', t);
    execute format('drop policy if exists pilot_read on %I', t);
    execute format('drop policy if exists pilot_insert on %I', t);
    execute format('drop policy if exists pilot_update on %I', t);
    execute format('drop policy if exists todos_write on %I', t);
    execute format('drop policy if exists auth_read on %I', t);
    execute format('drop policy if exists auth_insert on %I', t);
    execute format('drop policy if exists auth_update on %I', t);
    execute format('drop policy if exists users_self_write on %I', t);
  end loop;
end $$;

do $$
declare t text;
begin
  -- catalog + history + todos: signed-in read
  foreach t in array array['embeddings','embedding_videos','embedding_runs','surgmotion_clips','surgmotion_entities','video_transcripts','todos','tester_feedback','validation_tasks','clinical_validations'] loop
    execute format('create policy auth_read on %I for select to authenticated using (true)', t);
  end loop;
  -- pilot writes: signed-in insert/update (feedback, validations, tasks, todos)
  foreach t in array array['tester_feedback','validation_tasks','clinical_validations','todos'] loop
    execute format('create policy auth_insert on %I for insert to authenticated with check (true)', t);
    execute format('create policy auth_update on %I for update to authenticated using (true)', t);
  end loop;
end $$;

-- users: signed-in can read roles; insert/update only your own row
drop policy if exists users_self_read on users;
create policy users_self_read on users for select to authenticated using (true);
drop policy if exists users_self_write on users;
create policy users_self_write on users for all to authenticated
  using (auth.uid()::text = id) with check (auth.uid()::text = id);
