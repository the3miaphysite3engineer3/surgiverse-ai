# supabase/

Firestore -> Supabase migration and schema for the retrieval store.

| File | Purpose |
|---|---|
| `schema.sql` | Full schema: `embeddings` table (pgvector `vector(1024)`, cosine HNSW index `embeddings_vec_hnsw`), full-fidelity `data` jsonb copy minus vector payloads |
| `cutover.sql` | Cutover helpers: `match_clips_by_vector` / `match_clips_by_id` retrieval RPCs |
| `cutover-auth.sql` | Auth-related cutover statements |
| `migrate.py` | Firestore -> Supabase transfer. Dry run by default (`python migrate.py`); `--apply` upserts by id, resume-safe. Reads `DATABASE_URL` |

Notes:
- App-side similarity uses `dot()` on L2-normalised vectors (equivalent to cosine).
- `vec_f32_b64` is intentionally not migrated (byte-derivable from `vector`).
- **Known issue:** the HNSW index `embeddings_vec_hnsw` under-returns on the
  `cholect45-ssgqa` corpus (k=100 -> 4 rows). The benchmark harness bypasses it
  with exact local cosine; production should run
  `REINDEX INDEX embeddings_vec_hnsw;` in the Supabase SQL editor.
