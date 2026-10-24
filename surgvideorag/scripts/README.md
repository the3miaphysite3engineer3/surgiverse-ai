# scripts/

Ingestion and data-tooling scripts. All run against the live Supabase project
and/or the SovereignEG API; keys come from env vars (`SUPABASE_SECRET_KEY`,
`SOVEREIGNEG_API_KEY`) or `config/secrets/`.

| Script | Purpose |
|---|---|
| `ingest_cholect45_ssgqa.py` | Builds the benchmark retrieval bank from the public CholecT45 zip: downloads frames (RemoteZip), filters junk frames (brightness < 12/255), embeds 64-frame clips with SurgMotion-ViT-L on CUDA, captions with a vision model, links SSG-QA keyframes. Supports `--vids`, `--max-clips`, `--apply` (dry-run by default), resume-safe |
| `ssgqa_link_clips.py` | Links SSG-QA keyframe QA strings to bank clips |
| `cholect45_download_kaggle.py` | Kaggle-side dataset download helper |
| `caption_rewrite_sovereigneg.py` | Caption rewrite via SovereignEG chat completions (direct Postgres) |
| `caption_rewrite_sovereigneg_rest.py` | Same via Supabase REST (works where direct Postgres/IPv6 fails); tracks progress per row |
| `caption_rewrite_api.py` | Earlier caption rewrite variant |
| `build_deck.js` | Deck-building helper |

Typical usage:

```powershell
# ingest 6 more train videos into the bank (dry run, then apply)
python -u ingest_cholect45_ssgqa.py --vids VID13,VID14,VID15 --max-clips 6
python -u ingest_cholect45_ssgqa.py --vids VID13,VID14,VID15 --max-clips 6 --apply

# rewrite captions missing caption_detailed (REST variant)
python -u caption_rewrite_sovereigneg_rest.py --limit 50
```

Current state: bank = 252 clips / 43 train videos; caption rewrite outstanding
on cholec80 (2,913) + m2cai16-workflow (1,311) + cholect50 (53).
