import json, base64
from google.oauth2 import service_account
from google.cloud import firestore

SA = r"C:\Users\HP DRAGONFLY\Downloads\SurgiVerse\ai\.openclaw\tmp\fsa_dataset\serviceAccount.json"
OUT = r"C:\Users\HP DRAGONFLY\Downloads\SurgiVerse\ai\firestore_counts.json"

COLLECTIONS = ["embedding_runs","embedding_videos","embeddings","surgmotion_clips",
  "surgmotion_entities","tester_feedback","todos","users","validation_tasks","video_transcripts"]

creds = service_account.Credentials.from_service_account_file(SA)
db = firestore.Client(credentials=creds, project="surgivideorag")

result = {"counts": {}, "embeddings_sample": []}
for col in COLLECTIONS:
    q = db.collection(col)
    agg = q.count().get()
    n = agg[0][0].value if agg else 0
    result["counts"][col] = n
    print(f"{col}: {n}", flush=True)

samples = list(db.collection("embeddings").limit(3).stream())
for d in samples:
    data = d.to_dict() or {}
    info = {"id": d.id, "fields": sorted(data.keys())}
    for f in ("caption_detailed","vec_f32_b64","embedding"):
        v = data.get(f, None)
        if v is None:
            info[f] = {"present": False}
        elif isinstance(v, str):
            entry = {"present": True, "type": "str", "len": len(v)}
            if f == "vec_f32_b64":
                try:
                    raw = base64.b64decode(v)
                    entry["decoded_bytes"] = len(raw)
                    entry["decoded_floats"] = len(raw)//4
                except Exception as e:
                    entry["decode_error"] = str(e)
            else:
                entry["preview"] = v[:200]
            info[f] = entry
        elif isinstance(v, list):
            info[f] = {"present": True, "type": "list", "len": len(v), "preview": v[:5]}
        else:
            info[f] = {"present": True, "type": type(v).__name__}
    sizes = {}
    for k, v in data.items():
        try:
            if isinstance(v, str) and len(v) > 100:
                sizes[k] = len(v)
            elif isinstance(v, list) and v and isinstance(v[0], (int, float)):
                sizes[k] = len(v)
        except Exception:
            pass
    info["vector_field_sizes"] = sizes
    result["embeddings_sample"].append(info)
    print(json.dumps(info)[:1500], flush=True)

with open(OUT, "w") as f:
    json.dump(result, f, indent=2)
print("WROTE " + OUT, flush=True)
