r"""Backfill existing .npz embedding banks into Firebase Firestore.

Usage (from kaggle_push/):
    pip install firebase-admin
    python backfill_firestore.py --npz embeddings_dataset/surgmotion_embs.npz ^
        --source realemb-pilot --corpus cholect45-ssgqa
    python backfill_firestore.py --npz ../results_ent/surgmotion_ent_embs.npz ^
        --source ent-pilot --corpus ent-pilot-videos --specialty ent

Credentials (any one of):
    --credentials path\to\serviceAccount.json
    FIREBASE_SERVICE_ACCOUNT env var (JSON string or path)
    gcloud auth application-default login   (ADC)

Optional: --plan path/to/plan.json adds video/caption metadata per clip.
Without plan.json, video_id and [t0-t1) windows are parsed from clip ids.
"""
import argparse
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

from firebase_store import (  # noqa: E402
    build_rows_from_npz, upload_embeddings, write_run_summary)


def main():
    ap = argparse.ArgumentParser(
        description="Backfill npz embedding banks into Firestore.",
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--npz", required=True, help="path to surgmotion_*_embs.npz")
    ap.add_argument("--plan", default=None, help="plan.json with clips/queries metadata")
    ap.add_argument("--source", required=True, help="pipeline id, e.g. ent-pilot")
    ap.add_argument("--corpus", default=None, help="dataset tag, e.g. ent-full")
    ap.add_argument("--model", default="SurgMotion-vitl 64f meanpool L2")
    ap.add_argument("--collection", default="embeddings")
    ap.add_argument("--specialty", default=None, help="e.g. ent / laparoscopy")
    ap.add_argument("--split", default=None, help="e.g. train / test")
    ap.add_argument("--skip-existing", action="store_true",
                    help="skip clips already present in Firestore")
    ap.add_argument("--credentials", default=None,
                    help="service-account JSON path (or set FIREBASE_SERVICE_ACCOUNT / ADC)")
    a = ap.parse_args()

    if a.credentials:
        os.environ.setdefault("FIREBASE_SERVICE_ACCOUNT", a.credentials)

    extra = {}
    if a.specialty:
        extra["specialty"] = a.specialty
    if a.split:
        extra["split"] = a.split

    rows = build_rows_from_npz(a.npz, plan_path=a.plan, extra=extra or None)
    print(f"{len(rows)} embeddings loaded from {a.npz}")
    n = upload_embeddings(rows, collection=a.collection, source=a.source,
                          corpus=a.corpus, model=a.model,
                          skip_existing=a.skip_existing)
    rid = write_run_summary(source=a.source, count=n, collection=a.collection,
                            corpus=a.corpus, model=a.model,
                            notes="local backfill from npz")
    print("done:", n, "docs | run:", rid)


if __name__ == "__main__":
    main()
