import os
from qdrant_client import QdrantClient
from datetime import datetime

QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")
FEEDBACK_COLLECTION = "feedback_logs"

def log_feedback(payload):
    with open("feedback_log.txt", "a") as f:
        f.write(
            f"[{datetime.now().isoformat()}] {payload.feedback.upper()} | "
            f"{payload.query} -> {payload.response[:60]}... | "
            f"fingerprint: {payload.fingerprint} | source: {payload.source or 'unknown'}\n"
        )

def mark_validated(fingerprint: str):
    client = QdrantClient(url=QDRANT_URL)

    # Optional: Check if point exists
    try:
        client.set_payload(
            collection_name=FEEDBACK_COLLECTION,
            payload={"validated": True},
            points=[fingerprint]
        )
        print(f"[mark_validated] Updated validated=True for: {fingerprint}")
    except Exception as e:
        print(f"[mark_validated] Error setting payload: {e}")
