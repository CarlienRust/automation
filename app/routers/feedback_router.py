from typing import Optional
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.http.models import PointStruct
from langchain_community.embeddings import HuggingFaceEmbeddings
import requests
import hashlib
from datetime import datetime
from core.validation_utils import log_feedback, mark_validated

router = APIRouter()

# --- Qdrant setup ---
qdrant_client = QdrantClient(url="http://qdrant:6333")
FEEDBACK_COLLECTION = "feedback_logs"
RETRAINING_COLLECTION = "retraining_queue"
N8N_WEBHOOK_URL = "http://n8n.dontgetbroke.com/webhook-test/retraining_queue"

# --- Embedding model ---
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

# --- Request schema ---
class FeedbackPayload(BaseModel):
    fingerprint: Optional[str] = None
    client_id: str
    query: str
    response: str
    feedback: str  # Must be "up" or "down"
    timestamp: Optional[str] = None
    source: Optional[str] = None

# --- Fingerprint generator ---
def generate_fingerprint(query: str, response: str) -> str:
    return hashlib.md5((query.strip() + response.strip()).lower().encode("utf-8")).hexdigest()

# --- Qdrant + N8N logging ---
def log_feedback_to_qdrant(payload: FeedbackPayload):
    fingerprint = payload.fingerprint or generate_fingerprint(payload.query, payload.response)
    vector = embeddings.embed_query(payload.query)

    log_entry = {
        "timestamp": payload.timestamp or datetime.utcnow().isoformat(),
        "client_id": payload.client_id,
        "query": payload.query,
        "response": payload.response,
        "feedback": payload.feedback,
        "fingerprint": fingerprint,
        "validated": payload.feedback == "up",
        "source": payload.source or "unknown",
        "role": "assistant"
    }

    try:
        # Insert into main feedback collection
        qdrant_client.upsert(
            collection_name=FEEDBACK_COLLECTION,
            points=[PointStruct(id=fingerprint, vector=vector, payload=log_entry)]
        )

        # If feedback is negative, also push to retraining queue and notify n8n
        if payload.feedback == "down":
            qdrant_client.upsert(
                collection_name=RETRAINING_COLLECTION,
                points=[PointStruct(id=fingerprint, vector=vector, payload={
                    **log_entry,
                    "validated": False
                })]
            )
            try:
                requests.post(N8N_WEBHOOK_URL, json=log_entry, timeout=5)
            except Exception as e:
                print(f"[FeedbackRouter] Failed to notify n8n: {e}")
    except Exception as e:
        print(f"[FeedbackRouter] Failed to log to Qdrant: {e}")

# --- API route ---
@router.post("/feedback")
async def feedback_endpoint(payload: FeedbackPayload):
    if payload.feedback not in ["up", "down"]:
        raise HTTPException(status_code=400, detail="Feedback must be 'up' or 'down'")

    try:
        log_feedback(payload)
        log_feedback_to_qdrant(payload)

        if payload.feedback == "up":
            fingerprint = payload.fingerprint or generate_fingerprint(payload.query, payload.response)
            mark_validated(fingerprint)

        return {"status": "Feedback received"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {e}")

@router.post("/mark_validated")
def api_mark_validated(payload: dict):
    try:
        fingerprint = payload.get("fingerprint")
        if not fingerprint:
            raise HTTPException(status_code=400, detail="Missing fingerprint")
        mark_validated(fingerprint)
        return {"status": "updated"}
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {e}")
