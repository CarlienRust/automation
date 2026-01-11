from qdrant_client import QdrantClient
from qdrant_client.http.models import PointStruct, Filter, FieldCondition, MatchValue
from langchain_community.embeddings import HuggingFaceEmbeddings
from datetime import datetime
from tenacity import retry, stop_after_attempt, wait_exponential
import hashlib
import asyncpg

QDRANT_URL = "http://qdrant:6333"
COLLECTION_NAME = "chat_history_logs"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
POSTGRES_URL = "postgresql://rag_user:rag_pass@postgres/ragbot"

qdrant_client = QdrantClient(url=QDRANT_URL)
embedder = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

def is_finance_loan_query(query: str) -> bool:
    keywords = ["loan", "finance", "interest", "repayment", "credit", "budget", "debt"]
    return any(k in query.lower() for k in keywords)

def generate_fingerprint(text: str) -> str:
    return hashlib.md5(text.strip().lower().encode("utf-8")).hexdigest()

async def get_db_connection():
    return await asyncpg.connect(POSTGRES_URL)

def fetch_conversation_history(client_id: str, limit: int = 10, source: str = None):
    try:
        filters = Filter(must=[FieldCondition(key="client_id", match=MatchValue(value=client_id))])
        if source:
            filters.must.append(FieldCondition(key="source", match=MatchValue(value=source)))
        hits = qdrant_client.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=filters,
            limit=limit,
            with_payload=True
        )[0]
        return sorted([pt.payload for pt in hits if pt.payload.get("role") in ["user", "assistant"]], key=lambda x: x.get("timestamp", ""))
    except Exception as e:
        print(f"[fetch_conversation_history] Failed: {e}")
        return []

def fetch_latest_summary(client_id: str):
    try:
        filters = Filter(must=[
            FieldCondition(key="client_id", match=MatchValue(value=client_id)),
            FieldCondition(key="role", match=MatchValue(value="summary"))
        ])
        hits = qdrant_client.scroll(
            collection_name=COLLECTION_NAME,
            scroll_filter=filters,
            limit=1,
            with_payload=True
        )[0]
        return hits[0].payload.get("summary") if hits else None
    except Exception as e:
        print(f"[fetch_latest_summary] Failed: {e}")
        return None

async def store_turn(client_id: str, role: str, query: str, response: str = None, feedback: str = None, source: str = None, location: str = None, persona: str = None):
    try:
        if role == "user" and not is_finance_loan_query(query):
            return

        content = query if role == "user" else response
        fingerprint = generate_fingerprint(content or "")
        vector = embedder.embed_query(content or "")
        payload = {
            "client_id": client_id,
            "role": role,
            "query": query if role == "user" else None,
            "response": response if role == "assistant" else None,
            "timestamp": datetime.utcnow().isoformat(),
            "fingerprint": fingerprint,
            "feedback": feedback,
            "validated": feedback == "up" if feedback else False,
            "source": source if role == "assistant" else None,
            "location": location,
            "persona": persona
        }

        qdrant_client.upsert(
            collection_name=COLLECTION_NAME,
            points=[
                PointStruct(id=fingerprint, vector=vector, payload=payload)
            ]
        )

        if role == "assistant":
            conn = await get_db_connection()
            try:
                await conn.execute(
                    """
                    INSERT INTO chat_logs (client_id, location, persona, query, response, source, timestamp)
                    VALUES ($1, $2, $3, $4, $5, $6, $7)
                    """,
                    client_id, location, persona, query, response, source, datetime.utcnow()
                )
            finally:
                await conn.close()

    except Exception as e:
        print(f"[store_turn] Failed to upsert turn: {e}")
        raise

async def store_summary(client_id: str, summary_text: str):
    try:
        vector = embedder.embed_query(summary_text)
        payload = {
            "client_id": client_id,
            "role": "summary",
            "summary": summary_text,
            "timestamp": datetime.utcnow().isoformat(),
            "fingerprint": generate_fingerprint(summary_text)
        }
        qdrant_client.upsert(
            collection_name=COLLECTION_NAME,
            points=[
                PointStruct(id=payload["fingerprint"], vector=vector, payload=payload)
            ]
        )
        print(f"[store_summary] Summary stored for client_id: {client_id}")
    except Exception as e:
        print(f"[store_summary] Failed: {e}")
