import json
from datetime import datetime
from qdrant_client import QdrantClient
from langchain_community.embeddings import HuggingFaceEmbeddings
import hashlib
import asyncpg

QDRANT_URL = "http://qdrant:6333"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
POSTGRES_URL = "postgresql://rag_user:rag_pass@postgres/ragbot"

qdrant_client = QdrantClient(url=QDRANT_URL)
embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

def is_finance_loan_query(query: str) -> bool:
    finance_keywords = [
        "loan", "finance", "mortgage", "interest", "repayment", "credit",
        "debt", "banking", "investment", "savings", "financial", "budget"
    ]
    query_lower = query.lower()
    return any(keyword in query_lower for keyword in finance_keywords)

def generate_fingerprint(query: str, response: str) -> str:
    return hashlib.md5((query.strip() + response.strip()).lower().encode("utf-8")).hexdigest()

async def get_db_connection():
    return await asyncpg.connect(POSTGRES_URL)

async def log_interaction(query: str, response: str, score: float, docs: list, metadata: dict = None, feedback: str = None):
    if not is_finance_loan_query(query):
        return

    timestamp = datetime.utcnow().isoformat()
    fingerprint = generate_fingerprint(query, response)
    metadata = metadata or {}

    # Log to chat_log.jsonl
    log_entry = {
        "timestamp": timestamp,
        "query": query,
        "response": response,
        "score": score,
        "docs_used": [doc.metadata for doc in docs],
        "metadata": metadata,
        "fingerprint": fingerprint,
        "feedback": feedback,
        "validated": feedback == "up" if feedback else False
    }
    with open("chat_log.jsonl", "a") as f:
        f.write(json.dumps(log_entry) + "\n")

    # Log to PostgreSQL
    try:
        conn = await get_db_connection()
        try:
            await conn.execute(
                """
                INSERT INTO chat_logs (client_id, location, persona, query, response, source, timestamp)
                VALUES ($1, $2, $3, $4, $5, $6, $7)
                """,
                metadata.get("client_id"), metadata.get("location"), metadata.get("persona"),
                query, response, metadata.get("source", "unknown"), datetime.utcnow()
            )
        finally:
            await conn.close()
    except Exception as e:
        print(f"[log_interaction] PostgreSQL insert failed: {e}")
