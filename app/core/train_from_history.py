import os
import uuid
import hashlib
from collections import defaultdict
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, Filter, FieldCondition, MatchValue
from langchain_community.embeddings import HuggingFaceEmbeddings
from datetime import datetime

QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "loan_knowledgebase")
CHAT_HISTORY_COLLECTION = os.getenv("CHAT_HISTORY_COLLECTION", "chat_history_logs")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

qdrant_client = QdrantClient(url=QDRANT_URL)
embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

def hash_qa_pair(query: str, response: str) -> str:
    return hashlib.md5((query.strip() + response.strip()).lower().encode("utf-8")).hexdigest()

def is_high_quality_answer(response: str) -> bool:
    if len(response.split()) < 30:
        return False
    common_phrases = ["you can", "to apply", "we recommend", "make sure", "typically"]
    return any(phrase in response.lower() for phrase in common_phrases)

def train_from_chat_logs(batch_size=20, max_pairs=1000):
    try:
        chat_docs, _ = qdrant_client.scroll(
            collection_name=CHAT_HISTORY_COLLECTION,
            scroll_filter=Filter(must=[
                FieldCondition(key="role", match=MatchValue(value="assistant")),
                FieldCondition(key="validated", match=MatchValue(value=True)),
                FieldCondition(key="feedback", match=MatchValue(value="up"))
            ]),
            limit=max_pairs,
            with_payload=True
        )

        unique_fingerprints = set()
        qa_pairs = []

        for doc in chat_docs:
            payload = doc.payload
            fingerprint = payload.get("fingerprint")
            client_id = payload.get("client_id", "unknown")
            response = payload.get("response")
            ts = payload.get("timestamp", "")

            user_docs = qdrant_client.scroll(
                collection_name=CHAT_HISTORY_COLLECTION,
                scroll_filter=Filter(must=[
                    FieldCondition(key="role", match=MatchValue(value="user")),
                    FieldCondition(key="client_id", match=MatchValue(value=client_id)),
                    FieldCondition(key="timestamp", range={"lte": ts})
                ]),
                limit=1,
                with_payload=True
            )[0]

            if not user_docs:
                continue

            query = user_docs[0].payload.get("query")
            if not query or not is_high_quality_answer(response):
                continue

            if fingerprint in unique_fingerprints:
                continue
            exists = qdrant_client.scroll(
                collection_name=COLLECTION_NAME,
                scroll_filter=Filter(must=[
                    FieldCondition(key="fingerprint", match=MatchValue(value=fingerprint))
                ]),
                limit=1
            )[0]
            if exists:
                continue

            unique_fingerprints.add(fingerprint)
            qa_pairs.append({
                "query": query,
                "response": response,
                "fingerprint": fingerprint,
                "metadata": {
                    "category": "faq",
                    "client_id": client_id,
                    "location": payload.get("location", "system"),
                    "persona": payload.get("persona", "system"),
                    "timestamp": ts,
                    "source": "chat_history",
                    "validated": True
                }
            })

        inserted_count = 0
        for i in range(0, len(qa_pairs), batch_size):
            batch = qa_pairs[i:i + batch_size]
            texts = [f"Q: {b['query']}\nA: {b['response']}" for b in batch]
            vectors = embedding_model.embed_documents(texts)

            points = [
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vec,
                    payload={
                        **entry["metadata"],
                        "query": entry["query"],
                        "response": entry["response"],
                        "fingerprint": entry["fingerprint"]
                    }
                )
                for entry, vec in zip(batch, vectors)
            ]

            qdrant_client.upsert(collection_name=COLLECTION_NAME, points=points)
            inserted_count += len(batch)

        print(f"✅ Inserted {inserted_count} high-quality, deduplicated Q&A pairs.")
        return {"status": "success", "pairs": inserted_count}

    except Exception as e:
        print(f"Error during retraining: {str(e)}")
        return {"status": "error", "detail": str(e)}
