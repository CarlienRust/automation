# app/core/qdrant_init.py

from qdrant_client import QdrantClient
from qdrant_client.http.models import Distance, VectorParams

# Use this to match your embedding model (e.g. MiniLM = 384)
VECTOR_SIZE = 384

# Initialize Qdrant client once
client = QdrantClient(url="http://qdrant:6333")

def ensure_collections_exist():
    collections = {
        "loan_knowledgebase": "Loan FAQs and knowledge content",
        "chat_history_logs": "Chat session logs",
        "retaining_queue": "Queue for retaining bad responses"
    }

    for name, description in collections.items():
        if not client.collection_exists(name):
            print(f"✅ Creating Qdrant collection '{name}' ({description})...")
            client.create_collection(
                collection_name=name,
                vectors_config=VectorParams(size=VECTOR_SIZE, distance=Distance.COSINE)
            )
        else:
            print(f"ℹ️ Qdrant collection '{name}' already exists.")
