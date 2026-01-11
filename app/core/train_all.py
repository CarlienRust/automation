import os
from core.train_from_history import train_from_chat_logs
from core.train_from_txt import ingest_txt_documents
from qdrant_client import QdrantClient
from langchain_community.embeddings import HuggingFaceEmbeddings

QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

qdrant = QdrantClient(url=QDRANT_URL)
embedding_model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

if __name__ == "__main__":
    print("🧠 Running training pipeline...")
    chat_result = train_from_chat_logs()
    txt_result = ingest_txt_documents(qdrant, embedding_model)
    print(f"Chat training: {chat_result}")
    print(f"Text training: {txt_result}")
