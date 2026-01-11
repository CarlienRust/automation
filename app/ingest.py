import os
from uuid import uuid4
from langchain_community.document_loaders import DirectoryLoader, CSVLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores.qdrant import Qdrant
from qdrant_client import QdrantClient

# === Config ===
QDRANT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "loan_knowledgebase")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

def load_faq_csv(path="docs/faq.csv"):
    print("📥 Loading FAQ CSV...")
    loader = CSVLoader(file_path=path, csv_args={"delimiter": ","})
    return loader.load()

def load_text_docs(path="docs"):
    print("📥 Loading .txt files...")
    loader = DirectoryLoader(path, glob="**/*.txt")
    return loader.load()

def main():
    # Load both data sources
    csv_docs = load_faq_csv()
    text_docs = load_text_docs()
    docs = csv_docs + text_docs
    print(f"📄 Loaded {len(docs)} documents total.")

    # Chunk documents
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=50)
    chunks = splitter.split_documents(docs)
    print(f"🧩 Split into {len(chunks)} chunks.")

    # Embed and upsert
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    client = QdrantClient(url=QDRANT_URL, prefer_grpc=False)

    vectorstore = Qdrant(
        client=client,
        collection_name=COLLECTION_NAME,
        embeddings=embeddings,
    )

    # Check if already populated
    collection_info = client.get_collection(collection_name=COLLECTION_NAME)
    if collection_info.points_count and collection_info.points_count > 0:
        print(f"ℹ️ Collection '{COLLECTION_NAME}' already has {collection_info.points_count} points. Skipping ingest.")
        return

    # Add metadata if missing
    for doc in chunks:
        doc.metadata.setdefault("client_id", "core_faq")
        doc.metadata.setdefault("location", "system")
        doc.metadata.setdefault("persona", "system")

    vectorstore.add_documents(chunks)
    print(f"✅ Ingested {len(chunks)} chunks into Qdrant collection '{COLLECTION_NAME}'.")

if __name__ == "__main__":
    main()
