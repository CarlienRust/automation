import os
import hashlib
import uuid
from qdrant_client.models import PointStruct, FieldCondition, MatchValue, Filter
from langchain.text_splitter import RecursiveCharacterTextSplitter

QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "loan_knowledgebase")
UPLOAD_DIR = os.getenv("UPLOAD_DIR", "/data/uploads")  # mount in Docker
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=CHUNK_SIZE,
    chunk_overlap=CHUNK_OVERLAP
)

def hash_text(text: str) -> str:
    return hashlib.md5(text.strip().lower().encode("utf-8")).hexdigest()

def is_high_quality_chunk(text: str) -> bool:
    return len(text.split()) > 40 and "." in text

def ingest_txt_documents(qdrant_client, embedding_model, batch_size=20):
    inserted = 0
    for fname in os.listdir(UPLOAD_DIR):
        if not fname.endswith(".txt"):
            continue
        fpath = os.path.join(UPLOAD_DIR, fname)

        with open(fpath, "r", encoding="utf-8") as f:
            raw_text = f.read()

        chunks = text_splitter.split_text(raw_text)
        filtered_chunks = [chunk for chunk in chunks if is_high_quality_chunk(chunk)]

        print(f"📄 {fname}: {len(filtered_chunks)} high-quality chunks")

        if not filtered_chunks:
            continue

        vectors = embedding_model.embed_documents(filtered_chunks)

        for i in range(0, len(filtered_chunks), batch_size):
            batch_chunks = filtered_chunks[i:i+batch_size]
            batch_vectors = vectors[i:i+batch_size]

            points = []
            for chunk, vec in zip(batch_chunks, batch_vectors):
                fp = hash_text(chunk)

                # Dedup check
                existing = qdrant_client.scroll(
                    collection_name=COLLECTION_NAME,
                    scroll_filter=Filter(
                        must=[FieldCondition(key="fingerprint", match=MatchValue(value=fp))]
                    ),
                    limit=1
                )[0]

                if existing:
                    continue  # skip

                points.append(PointStruct(
                    id=str(uuid.uuid4()),
                    vector=vec,
                    payload={
                        "category": "faq",
                        "client_id": "core_faq",
                        "location": "system",
                        "persona": "system",
                        "source": "uploaded_txt",
                        "filename": fname,
                        "query": chunk[:80] + "...",
                        "response": chunk,
                        "fingerprint": fp,
                        "validated": False,
                        "timestamp": "00:00"
                    }
                ))

            if points:
                qdrant_client.upsert(collection_name=COLLECTION_NAME, points=points)
                inserted += len(points)

    print(f"✅ Inserted {inserted} validated=False chunks from .txt documents.")
    return {"status": "success", "inserted": inserted}
