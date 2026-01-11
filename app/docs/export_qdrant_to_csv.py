import os
import csv
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct
from sentence_transformers import SentenceTransformer

COLLECTION_NAME = "loan_knowledgebase"
QDRANT_URL = "http://localhost:6333"
OUTPUT_CSV = "/root/llama-rag-bot/app/docs/faq.csv"
CSV_PATH = OUTPUT_CSV

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

print(f"Loading embedding model: {EMBEDDING_MODEL} ...")
embedder = SentenceTransformer(EMBEDDING_MODEL)

client = QdrantClient(url=QDRANT_URL)

def get_embedding(text: str) -> list[float]:
    embedding = embedder.encode(text)
    return embedding.tolist() if hasattr(embedding, "tolist") else embedding

# 1. Export points from Qdrant to CSV (adding validated and fingerprint)
response = client.scroll(collection_name=COLLECTION_NAME, limit=100)
points = response[0]

with open(OUTPUT_CSV, mode='w', newline='', encoding='utf-8') as file:
    fieldnames = [
        "id",
        "category",
        "client_id",
        "location",
        "persona",
        "query",
        "response",
        "timestamp",
        "validated",
        "fingerprint"
    ]
    writer = csv.DictWriter(file, fieldnames=fieldnames)
    writer.writeheader()

    for point in points:
        payload = point.payload or {}
        writer.writerow({
            "id": point.id,
            "category": payload.get("category", ""),
            "client_id": payload.get("client_id", ""),
            "location": payload.get("location", ""),
            "persona": payload.get("persona", ""),
            "query": payload.get("query", ""),
            "response": payload.get("response", ""),
            "timestamp": payload.get("timestamp", ""),
            "validated": False,
            "fingerprint": payload.get("fingerprint", ""),
        })

print(f"✅ Exported {len(points)} entries to {OUTPUT_CSV}")

# 2. Read CSV and upload points with embeddings + validated and fingerprint
points_to_upload = []
with open(CSV_PATH, mode='r', encoding='utf-8') as file:
    reader = csv.DictReader(file)
    for row in reader:
        point_id = row["id"]
        payload = {
            "category": row["category"],
            "client_id": row["client_id"],
            "location": row["location"],
            "persona": row["persona"],
            "query": row["query"],
            "response": row["response"],
            "timestamp": row["timestamp"],
            "validated": row["validated"].strip().lower() in ["true", "1", "yes"],
            "fingerprint": row["fingerprint"],
        }
        vector = get_embedding(row["query"])
        points_to_upload.append(PointStruct(id=point_id, vector=vector, payload=payload))

if points_to_upload:
    client.upsert(collection_name=COLLECTION_NAME, points=points_to_upload)
    print(f"✅ Uploaded {len(points_to_upload)} points with validated and fingerprint back to '{COLLECTION_NAME}'")
else:
    print("⚠️ No points found to upload.")
