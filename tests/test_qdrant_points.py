from qdrant_client import QdrantClient
from qdrant_client.http.models import (
    Filter,
    FieldCondition,
    MatchValue,
)
from sentence_transformers import SentenceTransformer


class QdrantTester:
    def __init__(self, collection_name="loan_knowledgebase", host="localhost", port=6333):
        self.collection_name = collection_name
        self.client = QdrantClient(host=host, port=port)
        self.encoder = SentenceTransformer("all-MiniLM-L6-v2")

    def search_faq_response(self, query_text, limit=5):
        print(f"\n[🔍] Searching for FAQ: \"{query_text}\"")
        vector = self.encoder.encode(query_text).tolist()
        try:
            results = self.client.search(
                collection_name=self.collection_name,
                query_vector=vector,
                limit=limit
            )
            print("✅ FAQ Search succeeded:")
            for res in results:
                print(f"  - Score: {res.score:.4f}, Query: {res.payload.get('query')}, Response: {res.payload.get('response')}")
        except Exception as e:
            print(f"❌ FAQ Search failed: {e}")

    def get_chat_history(self, client_id, location, persona, limit=100):
        print(f"\n[🧾] Retrieving chat history for: {client_id}, {location}, {persona}")
        try:
            filter_ = Filter(
                must=[
                    FieldCondition(key="client_id", match=MatchValue(value=client_id)),
                    FieldCondition(key="location", match=MatchValue(value=location)),
                    FieldCondition(key="persona", match=MatchValue(value=persona)),
                ]
            )
            scroll_result, _ = self.client.scroll(
                collection_name=self.collection_name,
                scroll_filter=filter_,
                limit=limit
            )
            print(f"✅ Found {len(scroll_result)} chat history items:")
            for point in scroll_result:
                print(f"  - {point.payload.get('timestamp')}: {point.payload.get('query')} → {point.payload.get('response')}")
        except Exception as e:
            print(f"❌ Chat history scroll failed: {e}")


if __name__ == "__main__":
    print("🧪 Qdrant Test Script - Collection: 'loan_knowledgebase'")
    tester = QdrantTester()

    # FAQ-style semantic search
    tester.search_faq_response("How do I apply for a loan?")

    # Retrieve chat history
    tester.get_chat_history(client_id="core_faq", location="system", persona="system")

#vector_debug
import numpy as np
from qdrant_client import QdrantClient
from langchain_community.embeddings import HuggingFaceEmbeddings

# --- Config ---
COLLECTION = "loan_knowledgebase"
QDRANT_URL = "http://localhost:6333"  # use docker hostname or localhost if testing outside
TEST_QUERY = "How do I apply for a loan?"
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# --- Step 1: Setup embedding model & Qdrant client ---
embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
qdrant = QdrantClient(url=QDRANT_URL)

# --- Step 2: Embed a sample query ---
query_vec = embeddings.embed_query(TEST_QUERY)
print("🔍 Query vector (first 10 dims):", query_vec[:10])

# --- Step 3: Fetch 1 stored vector manually ---
points = qdrant.scroll(
    collection_name=COLLECTION,
    limit=1,
    with_vectors=True,
    with_payload=True
)
stored_vec = points[0][0].vector
print("🧠 Stored vector (first 10 dims):", stored_vec[:10])

# --- Step 4: Cosine similarity ---
def cosine_sim(a, b):
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))

similarity = cosine_sim(query_vec, stored_vec)
print(f"📐 Cosine similarity: {similarity:.4f}")

# --- Optional: print payload to inspect the context ---
print("🗂️ Payload:", points[0][0].payload)
