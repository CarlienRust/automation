import argparse
import numpy as np
from datetime import datetime
from uuid import uuid4
from qdrant_client import QdrantClient
from qdrant_client.http.models import Filter, FieldCondition, MatchValue
from sentence_transformers import SentenceTransformer
import psycopg2


def cosine_sim(a, b):
    a = np.array(a)
    b = np.array(b)
    return np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b))


class QdrantDiagnostics:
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
                collection_name="chat_history_logs",
                scroll_filter=filter_,
                limit=limit,
                with_payload=True
            )
            print(f"✅ Found {len(scroll_result)} chat history items:")
            for point in scroll_result:
                ts = point.payload.get("timestamp", "unknown")
                query = point.payload.get("query", "[no query]")
                response = point.payload.get("response", "[no response]")
                print(f"  - {ts}: {query} → {response}")
        except Exception as e:
            print(f"❌ Chat history scroll failed: {e}")

    def verify_embedding_consistency(self, query_text):
        print(f"\n🔎 Verifying embedding consistency for: '{query_text}'")
        new_vector = self.encoder.encode(query_text).tolist()
        results = self.client.search(
            collection_name=self.collection_name,
            query_vector=new_vector,
            limit=1,
            with_vectors=True
        )
        if results:
            stored_vector = results[0].vector
            sim = cosine_sim(new_vector, stored_vector)
            print(f"📐 Cosine similarity (new vs stored): {sim:.4f}")
        else:
            print("⚠️ No matching vector found in collection.")

    def check_vector_dimensions(self, expected_dim=384):
        print("\n📏 Checking vector dimensions in collection...")
        scroll_result, _ = self.client.scroll(
            collection_name=self.collection_name,
            limit=10,
            with_vectors=True
        )
        for idx, point in enumerate(scroll_result):
            vlen = len(point.vector)
            if vlen != expected_dim:
                print(f"⚠️ Vector {idx} has unexpected dimension: {vlen}")
            else:
                print(f"✅ Vector {idx} has correct dimension: {vlen}")

    def check_empty_payload_fields(self):
        print("\n🧪 Scanning payloads for missing fields...")
        scroll_result, _ = self.client.scroll(
            collection_name=self.collection_name,
            limit=10,
            with_payload=True
        )
        for p in scroll_result:
            payload = p.payload
            if not payload.get("query") or not payload.get("response"):
                print(f"⚠️ Missing fields in payload: {payload}")
            else:
                print(f"✅ Payload OK: query='{payload.get('query')}'")

    def check_validated_and_fingerprint_fields(self):
        print("\n🔐 Checking for 'validated' and 'fingerprint' fields...")
        scroll_result, _ = self.client.scroll(
            collection_name=self.collection_name,
            limit=50,
            with_payload=True
        )
        for p in scroll_result:
            payload = p.payload
            if "validated" not in payload:
                print(f"⚠️ Missing 'validated': {payload.get('query', '[no query]')}")
            if "fingerprint" not in payload:
                print(f"⚠️ Missing 'fingerprint': {payload.get('query', '[no query]')}")

    def inspect_retrain_collection(self, collection="retraining_queue"):
        print(f"\n📦 Inspecting '{collection}' collection...")
        try:
            scroll_result, _ = self.client.scroll(
                collection_name=collection,
                limit=10,
                with_payload=True
            )
            for p in scroll_result:
                print(f"🧠 {p.payload.get('query')} → {p.payload.get('response')}")
        except Exception as e:
            print(f"❌ Failed to scroll '{collection}': {e}")

    def test_vector_insert_and_delete(self):
        print("\n🧪 Testing vector insert and delete...")
        test_id = str(uuid4())
        vector = self.encoder.encode("Temporary test vector").tolist()
        payload = {"query": "Temporary test vector", "response": "Temporary response", "validated": False}

        self.client.upsert(
            collection_name=self.collection_name,
            points=[{
                "id": test_id,
                "vector": vector,
                "payload": payload
            }]
        )
        print(f"✅ Inserted point ID: {test_id}")

        self.client.delete(
            collection_name=self.collection_name,
            points_selector={"points": [test_id]}
        )
        print(f"🗑️ Deleted point ID: {test_id}")

    def check_postgres_feedback(self, dbname="chatlogs", user="postgres", password="postgres", host="localhost"):
        print("\n🐘 Checking feedback entries in Postgres...")
        try:
            conn = psycopg2.connect(
                dbname=dbname,
                user=user,
                password=password,
                host=host
            )
            cur = conn.cursor()
            cur.execute("SELECT COUNT(*) FROM feedback_log;")
            count = cur.fetchone()[0]
            print(f"✅ Feedback rows in DB: {count}")
            cur.close()
            conn.close()
        except Exception as e:
            print(f"❌ Postgres feedback log check failed: {e}")


def main():
    parser = argparse.ArgumentParser(description="Qdrant + Postgres Diagnostic Tool")
    parser.add_argument("--faq", help="Run FAQ search for the given question")
    parser.add_argument("--history", action="store_true", help="Get chat history")
    parser.add_argument("--verify-embedding", help="Verify embedding consistency for the given query")
    parser.add_argument("--check-dim", action="store_true", help="Check vector dimensions")
    parser.add_argument("--check-empty", action="store_true", help="Check for empty payload fields")
    parser.add_argument("--check-validation", action="store_true", help="Check validated/fingerprint fields")
    parser.add_argument("--inspect-retrain", action="store_true", help="Inspect retrain_candidates collection")
    parser.add_argument("--test-insert-delete", action="store_true", help="Insert & delete test vector")
    parser.add_argument("--pg-feedback", action="store_true", help="Check feedback logs in Postgres")
    parser.add_argument("--debug-low-sim", help="Find low-similarity points to this query")

    parser.add_argument("--client-id", default="core_faq")
    parser.add_argument("--location", default="system")
    parser.add_argument("--persona", default="system")
    parser.add_argument("--host", default="localhost")
    parser.add_argument("--port", type=int, default=6333)

    args = parser.parse_args()
    tester = QdrantDiagnostics(host=args.host, port=args.port)

    if args.faq:
        tester.search_faq_response(args.faq)

    if args.history:
        tester.get_chat_history(args.client_id, args.location, args.persona)

    if args.verify_embedding:
        tester.verify_embedding_consistency(args.verify_embedding)

    if args.check_dim:
        tester.check_vector_dimensions()

    if args.check_empty:
        tester.check_empty_payload_fields()

    if args.check_validation:
        tester.check_validated_and_fingerprint_fields()

    if args.inspect_retrain:
        tester.inspect_retrain_collection()

    if args.test_insert_delete:
        tester.test_vector_insert_and_delete()

    if args.pg_feedback:
        tester.check_postgres_feedback()

    if args.debug_low_sim:
        tester.find_low_similarity_points(args.debug_low_sim)


if __name__ == "__main__":
    main()
