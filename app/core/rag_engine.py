import os
import traceback
import requests
from qdrant_client import QdrantClient
from qdrant_client.http.models import PointStruct
from langchain_community.embeddings import HuggingFaceEmbeddings
from core.filters import build_faq_filter
from core.logger import log_interaction
from core.memory import fetch_conversation_history, fetch_latest_summary, store_turn, store_summary
from core.scoring import score_answer
from tenacity import retry, stop_after_attempt, wait_exponential
import hashlib
from datetime import datetime
import json

from core.steve import build_system_prompt
from core.debug_prompt import load_persona_config, debug_print_prompt

QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "loan_knowledgebase")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ollama:11434")
RETRAINING_QUEUE_COLLECTION = "retraining_queue"

def is_finance_loan_query(query: str) -> bool:
    finance_keywords = [
        "loan", "finance", "mortgage", "interest", "repayment", "credit",
        "debt", "banking", "investment", "savings", "financial", "budget",
        "refinance", "default", "collateral", "amortization", "APR",
        "lender", "borrower", "principal", "term loan", "fixed rate",
        "variable rate", "credit score", "credit report", "underwriting",
        "prepayment", "late fee", "debt consolidation", "equity",
        "guarantee", "cosigner", "installment", "overdraft", "finance charge",
        "disbursement", "cash advance", "loan officer", "fico",
        "personal loan", "business loan", "auto loan", "student loan",
        "loan application", "loan approval", "deferment", "money", "funds",
        "budgeting", "expenses", "income", "payback", "payment plan",
        "credit limit", "finance options", "loan terms"
    ]
    query_lower = query.lower()
    return any(keyword in query_lower for keyword in finance_keywords)

def generate_fingerprint(query: str, response: str = "") -> str:
    return hashlib.md5((query.strip() + response.strip()).lower().encode("utf-8")).hexdigest()

@retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=10))
async def run_chat_pipeline(payload):
    try:
        qdrant_client = QdrantClient(url=QDRANT_URL)
        embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
        query_embeddings = embeddings.embed_query(payload.query)

        if not is_finance_loan_query(payload.query):
            return (
                "I'm here to help with loans and financial questions. Could you please ask something related to finance or loans?",
                [],
                0
            )

        faq_filter = build_faq_filter(payload.category)
        search_result = qdrant_client.search(
            collection_name=COLLECTION_NAME,
            query_vector=query_embeddings,
            limit=5,
            query_filter=faq_filter,
            with_payload=True,
            score_threshold=0.7
        )

        docs = search_result or []
        used_qdrant = bool(docs)

        context = "\n".join([
            f"{hit.payload.get('query', '')}: {hit.payload.get('response', '')}"
            for hit in docs
        ]) if used_qdrant else "No relevant information found in the knowledgebase."

        # 🧠 Load memory-style summary if available
        summary_text = fetch_latest_summary(payload.client_id)
        if summary_text:
            combined_history = f"[Summary of previous conversation]: {summary_text}"
        else:
            history_data = fetch_conversation_history(payload.client_id, limit=7, source="qdrant" if used_qdrant else None) or []
            combined_history = "\n".join([
                f"{m.get('role', 'unknown')}: {m.get('query', '') or m.get('response', '')}"
                for m in history_data
            ])

        ai_persona_config = load_persona_config()
        client_metadata = {
            "client_id": payload.client_id,
            "location": payload.location,
            "persona": payload.persona
        }

        system_prompt, user_prompt = debug_print_prompt(
            ai_persona_config,
            context,
            combined_history,
            payload.query,
            client_metadata,
            max_total_tokens=512
        )

        response_data = requests.post(
            f"{OLLAMA_URL}/v1/chat/completions",
            json={
                "model": "tinyllama",
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                "max_tokens": 200,
                "temperature": 0.7
            },
            timeout=300
        )
        response_data.raise_for_status()
        response = response_data.json().get("choices", [{}])[0].get("message", {}).get("content", "")

        score = score_answer(payload.query, response, source="qdrant" if used_qdrant else "llm")
        fingerprint = generate_fingerprint(payload.query, response)

        if is_finance_loan_query(payload.query):
            await store_turn(
                client_id=payload.client_id,
                role="user",
                query=payload.query,
                location=payload.location,
                persona=payload.persona
            )
            await store_turn(
                client_id=payload.client_id,
                role="assistant",
                query=payload.query,
                response=response,
                source="qdrant" if used_qdrant else "llm",
                location=payload.location,
                persona=payload.persona
            )
            await log_interaction(
                query=payload.query,
                response=response,
                score=score,
                docs=docs,
                metadata={
                    "client_id": payload.client_id,
                    "location": payload.location,
                    "persona": payload.persona,
                    "category": payload.category,
                    "fingerprint": fingerprint,
                    "source": "qdrant" if used_qdrant else "llm"
                }
            )

        if score < 0.5 or not used_qdrant:
            try:
                vector = embeddings.embed_query(payload.query)
                qdrant_client.upsert(
                    collection_name=RETRAINING_QUEUE_COLLECTION,
                    points=[
                        PointStruct(
                            id=fingerprint,
                            vector=vector,
                            payload={
                                "query": payload.query,
                                "response": response,
                                "client_id": payload.client_id,
                                "category": payload.category,
                                "score": score,
                                "source": "qdrant" if used_qdrant else "llm",
                                "timestamp": datetime.utcnow().isoformat(),
                                "validated": False
                            }
                        )
                    ]
                )
                print(f"[run_chat_pipeline] Upserted to retraining_queue: {fingerprint}")
            except Exception as e:
                print(f"[run_chat_pipeline] Failed to upsert to retraining_queue: {e}")

            if score < 0.5:
                return (
                    "I am not confident in my answer. Would you like to chat with a human assistant?",
                    docs,
                    score
                )

        # 🔁 Generate and store summary from this turn
        try:
            history_snippet = combined_history + f"\nuser: {payload.query}\nassistant: {response}"
            summary_prompt = [
                {"role": "system", "content": "Summarize this financial conversation in a few sentences."},
                {"role": "user", "content": history_snippet}
            ]
            summary_resp = requests.post(
                f"{OLLAMA_URL}/v1/chat/completions",
                json={"model": "tinyllama", "messages": summary_prompt, "max_tokens": 150},
                timeout=120
            )
            summary_text = summary_resp.json()["choices"][0]["message"]["content"]
            await store_summary(payload.client_id, summary_text)
        except Exception as e:
            print(f"[run_chat_pipeline] Failed to generate/store summary: {e}")

        return response, docs, score

    except Exception as e:
        tb = traceback.format_exc()
        print(f"[run_chat_pipeline] Exception: {tb}")
        await log_interaction(payload.query, f"[error] {str(e)}\n{tb}", 0, [])
        return (
            "Sorry, there was an error processing your request.",
            [],
            0
        )
