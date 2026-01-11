import os
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from qdrant_client import QdrantClient
from qdrant_client.http.models import Filter, FieldCondition, MatchValue
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores.qdrant import Qdrant
from routers.chat_router import router as chat_router
from routers.train_router import router as train_router
from routers.feedback_router import router as feedback_router
from core.qdrant_init import ensure_collections_exist
from core.upsert_faq_real_vectors import upsert_faq_points
import httpx

QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")
OLLAMA_URL = os.getenv("OLLAMA_URL", "http://ollama:11434")
COLLECTION_NAME = os.getenv("COLLECTION_NAME", "loan_knowledgebase")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

app = FastAPI(title="RAG Chatbot API")

embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
qdrant_client = QdrantClient(url=QDRANT_URL)
vectorstore = Qdrant(client=qdrant_client, collection_name=COLLECTION_NAME, embeddings=embeddings)

@app.on_event("startup")
async def startup_event():
    ensure_collections_exist()
    upsert_faq_points()

app.include_router(chat_router, tags=["chat"])
app.include_router(train_router, tags=["train"])
app.include_router(feedback_router, tags=["feedback"])

class QueryRequest(BaseModel):
    query: str
    top_k: int = 3

@app.post("/query")
async def query_rag(data: QueryRequest):
    query_embeddings = embeddings.embed_query(data.query)
    search_result = qdrant_client.search(
        collection_name=COLLECTION_NAME,
        query_vector=query_embeddings,
        limit=data.top_k,
        with_payload=True
    )

    if not search_result:
        raise HTTPException(status_code=404, detail="No relevant documents found.")

    context = "\n\n".join([
        f"{hit.payload.get('query')}: {hit.payload.get('response')}"
        for hit in search_result
    ])

    prompt = f"Use the following context to generate a response to the question, without using special characters in the text. Context:\n{context}\nQuestion: {data.query}"
    async with httpx.AsyncClient() as client:
        response = await client.post(
            f"{OLLAMA_URL}/v1/chat/completions",
            json={
                "model": "tinyllama",
                "messages": [{"role": "user", "content": prompt}],
                "max_tokens": 200,
                "temperature": 0.7
            },
            timeout=300
        )
        response.raise_for_status()
    answer = response.json()["choices"][0]["message"]["content"]
    return {"answer": answer}

@app.get("/health")
async def health_check():
    try:
        collections = qdrant_client.get_collections()
        return {"status": "ok", "collections": [c.name for c in collections.collections]}
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/ollama-health")
async def ollama_health():
    async with httpx.AsyncClient(timeout=10) as client:
        try:
            r = await client.get(f"{OLLAMA_URL}/v1/models")
            r.raise_for_status()
            return {"status": "ok", "models": r.json()}
        except Exception as e:
            raise HTTPException(status_code=500, detail=str(e))
