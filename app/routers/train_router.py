from fastapi import APIRouter
from qdrant_client import QdrantClient
from qdrant_client.http.models import PointStruct
from langchain_community.embeddings import HuggingFaceEmbeddings
import os
import aiohttp
from datetime import datetime

router = APIRouter()
QDRANT_URL = os.getenv("QDRANT_URL", "http://qdrant:6333")
qdrant = QdrantClient(url=QDRANT_URL)
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")
model = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
VALIDATION_WEBHOOK = "http://n8n.dontgetbroke.com/webhook-test/validate"

@router.post("/train")
async def run_training():
    try:
        points = qdrant.scroll(collection_name="retraining_queue", limit=100)[0]
        
        async with aiohttp.ClientSession() as session:
            for point in points:
                payload = point.payload
                if payload.get("validated"):
                    continue
                
                async with session.post(VALIDATION_WEBHOOK, json=payload) as resp:
                    if resp.status == 200:
                        content = f"{payload['query']}\n{payload['response']}"
                        vector = model.embed_query(content)
                        qdrant.upsert(
                            collection_name="loan_knowledgebase",
                            points=[PointStruct(
                                id=hashlib.md5(content.encode()).hexdigest(),
                                vector=vector,
                                payload={
                                    "query": payload["query"],
                                    "response": payload["response"],
                                    "client_id": payload.get("client_id"),
                                    "source": payload.get("source", "unknown"),
                                    "timestamp": datetime.utcnow().isoformat()
                                }
                            )]
                        )
                        qdrant.upsert(
                            collection_name="retraining_queue",
                            points=[PointStruct(
                                id=point.id,
                                vector=point.vector,
                                payload={**payload, "validated": True}
                            )]
                        )
        
        return {"status": "success", "processed": len(points)}
    except Exception as e:
        return {"status": "error", "detail": str(e)}
