from fastapi import APIRouter
from fastapi import Request
from pydantic import BaseModel
from typing import List, Optional
from core.rag_engine import run_chat_pipeline
from core.logger import log_interaction
from core.memory import store_turn
from datetime import datetime
import re

router = APIRouter()

n8n_chatbot_webhook="http://n8n.dontgetbroke.com/webhook-test/chatbot"
n8n_feedback_webhook="http://n8n.dontgetbroke.com/webhook-test/feedback"

import re

def clean_response_text(text: str) -> str:
    if not isinstance(text, str):
        return text
    # Remove unwanted characters or escape them safely
    text = text.replace('\\', '')   # Remove backslashes
    text = text.replace('/', '')    # Optional: Remove forward slashes
    text = text.replace("'", '')    # Remove single quotes
    text = text.replace('\n', ' ')  # Replace newlines with space
    text = text.replace('\r', '')   # Remove carriage returns if any
    text = re.sub(' +', ' ', text)  # Collapse multiple spaces
    return text.strip()

class Message(BaseModel):
    role: str
    message: str

class ChatRequest(BaseModel):
    query: str
    client_id: str
    location: Optional[str] = None
    persona: Optional[str] = None
    category: Optional[str] = None
    history: Optional[List[Message]] = []

class ChatResponse(BaseModel):
    response: str
    score: float
    fingerprint: str
    matched_queries: List[str]
    source: str

@router.post("/chat", response_model=ChatResponse)
async def chat_endpoint(payload: ChatRequest):
    from core.rag_engine import generate_fingerprint
    response, matched_docs, score = await run_chat_pipeline(payload)
    fingerprint = generate_fingerprint(payload.query, response)
    source = "qdrant" if matched_docs else "llm"

    return ChatResponse(
        response=clean_response_text(response),
        score=score,
        matched_queries=[doc.payload.get("query") for doc in matched_docs],
        fingerprint=fingerprint,
        source=source
    )

@router.post("/proxy/chatbot")
async def proxy_chatbot(request: Request):
    import httpx
    body = await request.json()
    async with httpx.AsyncClient() as client:
        response = await client.post(
            n8n_chatbot_webhook,
            json=body,
            timeout=60
        )
        return response.json()

@router.post("/proxy/feedback") 
async def proxy_feedback(request: Request):
    import httpx
    body = await request.json()
    async with httpx.AsyncClient() as client:
        response = await client.post(
            n8n_feedback_webhook, 
            json=body,
            timeout=60
        )
        return response.json()
