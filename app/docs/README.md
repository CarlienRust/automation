## 🧠 RAG Chatbot System Architecture

This project is a modular, self-hosted Retrieval-Augmented Generation (RAG) chatbot designed to serve contextual, client-aware loan advice via a FastAPI backend and orchestrated with n8n workflows.

---

### 📦 System Overview

| Component         | Role                                               |
|------------------|----------------------------------------------------|
| **n8n**           | Orchestrates input/output via HTTP/webhook        |
| **FastAPI (llama-rag-bot)** | Hosts the RAG logic and training routes      |
| **Qdrant**        | Vector DB for semantic search and chat history    |
| **Ollama**        | Local inference engine (Mistral) for LLM responses |
| **Streamlit UI**  | Manual chat interface + feedback collection       |

---

### 🛠️ Pipeline: How It Works

1. **n8n Trigger**
   - Webhook receives `query`, `client_id`, `location`, `persona`
   - Fields are set and sent via HTTP to the FastAPI `/chat` endpoint

2. **FastAPI RAG Engine**
   - Embeds the query using `sentence-transformers/all-MiniLM-L6-v2`
   - Applies filters via `build_faq_filter()` and `build_history_filter()`
   - Searches:
     - `loan_knowledgebase` for relevant FAQ entries (top-k)
     - `chat_history_logs` for relevant past messages
   - Constructs prompt: context + conversation + query
   - Sends to LLM (`OLLAMA_URL/v1/chat/completions`)
   - Scores and logs response via `log_interaction()` and `score_answer()`

3. **Feedback & Validation**
   - Users can give feedback (`👍 Helpful` / `👎 Unhelpful`)
   - Sends POST to `/feedback` with `fingerprint`, query, and response
   - `mark_validated()` sets `validated=True` in Qdrant for re-use

4. **Training**
   - Training scripts ingest validated chat logs and `.txt` docs
   - Deduplication via fingerprinting and content quality filters
   - Stored in `loan_knowledgebase` with `validated: False` for review

---

### 🗃️ Directory Structure (simplified)

llama-rag-bot/
│
├── app/ # Frontend (Streamlit UI)
│ └── streamlit_interface.py
│
├── core/ # Business logic modules
│ ├── memory.py
│ ├── filters.py
│ ├── logger.py
│ ├── scoring.py
│ ├── train_from_chat.py
│ ├── train_from_txt.py
│ └── validation_utils.py
│
├── routers/ # FastAPI routes
│ ├── chat_router.py
│ ├── train_router.py
│ └── feedback_router.py
│
└── main.py # App entry point


---

### 📬 External Integrations (via n8n)

- **Documenso**
- **Fineract / Mifos**
- Potentially used for enriching responses or logging external actions.

### 🧩 RAG Chatbot Architecture (Mermaid Diagram)

```mermaid
flowchart TD
    A[n8n Webhook Trigger] --> B[Set Fields (client_id, persona, location)]
    B --> C[POST to FastAPI /chat]

    subgraph FastAPI Container
        C --> D[Embed query (MiniLM-L6-v2)]
        D --> E[Search loan_knowledgebase via Qdrant]
        D --> F[Search chat_history_logs (if available)]
        E --> G[Construct RAG prompt with context + history]
        F --> G
        G --> H[Send to Ollama /v1/chat/completions]
        H --> I[Score & log response]
    end

    I --> J[Return response to n8n → user]

    %% Feedback loop
    J --> K[User clicks 👍/👎]
    K --> L[POST /feedback]
    L --> M[Update validated: true in Qdrant]

    %% Training path
    subgraph Offline Training
        N[Extract Q&A from chat logs + .txt files]
        N --> O[Deduplicate + quality filter]
        O --> P[Upsert to loan_knowledgebase (validated: false)]
    end
