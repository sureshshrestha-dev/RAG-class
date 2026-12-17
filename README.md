# RAG-Class — Multi-Agent Product & Knowledge AI System

An end-to-end **FastAPI + LangGraph + Qdrant** Retrieval-Augmented Generation (RAG) system featuring a 3-agent handoff architecture, hybrid dense + sparse search, multi-format document ingestion (`.md`, `.txt`, `.pdf`), JWT authentication, PII masking & guardrails, human-agent takeover, and offline RAG / RAGAS evaluation.

---

## Architecture

### 3-Agent LangGraph Workflow
1. **`supervisor_agent`** — Analyzes chat history and user intent, handles simple greetings, and routes requests to the right specialist.
2. **`search_agent`** — Searches Qdrant (`knowledge_base`) using hybrid search (Gemini dense embeddings + IDF sparse keyword vectors + RRF fusion) with metadata filtering (`doc_type`, `source`, `keyword`).
   - If the knowledge base does not contain the answer, it calls `information_not_found`, logs the query for human follow-up, and returns a blank reply (`""`) with `needs_human=true` instead of hallucinating.
3. **`ticket_agent`** — Handles booking (`create_booking_ticket`) and cancellation/refund (`create_refund_ticket`) requests. Collects the user's contact number and summarizes the issue into a ticket linked to the user's `user_id` and `thread_id`.

---

## Tech Stack

- **API**: FastAPI, Uvicorn, Pydantic
- **Agents**: LangGraph (`StateGraph` + `InMemorySaver`), LangChain (`create_agent`)
- **LLM & Embeddings**: Groq (`ChatGroq`) + Google Gemini (`gemini-embedding-001`)
- **Vector Store**: Qdrant (named `"dense"` Cosine + `"sparse"` IDF vectors, payload indexes, `Fusion.RRF`)
- **Database & Storage**: MongoDB (`pymongo` async with in-memory fallback) & MinIO
- **Evaluation**: Custom retrieval/accuracy metrics (`rag_eval.py`) & `ragas` (`ragas_eval.py`)

---

## Project Structure

```text
├── main.py                       # FastAPI entrypoint, CORS, router auth wiring
├── Dockerfile                    # Production container (uv + Python 3.13 + non-root user)
├── docker-compose.yml            # Full stack: api, mongodb, qdrant, minio
├── .env.example                  # Environment variable template
└── src/
    ├── knowledge/                # Markdown knowledge base (about, policies, products, faq)
    ├── core/
    │   ├── db.py                 # Async MongoDB manager with auth check & fallback
    │   ├── qdrant.py             # Hybrid Qdrant manager (dense + sparse + payload indexes)
    │   └── minio.py              # MinIO object storage wrapper
    ├── routers/
    │   ├── product_rag.py        # Main 3-agent RAG, auth, ingest, tickets & takeover API
    │   ├── qdrant.py             # Qdrant collection/document CRUD (staff only)
    │   ├── minio.py              # MinIO file CRUD (staff only)
    │   ├── agent.py              # LlamaIndex math agent demo (authenticated)
    │   └── langgraph.py          # LangGraph handoff + HITL demo (authenticated)
    └── utils/
        ├── auth.py               # PBKDF2 password hashing + HS256 JWT dependencies
        ├── chat_store.py         # Thread persistence, cross-thread user history & human replies
        ├── guardrails.py         # Input/output guardrails, PII masking, rate limiter
        ├── llm.py                # Groq LLM & Gemini embedding factories
        ├── sample_data.py        # .md / .txt / .pdf chunking, ingestion & seeding
        ├── tools.py              # search_knowledge, information_not_found, ticket tools
        ├── rag_eval.py           # Custom retrieval (Hit Rate, Recall@K, Precision@K, MRR)
        └── ragas_eval.py         # RAGAS metrics (Faithfulness, Relevancy, Context P/R)
```

---

## Quick Start

### 1. Configure Environment
```bash
cp .env.example .env
# Fill in GOOGLE_API_KEY, GROQ_API_KEY, JWT_SECRET, ADMIN_API_KEY, and DB credentials
```

### 2A. Run with Docker Compose (Recommended)
If you have standalone `mongodb` or `qdrant` containers using ports `27017`/`6333`, stop them first:
```bash
docker compose up -d --build
```
- API Docs (Swagger UI): http://localhost:8000/docs
- Qdrant Dashboard: http://localhost:6333/dashboard
- MinIO Console: http://localhost:9001

### 2B. Run Locally with `uv`
```bash
uv sync
uv run python main.py
```

---

## API Overview (`/product-rag`)

### Authentication
| Method | Endpoint | Access | Description |
| --- | --- | --- | --- |
| `POST` | `/product-rag/auth/register` | Public | Register a user (`user_id`, `password >= 6`) and get a JWT |
| `POST` | `/product-rag/auth/token` | Public | Login (`user_id` + `password`) or staff token (`ADMIN_API_KEY`) |

### Knowledge Base Ingestion
| Method | Endpoint | Access | Description |
| --- | --- | --- | --- |
| `POST` | `/product-rag/seed` | Staff | Index all `.md`, `.txt`, `.pdf` files from `src/knowledge/` |
| `POST` | `/product-rag/ingest` | Staff | Upload a `.md`/`.txt`/`.pdf` file (<= 5 MB) or submit `title` + `content` |

### Chat, Threads & Human Takeover
| Method | Endpoint | Access | Description |
| --- | --- | --- | --- |
| `POST` | `/product-rag/chat` | User / Staff | Send a message (auto-creates `thread_id` when omitted) |
| `GET` | `/product-rag/threads/{thread_id}` | Owner / Staff | Read saved conversation messages |
| `POST` | `/product-rag/threads/{thread_id}/human-reply` | Staff | Reply into a `needs_human` thread and resolve unanswered status |
| `GET` | `/product-rag/unanswered` | Staff | List queries flagged by `information_not_found` (`pending`/`resolved`) |
| `DELETE` | `/product-rag/users/{user_id}` | Owner / Staff | Delete all chat threads, checkpoints, and tickets for a user |

### Tickets & Evaluation
| Method | Endpoint | Access | Description |
| --- | --- | --- | --- |
| `GET` | `/product-rag/tickets` | Owner / Staff | List user tickets (staff can view all or filter by `?user_id=`) |
| `PATCH` | `/product-rag/tickets/{ticket_id}` | Staff | Update ticket status (`open`, `in_progress`, `resolved`, `closed`) |
| `GET` | `/product-rag/eval` | Staff | Run retrieval (`hybrid`, `dense`, `sparse`) and optional generation eval |

---

## Security & Guardrails

- **Authentication & RBAC**: HS256 JWT Bearer auth with PBKDF2-HMAC-SHA256 salted password hashes; staff/admin token issuance gated by `ADMIN_API_KEY`.
- **PII Masking**: Masks emails, credit cards, SSNs, API keys, and phone numbers in stored chat logs (`chat_threads`), unanswered logs, and assistant replies while preserving `contact_number` on support tickets for callbacks.
- **Prompt & Upload Guardrails**: Blocks prompt-injection/jailbreak attempts, unsafe requests, oversized inputs (> 2,000 chars), oversized uploads (> 5 MB), and embedded injection text in ingested documents.
- **Abuse Controls**: Sliding-window rate limiting on `/auth/token`, `/chat`, and `/ingest`; scoped CORS origins; sanitized `502` error messages.

---

## Offline RAG Evaluation

| Feature | Custom Eval (`rag_eval.py`) | RAGAS Eval (`ragas_eval.py`) |
| --- | --- | --- |
| **Command** | `uv run python -m src.utils.rag_eval` | `uv run python -m src.utils.ragas_eval` |
| **Metrics** | `hit_rate`, `recall@k`, `precision@k`, `mrr` (+ optional `answer_accuracy` & `not_found_accuracy`) | `faithfulness`, `answer_relevancy`, `context_precision`, `context_recall` |
| **Scoring** | Fast deterministic chunk/term checks (no LLM cost for retrieval) | LLM-as-judge (`Groq`) + embedding similarity (`Gemini`) |
| **Saved chats** | Static `EVAL_CASES` / `UNANSWERABLE_CASES` | Supports `use_saved_chats=True` on real saved chats |
| **Rate-limit handling** | Instant for retrieval | `_score_with_retry()` + `max_tokens=4096` for Groq's 8k TPM tier |
