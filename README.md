# RAG Starter (FastAPI + LangGraph + ChromaDB + Gemini)

A lightweight, production-oriented **Retrieval-Augmented Generation (RAG)** starter application with a built-in single-page web UI. Built with **FastAPI**, **LangChain**, **LangGraph**, **ChromaDB**, and **Google Gemini**—with zero Node.js build step or extra frontend frameworks.

---

## Features

- **Asymmetric Embeddings:** Uses Google Gemini's `RETRIEVAL_DOCUMENT` task type for indexing and `RETRIEVAL_QUERY` for searching (`DualTaskGeminiEmbeddings`).
- **Stateful RAG Pipeline (LangGraph):**
  - Retrieves top-K chunks from persistent ChromaDB (`hnsw:space = cosine`).
  - Filters out irrelevant chunks below `MIN_SIMILARITY_SCORE`.
  - Short-circuits to a deterministic fallback answer when no chunks pass the threshold (0 LLM tokens spent).
  - Wraps retrieved text in `<retrieved_context>` tags to mitigate indirect prompt injection.
- **Secure Document Ingestion:** Allowlisted extensions (`.pdf`, `.txt`, `.md`), streaming size limits, in-memory PDF parsing (`pypdf`), `%PDF-` magic-byte verification, UTF-8 validation, and SHA-256 idempotency (unchanged re-uploads skip embedding).
- **Built-in Lightweight Web UI:** Vanilla HTML/CSS/JS served directly by FastAPI at `/` (zero extra Python dependencies, light/dark theme, drag-and-drop sequential uploads, `doc_id` filtering, expandable citations, inline 2-step delete confirmation, and DOM-safe markdown rendering).
- **Operational Guardrails:** Optional constant-time `X-API-Key` authentication, per-IP rate limiting (`slowapi`), CORS allowlist, `X-Request-ID` / `X-Process-Time-Ms` headers, and safe error responses.

---

## Architecture

```mermaid
flowchart LR
    subgraph Ingest["Ingestion Flow (POST /ingest)"]
        F["PDF / TXT / MD Upload"] --> V["Validate & Read in RAM"]
        V --> E["Extract & Clean Text"]
        E --> C["Recursive Chunking + SHA-256"]
        C --> EM["Gemini Embed (RETRIEVAL_DOCUMENT)"]
        EM --> DB[(ChromaDB · cosine)]
    end

    subgraph Query["Query Flow (POST /query)"]
        Q["User Question"] --> QE["Gemini Embed (RETRIEVAL_QUERY)"]
        QE --> R["retrieve_node (ChromaDB + threshold)"]
        R -->|chunks found| G["generate_node (Gemini LLM)"]
        R -->|no match| FB["fallback_node (0 LLM tokens)"]
        G --> RES["Grounded Answer + Citations"]
        FB --> RES
    end
```

---

## Project Structure

```text
rag-starter/
├── app/
│   ├── main.py           # FastAPI app, routes, middleware, auth, rate limiting, static mount
│   ├── config.py         # Pydantic Settings loaded and validated from .env
│   ├── schemas.py        # Request/response Pydantic v2 schemas & input sanitization
│   ├── ingestion.py      # File validation, in-memory extraction, recursive chunking
│   ├── vectorstore.py    # Dual-task Gemini embeddings & async-locked ChromaDB manager
│   ├── rag_graph.py      # LangGraph StateGraph (retrieve -> generate | fallback)
│   └── static/           # Lightweight web UI (no build step required)
│       ├── index.html
│       ├── styles.css
│       └── app.js
├── sample_docs/
│   ├── company_policy.md # Sample document to upload and test
│   └── test_injection.md # Sample prompt-injection test document
├── .env.example          # Environment variable template (copy to .env)
├── .gitignore
├── LICENSE               # MIT License
└── requirements.txt      # Python dependencies
```

*(Runtime directories `.venv/` and `chroma_db/` as well as `.env` are ignored by `.gitignore`.)*

---

## Prerequisites

- **Python 3.11+** (tested on Python 3.13)
- A **Google AI Studio API key** (`GEMINI_API_KEY`) from [Google AI Studio](https://aistudio.google.com/)

---

## Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/yashjain1008/RAG-starter.git
cd RAG-starter
```

### 2. Create and activate a virtual environment
**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

### 3. Install dependencies
```bash
pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure environment variables
```bash
cp .env.example .env
```
Open `.env` and set your real `GEMINI_API_KEY`:
```env
GEMINI_API_KEY=your_actual_gemini_api_key
```
*(Never commit `.env` to Git—it is already excluded in `.gitignore`.)*

### 5. Run the server
```bash
uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

### 6. Open the app
- **Web UI:** http://127.0.0.1:8000/
- **Swagger / OpenAPI Docs:** http://127.0.0.1:8000/docs
- **Health Check:** http://127.0.0.1:8000/health

> **First step:** The knowledge base starts empty (`0 chunks`). Documents in `sample_docs/` are **not** auto-loaded—upload `sample_docs/company_policy.md` through the Web UI, Swagger, or `POST /ingest` before asking questions.

---

## Configuration (`.env`)

All settings are validated at startup in [`app/config.py`](app/config.py). See [`.env.example`](.env.example) for the starter template.

| Variable | Default (`config.py`) | Description |
| :--- | :--- | :--- |
| `GEMINI_API_KEY` | *(required)* | Google AI Studio API key for chat and embeddings. |
| `APP_API_KEY` | *(blank / disabled)* | Optional secret required in `X-API-Key` header on `/ingest`, `/query`, and `/documents/{doc_id}`. |
| `LLM_MODEL` | `gemini-helium` | Gemini chat model for grounded answer generation. |
| `EMBEDDING_MODEL` | `gemini-embedding-2` | Gemini embedding model for vectorizing text. |
| `EMBEDDING_DIMENSIONS` | `768` | Matryoshka vector size (`128`–`3072`). **If changed, delete `chroma_db/` and re-ingest.** |
| `LLM_TEMPERATURE` | `0.0` | Sampling temperature (`0.0` keeps answers strictly factual). |
| `LLM_MAX_OUTPUT_TOKENS` | `1024` | Max generated tokens per answer (`64`–`8192`). |
| `LLM_TIMEOUT_SECONDS` | `30` (`80` in `.env.example`) | Per-request LLM timeout (`5`–`120`). |
| `LLM_MAX_RETRIES` | `2` | Automatic retries on transient LLM errors (`0`–`5`). |
| `CHUNK_SIZE` | `800` | Target chunk length in characters (`100`–`4000`). |
| `CHUNK_OVERLAP` | `150` | Overlapping characters between adjacent chunks (must be `< CHUNK_SIZE`). |
| `TOP_K` | `4` | Default number of chunks retrieved per query (`1`–`20`). |
| `MIN_SIMILARITY_SCORE` | `0.35` | Minimum cosine similarity (`0.0`–`1.0`) to pass chunks to the LLM. |
| `MAX_CONTEXT_CHARS` | `12000` | Maximum context characters sent to the LLM (`500`–`100000`). |
| `MAX_FILE_SIZE_MB` | `10` | Upload size limit in MB (`1`–`50`). |
| `CHROMA_PERSIST_DIR` | `./chroma_db` | Directory where ChromaDB persists vectors and SQLite metadata. |
| `CHROMA_COLLECTION_NAME` | `rag_knowledge_base` | ChromaDB collection name. |
| `ALLOWED_ORIGINS` | `["http://localhost:8000","http://127.0.0.1:8000"]` | JSON array of allowed CORS origins. |
| `RATE_LIMIT_QUERY` | `20/minute` | SlowAPI rate limit for `POST /query`. |
| `RATE_LIMIT_INGEST` | `10/minute` | SlowAPI rate limit for `POST /ingest`. |

---

## API Reference

> If `APP_API_KEY` is configured in `.env`, include `-H "X-API-Key: <your-key>"` on `/ingest`, `/query`, and `DELETE /documents/{doc_id}`. `GET /health` and `GET /` remain public.

### `GET /health`
Returns readiness status, live chunk count, collection name, and active models.
```bash
curl http://127.0.0.1:8000/health
```

### `POST /ingest`
Uploads, validates, chunks, embeds, and indexes a `.pdf`, `.txt`, or `.md` file. Re-uploading an identical file returns `"status": "unchanged"` with zero embedding API calls. Uploading a modified file with the same filename replaces its old chunks.
```bash
curl -X POST http://127.0.0.1:8000/ingest \
  -F "file=@sample_docs/company_policy.md"
```
**Response (`201 Created`):**
```json
{
  "status": "ingested",
  "doc_id": "9f1c2a3b4d5e6f70",
  "filename": "company_policy.md",
  "chunks_created": 2,
  "characters_extracted": 842,
  "content_sha256": "..."
}
```

### `POST /query`
Runs the LangGraph RAG workflow and returns a grounded answer with source citations.
```bash
curl -X POST http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{
    "question": "How many days a week can engineers work remotely?",
    "top_k": 4
  }'
```
Optional fields:
- `doc_id`: Restrict retrieval to a single document (`8`–`64` chars, `^[a-fA-F0-9_-]+$`).
- `top_k`: Override retrieval count (`1`–`10`).

### `DELETE /documents/{doc_id}`
Removes all indexed vector chunks for the given `doc_id`. Returns `404` if no chunks exist for that ID.
```bash
curl -X DELETE http://127.0.0.1:8000/documents/9f1c2a3b4d5e6f70
```

### Common Error Status Codes
- `400` — Empty file or invalid filename.
- `401` — Missing or invalid `X-API-Key` header (when `APP_API_KEY` is set).
- `404` — No indexed chunks found for `doc_id`.
- `413` — File exceeds `MAX_FILE_SIZE_MB`.
- `415` — Unsupported file extension (only `.pdf`, `.txt`, `.md` allowed).
- `422` — Request validation error, invalid PDF signature, encrypted/scanned PDF, invalid UTF-8, or whitespace-only file.
- `429` — Rate limit exceeded.
- `500` — Internal server error (includes `request_id` for matching server logs).

---

## Using the Web UI

- **Upload:** Drag and drop one or more `.pdf`, `.txt`, or `.md` files (uploads run sequentially to respect rate limits and SQLite locking).
- **Ask:** Press `Enter` to send or `Shift+Enter` for a newline. Use the **Scope** and **Top-K** dropdowns to narrow searches, and click **Stop** to cancel an in-flight request.
- **API Key:** If `APP_API_KEY` is set, click **API Key** in the top bar. The key is stored only in `sessionStorage` for the current browser tab.
- **Knowledge Base List:** Because the backend does not expose a `GET /documents` endpoint, the sidebar tracks documents uploaded or cited in your current browser (`localStorage`), synced against the live `total_chunks` count from `/health`. Use **Target a doc ID manually** to filter or delete documents ingested via Swagger or `curl`.

---

## Security Notes

- Generate a strong `APP_API_KEY` before exposing this service publicly:
  ```bash
  python3 -c "import secrets; print(secrets.token_urlsafe(32))"
  ```
- Authentication uses constant-time comparison (`hmac.compare_digest`).
- Retrieved document text is fenced inside `<retrieved_context>` tags and treated as untrusted data.
- The frontend enforces a strict Content Security Policy and renders LLM output/snippets using DOM text nodes (no `innerHTML`).

---

## Freeing Disk Space (Like `node_modules`)

When you are not actively working on the project, you can safely delete `.venv/` and `__pycache__/` and reinstall later:

```bash
deactivate          # if the virtual environment is active
rm -rf .venv
```

To restore:
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

**Do not delete** `.env` (your API key and config) or `chroma_db/` (your persisted embeddings), unless you intend to reset your knowledge base and re-ingest documents.

---

## Troubleshooting

- **Startup fails with `GEMINI_API_KEY is missing or still set to the placeholder value`:** Update `GEMINI_API_KEY` in `.env` with a valid key from Google AI Studio.
- **`CHUNK_OVERLAP must be strictly smaller than CHUNK_SIZE`:** Lower `CHUNK_OVERLAP` or raise `CHUNK_SIZE` in `.env`.
- **Dimension mismatch error after changing `EMBEDDING_DIMENSIONS`:** Delete `./chroma_db` and re-upload your documents.
- **PDF rejected with `No extractable text found`:** The PDF is likely scanned/image-only and requires OCR before ingestion.
- **Every query returns the fallback message:** Confirm `/health` shows `total_chunks > 0`, or try lowering `MIN_SIMILARITY_SCORE` slightly in `.env`.

---

## License

This project is licensed under the [MIT License](LICENSE).
