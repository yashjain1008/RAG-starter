"""
FastAPI Application Entrypoint.

AI Engineering & Backend Production Patterns in This File:
1. Lifespan Management: Heavy objects (ChromaDB client, Gemini HTTP clients, compiled
   LangGraph) are initialized ONCE on startup and shared across all requests.
2. Observability Middleware: Every request gets a unique `X-Request-ID` and server-side
   `X-Process-Time-Ms` latency header so you can trace slow requests in logs.
3. Constant-Time API Key Auth: Uses `hmac.compare_digest` (never `==`) to prevent timing
   side-channel attacks when `APP_API_KEY` is configured.
4. Rate Limiting: Protects your Gemini API quota and billing from runaway scripts or abuse.
5. Safe Error Handling: Unhandled exceptions log full stack traces internally but never
   leak secret keys, internal file paths, or raw Python tracebacks to API callers.
"""

# asyncio: Offloads CPU-bound PDF extraction & chunking to worker threads (`asyncio.to_thread`)
# so heavy uploads don't freeze FastAPI's async event loop for other users.
import asyncio

# contextlib.asynccontextmanager: Builds FastAPI's startup/shutdown lifespan context manager.
from contextlib import asynccontextmanager

# hmac: Standard library cryptographic module providing `compare_digest` for timing-safe auth.
import hmac

# logging: Standard library structured logging output.
import logging

# pathlib.Path: Resolves the static frontend directory safely regardless of cwd.
from pathlib import Path

# time: High-resolution monotonic clock (`perf_counter`) for accurate latency measurement.
import time

# uuid: Generates unique per-request correlation IDs (`X-Request-ID`) for debugging logs.
import uuid

# fastapi: Core web framework classes for routing, file uploads, headers, and dependency injection.
from fastapi import Depends, FastAPI, File, Header, HTTPException, Request, UploadFile, status

# fastapi.middleware.cors.CORSMiddleware: Restricts which browser origins can call this API.
from fastapi.middleware.cors import CORSMiddleware

# fastapi.responses.FileResponse: Serves the lightweight static frontend entry HTML.
# fastapi.responses.JSONResponse: Formats clean JSON responses for custom error handlers.
from fastapi.responses import FileResponse, JSONResponse

# fastapi.staticfiles.StaticFiles: Serves CSS/JS assets from `app/static/`.
from fastapi.staticfiles import StaticFiles

# slowapi.Limiter: Tracks per-client request counts for rate limiting.
# slowapi._rate_limit_exceeded_handler: Standard HTTP 429 JSON error handler for exceeded limits.
from slowapi import Limiter, _rate_limit_exceeded_handler

# slowapi.errors.RateLimitExceeded: Exception raised automatically when a client exceeds quota.
from slowapi.errors import RateLimitExceeded

# slowapi.util.get_remote_address: Extracts the caller's IP address as the rate-limit key.
from slowapi.util import get_remote_address

# Local project modules
from app.config import Settings, get_settings
from app.ingestion import (
    chunk_documents,
    compute_doc_id,
    compute_sha256,
    extract_documents,
    read_upload_bounded,
    sanitize_filename,
)
from app.rag_graph import build_rag_graph
from app.schemas import (
    DeleteResponse,
    HealthResponse,
    IngestResponse,
    QueryRequest,
    QueryResponse,
    SourceCitation,
)
from app.vectorstore import VectorStoreManager

# Configure clean timestamped logs.
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)

# Load settings early so CORS and rate-limit decorators can reference validated config.
settings = get_settings()

# Rate limiter keyed by client IP address.
limiter = Limiter(key_func=get_remote_address)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Initializes singletons once at server startup and logs clean shutdown."""
    logger.info("Starting Production RAG API...")
    vector_store = VectorStoreManager(settings)
    rag_graph = build_rag_graph(vector_store=vector_store, settings=settings)

    app.state.settings = settings
    app.state.vector_store = vector_store
    app.state.rag_graph = rag_graph

    yield

    logger.info("Shutting down Production RAG API.")


app = FastAPI(
    title="Production Starter RAG API (Gemini + LangGraph)",
    version="1.0.0",
    description=(
        "A clean, secure, production-ready Retrieval-Augmented Generation API "
        "built with FastAPI, LangChain, LangGraph, ChromaDB, and Google Gemini."
    ),
    lifespan=lifespan,
)

# Directory holding the lightweight single-page frontend assets.
STATIC_DIR = Path(__file__).resolve().parent / "static"

# Attach SlowAPI rate limiter to FastAPI.
app.state.limiter = limiter
app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Serve lightweight frontend assets under /static (zero extra dependencies).
app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

# Restrict Cross-Origin Resource Sharing (CORS) to explicit origins from `.env`.
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_credentials=False,
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type", "X-API-Key"],
)


@app.middleware("http")
async def request_context_middleware(request: Request, call_next):
    """Adds correlation ID and latency headers to every HTTP request/response."""
    request_id = str(uuid.uuid4())[:8]
    request.state.request_id = request_id
    start = time.perf_counter()

    response = await call_next(request)

    elapsed_ms = (time.perf_counter() - start) * 1000
    response.headers["X-Request-ID"] = request_id
    response.headers["X-Process-Time-Ms"] = f"{elapsed_ms:.2f}"
    return response


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    """
    Catches unexpected server errors (e.g., transient Gemini API outage) without leaking
    internal stack traces or API keys to external clients.
    """
    request_id = getattr(request.state, "request_id", "unknown")
    logger.exception("Unhandled error | request_id=%s | path=%s", request_id, request.url.path)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content={
            "detail": "An internal error occurred while processing your request.",
            "request_id": request_id,
        },
    )


def verify_api_key(
    x_api_key: str | None = Header(default=None, alias="X-API-Key"),
    app_settings: Settings = Depends(get_settings),
) -> None:
    """
    Optional API-key guard.
    - If `APP_API_KEY` is blank in `.env`, local development stays open.
    - If `APP_API_KEY` is set, callers MUST send matching `X-API-Key` header.
    """
    if app_settings.app_api_key is None:
        return

    expected = app_settings.app_api_key.get_secret_value()
    if not x_api_key or not hmac.compare_digest(x_api_key, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header.",
        )


@app.get("/", include_in_schema=False)
async def serve_frontend() -> FileResponse:
    """Serves the lightweight single-page frontend UI."""
    return FileResponse(STATIC_DIR / "index.html")


@app.get("/health", response_model=HealthResponse, tags=["Operations"])
async def health_check(request: Request) -> HealthResponse:
    """Readiness probe for load balancers, Docker/Kubernetes, and quick local checks."""
    vector_store: VectorStoreManager = request.app.state.vector_store
    total_chunks = await vector_store.count_chunks()
    return HealthResponse(
        status="ok",
        collection_name=settings.chroma_collection_name,
        total_chunks=total_chunks,
        llm_model=settings.llm_model,
        embedding_model=settings.embedding_model,
    )


@app.post(
    "/ingest",
    response_model=IngestResponse,
    status_code=status.HTTP_201_CREATED,
    dependencies=[Depends(verify_api_key)],
    tags=["Knowledge Base"],
)
@limiter.limit(settings.rate_limit_ingest)
async def ingest_document(
    request: Request,
    file: UploadFile = File(..., description="PDF, TXT, or Markdown file to index."),
) -> IngestResponse:
    """
    Uploads, validates, chunks, embeds, and persists a document into ChromaDB.
    Re-uploading an identical file is a fast no-op (`status="unchanged"`).
    """
    safe_name, extension = sanitize_filename(file.filename)
    file_bytes = await read_upload_bounded(file, settings.max_file_size_bytes)

    doc_id = compute_doc_id(safe_name)
    content_sha256 = compute_sha256(file_bytes)

    # Offload CPU-heavy PDF parsing and text splitting to a background thread pool.
    raw_docs = await asyncio.to_thread(extract_documents, file_bytes, safe_name, extension)
    total_chars = sum(len(d.page_content) for d in raw_docs)

    chunks = await asyncio.to_thread(
        chunk_documents,
        raw_docs,
        doc_id,
        content_sha256,
        settings.chunk_size,
        settings.chunk_overlap,
    )

    vector_store: VectorStoreManager = request.app.state.vector_store
    ingest_status, chunk_count = await vector_store.upsert_document(
        doc_id=doc_id,
        content_sha256=content_sha256,
        chunks=chunks,
    )

    return IngestResponse(
        status=ingest_status,
        doc_id=doc_id,
        filename=safe_name,
        chunks_created=chunk_count,
        characters_extracted=total_chars,
        content_sha256=content_sha256,
    )


@app.post(
    "/query",
    response_model=QueryResponse,
    dependencies=[Depends(verify_api_key)],
    tags=["RAG"],
)
@limiter.limit(settings.rate_limit_query)
async def query_knowledge_base(
    request: Request,
    payload: QueryRequest,
) -> QueryResponse:
    """Executes the LangGraph RAG pipeline and returns a grounded answer with citations."""
    start = time.perf_counter()
    rag_graph = request.app.state.rag_graph

    final_state = await rag_graph.ainvoke(
        {
            "question": payload.question,
            "doc_id_filter": payload.doc_id,
            "top_k": payload.top_k or settings.top_k,
            "retrieved_chunks": [],
            "context_text": "",
            "answer": "",
            "grounded": False,
        }
    )

    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    citations = [
        SourceCitation(
            doc_id=chunk["doc_id"],
            source=chunk["source"],
            page=chunk["page"],
            chunk_index=chunk["chunk_index"],
            similarity_score=chunk["similarity_score"],
            # Preview snippet capped at 240 chars so API responses stay lightweight.
            snippet=(
                chunk["content"][:240] + "..."
                if len(chunk["content"]) > 240
                else chunk["content"]
            ),
        )
        for chunk in final_state["retrieved_chunks"]
    ]

    return QueryResponse(
        answer=final_state["answer"],
        grounded=final_state["grounded"],
        citations=citations,
        retrieved_chunks=len(citations),
        latency_ms=latency_ms,
        model=settings.llm_model,
    )


@app.delete(
    "/documents/{doc_id}",
    response_model=DeleteResponse,
    dependencies=[Depends(verify_api_key)],
    tags=["Knowledge Base"],
)
async def delete_document(request: Request, doc_id: str) -> DeleteResponse:
    """Removes all vector chunks associated with a specific `doc_id`."""
    vector_store: VectorStoreManager = request.app.state.vector_store
    removed = await vector_store.delete_document(doc_id)
    if removed == 0:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No indexed chunks found for doc_id '{doc_id}'.",
        )
    return DeleteResponse(deleted=True, doc_id=doc_id, chunks_removed=removed)