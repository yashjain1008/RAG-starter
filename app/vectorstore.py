"""
Vector Store & Asymmetric Embeddings Layer.

AI Engineering Concepts in This File:
1. Embeddings: Dense lists of floating-point numbers (e.g., 768 numbers) representing the
   *semantic meaning* of text. Similar meanings land close together in vector space.
2. Asymmetric Retrieval: A short question ("remote work rules?") looks structurally
   different from a long policy paragraph. Google's embedding models optimize for this
   via distinct `task_type` hints: RETRIEVAL_DOCUMENT vs. RETRIEVAL_QUERY.
3. HNSW & Cosine Distance: ChromaDB uses HNSW (Hierarchical Navigable Small World), an
   approximate nearest-neighbor graph index, to search vectors in milliseconds. We force
   `hnsw:space = cosine` so similarity measures angle (meaning) rather than vector length.
4. Concurrency Locking: Local ChromaDB stores metadata in SQLite. Wrapping writes in an
   `asyncio.Lock` prevents SQLite "database is locked" crashes under concurrent uploads.
"""

# asyncio: Python's built-in asynchronous concurrency library (locks + thread offloading).
import asyncio

# logging: Standard library structured logging framework for server observability.
import logging

# typing.Any: Type hint for dynamic dictionary/metadata values.
from typing import Any

# langchain_chroma.Chroma: LangChain's official wrapper around ChromaDB for storing and
# searching vector embeddings persistently on disk.
from langchain_chroma import Chroma

# langchain_core.documents.Document: Standard LangChain container holding `page_content`
# (text) and `metadata` (dictionary of filename, page, doc_id, etc.).
from langchain_core.documents import Document

# langchain_core.embeddings.Embeddings: Abstract base class defining the standard LangChain
# embedding contract (embed_documents, embed_query, aembed_documents, aembed_query).
from langchain_core.embeddings import Embeddings

# langchain_google_genai.GoogleGenerativeAIEmbeddings: Official Google GenAI SDK adapter
# that sends text batches to Google's Gemini embedding API.
from langchain_google_genai import GoogleGenerativeAIEmbeddings

# app.config.Settings: Our validated application configuration object.
from app.config import Settings

logger = logging.getLogger(__name__)

# Batch size for embedding + SQLite writes.
# Keeps us well under both Gemini's per-request batch cap and macOS SQLite variable limits.
UPSERT_BATCH_SIZE = 50


class DualTaskGeminiEmbeddings(Embeddings):
    """
    Production wrapper that routes document indexing and user queries through
    specialized Gemini task types while exposing a single LangChain Embeddings interface.
    """

    def __init__(self, settings: Settings) -> None:
        api_key = settings.gemini_api_key.get_secret_value()

        # Used when indexing document chunks into ChromaDB.
        self._doc_embedder = GoogleGenerativeAIEmbeddings(
            model=settings.embedding_model,
            google_api_key=api_key,
            output_dimensionality=settings.embedding_dimensions,
            task_type="RETRIEVAL_DOCUMENT",
        )

        # Used when converting a live user's question into a search vector.
        self._query_embedder = GoogleGenerativeAIEmbeddings(
            model=settings.embedding_model,
            google_api_key=api_key,
            output_dimensionality=settings.embedding_dimensions,
            task_type="RETRIEVAL_QUERY",
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._doc_embedder.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._query_embedder.embed_query(text)

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return await self._doc_embedder.aembed_documents(texts)

    async def aembed_query(self, text: str) -> list[float]:
        return await self._query_embedder.aembed_query(text)


class VectorStoreManager:
    """
    Thread-safe, async-friendly facade over ChromaDB.
    Keeping vector-DB code isolated here means you can later swap ChromaDB for Qdrant,
    pgvector, or Pinecone by editing ONLY this file.
    """

    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._write_lock = asyncio.Lock()

        # Ensure persistence directory exists on disk before Chroma opens SQLite.
        settings.chroma_persist_dir.mkdir(parents=True, exist_ok=True)

        self._embeddings = DualTaskGeminiEmbeddings(settings)
        self._store = Chroma(
            collection_name=settings.chroma_collection_name,
            embedding_function=self._embeddings,
            persist_directory=str(settings.chroma_persist_dir),
            # CRITICAL: Chroma defaults to L2 (Euclidean) distance. For reduced-dimension
            # embeddings (e.g., 768-dim MRL), cosine space is strictly more accurate.
            collection_metadata={"hnsw:space": "cosine"},
        )
        logger.info(
            "VectorStore initialized | collection=%s | dir=%s | dims=%d",
            settings.chroma_collection_name,
            settings.chroma_persist_dir,
            settings.embedding_dimensions,
        )

    async def count_chunks(self) -> int:
        """Returns total indexed chunks without blocking the FastAPI event loop."""
        return await asyncio.to_thread(self._store._collection.count)

    async def upsert_document(
        self,
        doc_id: str,
        content_sha256: str,
        chunks: list[Document],
    ) -> tuple[str, int]:
        """
        Idempotently stores a document's chunks:
        - If the exact same file (same doc_id + same SHA-256) is already indexed, skips work.
        - If the file was edited (same doc_id + new SHA-256), removes old chunks first so
          no stale/orphan chunks pollute search results, then embeds & inserts in batches.
        """
        async with self._write_lock:
            existing: dict[str, Any] = await asyncio.to_thread(
                self._store._collection.get,
                where={"doc_id": doc_id},
                include=["metadatas"],
            )
            existing_ids: list[str] = existing.get("ids") or []
            existing_metas: list[dict[str, Any]] = existing.get("metadatas") or []

            # Fast path: Identical content already exists -> zero API cost!
            if existing_ids and existing_metas:
                existing_hash = existing_metas[0].get("content_sha256")
                if existing_hash == content_sha256:
                    logger.info(
                        "Skipping unchanged document | doc_id=%s | existing_chunks=%d",
                        doc_id,
                        len(existing_ids),
                    )
                    return "unchanged", len(existing_ids)

                # File content changed: purge stale chunks before re-indexing.
                logger.info(
                    "Updating modified document | doc_id=%s | removing_old_chunks=%d",
                    doc_id,
                    len(existing_ids),
                )
                await asyncio.to_thread(self._store._collection.delete, ids=existing_ids)

            # Insert in bounded batches to respect Gemini API & SQLite limits.
            for start in range(0, len(chunks), UPSERT_BATCH_SIZE):
                batch_docs = chunks[start : start + UPSERT_BATCH_SIZE]
                batch_ids = [f"{doc_id}_{start + idx}" for idx in range(len(batch_docs))]
                await self._store.aadd_documents(documents=batch_docs, ids=batch_ids)

            logger.info("Ingested document | doc_id=%s | chunks=%d", doc_id, len(chunks))
            return "ingested", len(chunks)

    async def search(
        self,
        query: str,
        k: int,
        doc_id_filter: str | None = None,
    ) -> list[tuple[Document, float]]:
        """
        Performs semantic vector search and converts Chroma's cosine *distance* into
        an intuitive cosine *similarity* score in [0.0, 1.0].

        Math Note:
        In Chroma with `hnsw:space = cosine`:
            cosine_distance = 1.0 - cosine_similarity   (range: 0.0 identical -> 2.0 opposite)
        Therefore:
            cosine_similarity = clamp(1.0 - cosine_distance, 0.0, 1.0)
        """
        total_chunks = await self.count_chunks()
        if total_chunks == 0:
            # Edge case: Empty knowledge base. Avoid querying an empty HNSW index.
            return []

        # Edge case: Requesting k > total_chunks triggers Chroma warnings/errors.
        effective_k = min(k, total_chunks)
        chroma_filter = {"doc_id": doc_id_filter} if doc_id_filter else None

        # When filtering by a single doc_id, clamp k to that document's chunk count too.
        if chroma_filter is not None:
            doc_records = await asyncio.to_thread(
                self._store._collection.get,
                where=chroma_filter,
                include=[],
            )
            doc_chunk_count = len(doc_records.get("ids") or [])
            if doc_chunk_count == 0:
                return []
            effective_k = min(effective_k, doc_chunk_count)

        raw_results = await self._store.asimilarity_search_with_score(
            query=query,
            k=effective_k,
            filter=chroma_filter,
        )

        scored_results: list[tuple[Document, float]] = []
        for doc, cosine_distance in raw_results:
            # Clamp handles tiny floating-point precision drift (e.g., distance = -1e-7).
            similarity = max(0.0, min(1.0, 1.0 - float(cosine_distance)))
            scored_results.append((doc, round(similarity, 4)))

        # Sort highest similarity first.
        scored_results.sort(key=lambda item: item[1], reverse=True)
        return scored_results

    async def delete_document(self, doc_id: str) -> int:
        """Deletes every chunk belonging to `doc_id` and returns how many were removed."""
        async with self._write_lock:
            existing = await asyncio.to_thread(
                self._store._collection.get,
                where={"doc_id": doc_id},
                include=[],
            )
            ids_to_delete: list[str] = existing.get("ids") or []
            if not ids_to_delete:
                return 0

            await asyncio.to_thread(self._store._collection.delete, ids=ids_to_delete)
            logger.info("Deleted document | doc_id=%s | chunks_removed=%d", doc_id, len(ids_to_delete))
            return len(ids_to_delete)