"""
API Request & Response Data Contracts (Schemas).

AI Engineering Concept — Schema Validation & Defensive Boundaries:
Every external user input is untrusted. Pydantic v2 validates types, trims whitespace,
strips dangerous control characters, and bounds string lengths BEFORE any input ever
touches your embeddings model or LLM prompt.
"""

# re: Standard library regular expressions module used here to strip hidden control characters.
import re

# typing.Literal: Restricts a string field to an exact closed set of allowed values.
from typing import Literal

# pydantic.BaseModel: Base class for strongly typed JSON serialization/deserialization.
# pydantic.Field: Declares constraints (min_length, max_length, ge, le) and OpenAPI examples.
# pydantic.field_validator: Runs custom sanitization logic on individual fields.
from pydantic import BaseModel, Field, field_validator


# Matches ASCII control characters except newline (\n) and tab (\t).
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")


class QueryRequest(BaseModel):
    """Payload accepted by POST /query."""

    question: str = Field(
        ...,
        min_length=2,
        max_length=1000,
        description="Natural-language question to answer using indexed documents.",
        examples=["What is the company remote work policy?"],
    )
    doc_id: str | None = Field(
        default=None,
        min_length=8,
        max_length=64,
        pattern=r"^[a-fA-F0-9_-]+$",
        description="Optional metadata filter to restrict search to a single document ID.",
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=10,
        description="Optional override for how many chunks to retrieve (default from .env).",
    )

    @field_validator("question")
    @classmethod
    def sanitize_question(cls, value: str) -> str:
        """Removes hidden control characters and rejects whitespace-only queries."""
        cleaned = _CONTROL_CHARS_RE.sub("", value).strip()
        if len(cleaned) < 2:
            raise ValueError("Question must contain at least 2 non-whitespace characters.")
        return cleaned


class SourceCitation(BaseModel):
    """
    Concept — Provenance / Citations:
    Production RAG systems must show *where* an answer came from so humans can verify
    facts and spot retrieval mistakes quickly.
    """

    doc_id: str
    source: str
    page: int | None = None
    chunk_index: int
    similarity_score: float = Field(ge=0.0, le=1.0)
    snippet: str


class QueryResponse(BaseModel):
    """Structured response returned by POST /query."""

    answer: str
    grounded: bool = Field(
        description="True if relevant chunks were found and used; False if fallback triggered."
    )
    citations: list[SourceCitation]
    retrieved_chunks: int
    latency_ms: float
    model: str


class IngestResponse(BaseModel):
    """Structured response returned by POST /ingest."""

    status: Literal["ingested", "unchanged"]
    doc_id: str
    filename: str
    chunks_created: int
    characters_extracted: int
    content_sha256: str


class DeleteResponse(BaseModel):
    """Structured response returned by DELETE /documents/{doc_id}."""

    deleted: bool
    doc_id: str
    chunks_removed: int


class HealthResponse(BaseModel):
    """Operational readiness & diagnostics returned by GET /health."""

    status: Literal["ok"]
    collection_name: str
    total_chunks: int
    llm_model: str
    embedding_model: str