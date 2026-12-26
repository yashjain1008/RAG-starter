"""
Centralized Application Configuration.

AI Engineering Concept — Twelve-Factor Config & Secret Hygiene:
Never hardcode API keys, model names, or chunk sizes inside business logic.
By validating every knob at startup with Pydantic, misconfigurations fail fast
before your app serves broken or expensive requests.
"""

# functools.lru_cache: Standard library decorator that caches a function's return value
# in memory so we parse `.env` once instead of reading disk on every HTTP request.
from functools import lru_cache

# pathlib.Path: Modern, OS-independent filesystem path abstraction (handles macOS/Linux/Windows cleanly).
from pathlib import Path

# pydantic.Field: Attaches numeric bounds (ge, le), defaults, and docs to config fields.
# pydantic.SecretStr: Special string wrapper that prints as `**********` in logs and tracebacks
# so your GEMINI_API_KEY can never accidentally leak into crash reports.
# pydantic.model_validator: Runs cross-field validation after all individual fields are parsed.
from pydantic import Field, SecretStr, model_validator

# pydantic_settings.BaseSettings: Automatically loads environment variables and `.env` files
# into strongly typed Python attributes.
# pydantic_settings.SettingsConfigDict: Typed dictionary defining `.env` loading behavior.
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Validated runtime settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        # Ignore unrelated shell environment variables on macOS without throwing errors.
        extra="ignore",
        case_sensitive=False,
    )

    # --- Credentials ---
    gemini_api_key: SecretStr = Field(
        ...,
        description="Google AI Studio API key for Gemini chat and embedding models.",
    )
    app_api_key: SecretStr | None = Field(
        default=None,
        description="Optional API key clients must send in X-API-Key header.",
    )

    # --- Model Selection ---
    llm_model: str = Field(
        default="gemini-helium",
        description="Gemini chat model used for grounded answer generation.",
    )
    embedding_model: str = Field(
        default="gemini-embedding-2",
        description="Gemini embedding model that converts text into dense semantic vectors.",
    )
    # Concept — Embedding Dimensionality (Matryoshka Representation Learning):
    # Modern embedding models store the most important semantic signal in the earliest
    # vector dimensions. Truncating from 3072 -> 768 cuts memory/disk usage by 4x with
    # minimal accuracy loss.
    embedding_dimensions: int = Field(default=768, ge=128, le=3072)

    # --- Generation Hyperparameters ---
    # Concept — Temperature:
    # Controls randomness in token sampling. 0.0 makes outputs nearly deterministic and
    # strictly factual—ideal for RAG where creativity increases hallucination risk.
    llm_temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    llm_max_output_tokens: int = Field(default=1024, ge=64, le=8192)
    llm_timeout_seconds: int = Field(default=30, ge=5, le=120)
    llm_max_retries: int = Field(default=2, ge=0, le=5)

    # --- Chunking & Retrieval Hyperparameters ---
    # Concept — Chunk Size & Overlap:
    # LLMs retrieve best on focused passages (~500-1000 chars). Overlap repeats the tail
    # of chunk N at the start of chunk N+1 so sentences split across boundaries don't lose meaning.
    chunk_size: int = Field(default=800, ge=100, le=4000)
    chunk_overlap: int = Field(default=150, ge=0, le=1000)

    # Concept — Top-K Retrieval:
    # Maximum number of nearest-neighbor chunks fetched from the vector database per query.
    top_k: int = Field(default=4, ge=1, le=20)

    # Concept — Similarity Threshold (Relevance Gate):
    # Cosine similarity ranges from 0.0 (unrelated) to 1.0 (identical meaning).
    # Dropping chunks below this cutoff prevents feeding irrelevant noise to the LLM.
    min_similarity_score: float = Field(default=0.35, ge=0.0, le=1.0)

    # Concept — Context Window Budget:
    # Caps total retrieved characters sent to the LLM to control latency and token cost.
    max_context_chars: int = Field(default=12000, ge=500, le=100000)

    # --- Storage, Security & Limits ---
    max_file_size_mb: int = Field(default=10, ge=1, le=50)
    chroma_persist_dir: Path = Field(default=Path("./chroma_db"))
    chroma_collection_name: str = Field(default="rag_knowledge_base", min_length=3, max_length=63)
    allowed_origins: list[str] = Field(
        default_factory=lambda: ["http://localhost:8000", "http://127.0.0.1:8000"]
    )
    rate_limit_query: str = Field(default="20/minute")
    rate_limit_ingest: str = Field(default="10/minute")

    @property
    def max_file_size_bytes(self) -> int:
        """Converts megabytes to exact bytes for streaming upload enforcement."""
        return self.max_file_size_mb * 1024 * 1024

    @model_validator(mode="after")
    def validate_semantics(self) -> "Settings":
        """Prevents subtle misconfigurations that would fail later at runtime."""
        raw_key = self.gemini_api_key.get_secret_value().strip()
        if not raw_key or raw_key == "your_gemini_api_key_here":
            raise ValueError(
                "GEMINI_API_KEY is missing or still set to the placeholder value in .env."
            )

        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"CHUNK_OVERLAP ({self.chunk_overlap}) must be strictly smaller than "
                f"CHUNK_SIZE ({self.chunk_size}), otherwise text splitting loops infinitely."
            )

        # Treat an empty APP_API_KEY="" in .env as disabled (None).
        if self.app_api_key is not None and not self.app_api_key.get_secret_value().strip():
            self.app_api_key = None

        return self


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Singleton accessor for validated application settings."""
    return Settings()