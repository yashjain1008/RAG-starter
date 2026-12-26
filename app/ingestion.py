"""
Secure Document Ingestion & Chunking Pipeline.

AI Engineering Concepts in This File:
1. Ingestion Pipeline: Raw files (.pdf, .txt, .md) -> Security Validation -> Text Extraction
   -> Cleaning -> Recursive Chunking -> Metadata Enrichment -> Vector Indexing.
2. Why In-Memory Parsing? Never save untrusted user uploads directly to your server's disk
   if you can parse them from RAM (`io.BytesIO`). It eliminates path-traversal attacks and
   leftover temp-file disk leaks.
3. Recursive Character Chunking: Splits text by trying natural boundaries in priority order
   (paragraphs `\n\n` -> lines `\n` -> sentences `. ` -> spaces -> characters) so semantic
   units stay intact as much as possible.
4. Deterministic Document IDs & Content Hashing: Hashing the filename produces a stable
   `doc_id` for updates/deletes; hashing file bytes (`SHA-256`) detects unchanged re-uploads.
"""

# hashlib: Standard library cryptographic hashing module (SHA-256) for idempotency & doc IDs.
import hashlib

# io: Standard library in-memory byte stream (`BytesIO`) so pypdf reads uploads without disk I/O.
import io

# pathlib.Path: Safely extracts only the base filename (strips directory traversal like `../../`).
from pathlib import Path

# re: Standard library regular expressions for filename sanitization and whitespace normalization.
import re

# fastapi.HTTPException: Raises clean HTTP status codes (400, 413, 415, 422) with JSON errors.
# fastapi.UploadFile: FastAPI's async file upload wrapper supporting chunked streaming reads.
from fastapi import HTTPException, UploadFile, status

# langchain_core.documents.Document: Standardized text + metadata container used across LangChain.
from langchain_core.documents import Document

# langchain_text_splitters.RecursiveCharacterTextSplitter: Industry-standard text chunker
# that preserves paragraphs and sentences while enforcing max chunk length and overlap.
from langchain_text_splitters import RecursiveCharacterTextSplitter

# pypdf.PdfReader: Extracts text from PDF pages directly from a byte stream.
# pypdf.errors.PdfReadError: Specific exception raised when a PDF is corrupted or malformed.
from pypdf import PdfReader
from pypdf.errors import PdfReadError


# Explicit allowlist of supported file extensions (never rely on denylists).
ALLOWED_EXTENSIONS = {".pdf", ".txt", ".md"}

# Magic bytes: Every valid PDF file starts with the ASCII signature `%PDF-`.
# Checking magic bytes catches attackers renaming malware.exe -> fake.pdf.
PDF_MAGIC_BYTES = b"%PDF-"

# Read uploaded files in 1 MB chunks to protect RAM from oversized uploads.
READ_CHUNK_BYTES = 1024 * 1024

# Minimum useful characters in a chunk (filters out stray page numbers like "1" or "---").
MIN_CHUNK_CHARS = 20

_SAFE_FILENAME_RE = re.compile(r"[^a-zA-Z0-9._ -]")
_EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")


def sanitize_filename(raw_filename: str | None) -> tuple[str, str]:
    """
    Validates and sanitizes an uploaded filename.
    Returns `(safe_filename, lowercase_extension)`.
    """
    if not raw_filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file must have a valid filename.",
        )

    # Path(...).name strips any directory components (e.g., "../../etc/passwd" -> "passwd").
    base_name = Path(raw_filename).name.strip()
    safe_name = _SAFE_FILENAME_RE.sub("_", base_name)
    extension = Path(safe_name).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        allowed_str = ", ".join(sorted(ALLOWED_EXTENSIONS))
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=f"Unsupported file type '{extension or 'none'}'. Allowed: {allowed_str}.",
        )

    return safe_name, extension


async def read_upload_bounded(upload_file: UploadFile, max_bytes: int) -> bytes:
    """
    Streams an uploaded file in 1 MB chunks and aborts immediately if it exceeds `max_bytes`.
    Edge Case Prevented: Calling `await upload_file.read()` naively on a 2 GB file would
    exhaust RAM before your size check even runs (Denial-of-Service / OOM).
    """
    chunks: list[bytes] = []
    total_bytes = 0

    while True:
        block = await upload_file.read(READ_CHUNK_BYTES)
        if not block:
            break
        total_bytes += len(block)
        if total_bytes > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"File exceeds maximum allowed size of {max_bytes // (1024 * 1024)} MB.",
            )
        chunks.append(block)

    if total_bytes == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty (0 bytes).",
        )

    return b"".join(chunks)


def compute_doc_id(filename: str) -> str:
    """Creates a stable 16-character hex ID derived from the lowercase sanitized filename."""
    return hashlib.sha256(filename.lower().encode("utf-8")).hexdigest()[:16]


def compute_sha256(data: bytes) -> str:
    """Computes a cryptographic fingerprint of raw file bytes to detect unchanged re-uploads."""
    return hashlib.sha256(data).hexdigest()


def _clean_text(text: str) -> str:
    """Removes null bytes (which crash some databases/tokenizers) and excess blank lines."""
    no_nulls = text.replace("\x00", "")
    normalized = no_nulls.replace("\r\n", "\n").replace("\r", "\n")
    return _EXCESS_NEWLINES_RE.sub("\n\n", normalized).strip()


def extract_documents(file_bytes: bytes, filename: str, extension: str) -> list[Document]:
    """
    Parses raw bytes into LangChain `Document` objects with clean text and source metadata.
    Runs CPU-bound parsing; call via `asyncio.to_thread` from async endpoints.
    """
    if extension == ".pdf":
        # Magic-byte verification prevents spoofed file extensions.
        if not file_bytes.startswith(PDF_MAGIC_BYTES):
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="File has a .pdf extension but invalid PDF file signature.",
            )

        try:
            reader = PdfReader(io.BytesIO(file_bytes))
        except PdfReadError as exc:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=f"Could not parse PDF file (corrupted or unsupported format): {exc}",
            ) from exc

        if reader.is_encrypted:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail="Password-protected PDFs are not supported. Please unlock the PDF first.",
            )

        docs: list[Document] = []
        for page_num, page in enumerate(reader.pages, start=1):
            raw_text = page.extract_text() or ""
            cleaned = _clean_text(raw_text)
            if cleaned:
                docs.append(
                    Document(
                        page_content=cleaned,
                        metadata={"source": filename, "page": page_num},
                    )
                )

        if not docs:
            # Edge Case: Scanned PDFs contain embedded images, not selectable text.
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
                detail=(
                    "No extractable text found in this PDF. It appears to be scanned/image-only "
                    "and requires OCR before ingestion."
                ),
            )
        return docs

    # Plain text (.txt) and Markdown (.md)
    try:
        # `utf-8-sig` gracefully strips UTF-8 Byte Order Marks (BOM) common in exported text files.
        decoded = file_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Text file must be valid UTF-8 encoded text.",
        ) from exc

    cleaned = _clean_text(decoded)
    if not cleaned:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Uploaded text file contains only whitespace.",
        )

    return [Document(page_content=cleaned, metadata={"source": filename})]


def chunk_documents(
    raw_docs: list[Document],
    doc_id: str,
    content_sha256: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Document]:
    """
    Splits extracted documents into overlapping chunks and attaches Chroma-safe metadata.

    Edge Case Prevented:
    ChromaDB strictly rejects `None` as a metadata value (only str, int, float, bool allowed).
    We therefore only include `page` when it is a real integer (PDFs).
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", " ", ""],
        strip_whitespace=True,
    )
    split_docs = splitter.split_documents(raw_docs)

    # Filter out tiny noise fragments unless filtering would leave zero chunks.
    meaningful = [d for d in split_docs if len(d.page_content) >= MIN_CHUNK_CHARS]
    final_docs = meaningful if meaningful else split_docs

    enriched: list[Document] = []
    for idx, chunk in enumerate(final_docs):
        meta: dict[str, str | int | float | bool] = {
            "doc_id": doc_id,
            "source": str(chunk.metadata.get("source", "unknown")),
            "chunk_index": idx,
            "content_sha256": content_sha256,
        }
        if isinstance(chunk.metadata.get("page"), int):
            meta["page"] = chunk.metadata["page"]

        enriched.append(Document(page_content=chunk.page_content, metadata=meta))

    return enriched