"""
Ingestion & Chunking Service
============================
Responsibilities:
  1. Download a document from a URL (PDF or plain text).
  2. Parse the PDF and extract text with page metadata.
  3. Split text with a section-aware strategy:
     - Detect section / paragraph headers via regex patterns common in legal docs
       (e.g. Roman numerals, numbered sections, ALL-CAPS headings, "§" symbols).
     - Chunk by detected section first; if a section exceeds chunk_size, split further
       with a sliding window that preserves overlap.
  4. Embed each chunk via OpenAI text-embedding-3-small.
  5. Persist Document + DocumentChunks to PostgreSQL/pgvector.

Chunking Rationale
------------------
Legal documents have meaningful structural boundaries: sections, subsections, and
numbered provisions. Crossing these boundaries dilutes specificity and hurts retrieval
precision. The strategy is therefore:
  - Prefer section boundaries over arbitrary character counts.
  - Allow controlled overlap (150 chars default) so that split sentences near boundaries
    remain findable from either adjacent chunk.
  - Store `section_title` and `page_number` in metadata for citation display.
"""

from __future__ import annotations

import re
import time
import logging
import ipaddress
import socket
from io import BytesIO
from typing import List, Optional
from urllib.parse import urlparse

import httpx
from pypdf import PdfReader
from openai import OpenAI
from sqlalchemy.orm import Session

from app.config import env
from app.models import DocumentCreate, ChunkCreate, IngestResponse
from app.repositories import document_repository, chunk_repository

logger = logging.getLogger(__name__)

# ── Regex patterns for legal section detection ────────────────────────────────
_SECTION_PATTERNS = [
    re.compile(r"^\s*(?:SECTION|SEC\.?)\s+\d+", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^\s*§+\s*\d[\d\.]*", re.MULTILINE),
    re.compile(r"^\s*(?:Article|ARTICLE)\s+[IVXLCDM\d]+", re.IGNORECASE | re.MULTILINE),
    re.compile(r"^\s*[IVXLCDM]{1,5}\.\s+[A-Z]", re.MULTILINE),   # Roman numeral headings
    re.compile(r"^\s*\d+\.\s+[A-Z]", re.MULTILINE),               # 1. HEADING
    re.compile(r"^[A-Z][A-Z\s]{4,60}$", re.MULTILINE),            # ALL-CAPS headings
]


def _is_section_header(line: str) -> bool:
    line = line.strip()
    if not line:
        return False
    return any(p.match(line) for p in _SECTION_PATTERNS)


def _split_into_sections(text: str) -> List[dict]:
    """
    Split text by detected section headers.
    Returns list of dicts: {title, content, char_start}
    """
    sections: List[dict] = []
    current_title: str = "Preamble"
    current_start: int = 0
    current_lines: List[str] = []

    for line in text.splitlines(keepends=True):
        if _is_section_header(line):
            if current_lines:
                body = "".join(current_lines).strip()
                if body:
                    sections.append({
                        "title": current_title,
                        "content": body,
                        "char_start": current_start,
                    })
            current_title = line.strip()
            current_start += len("".join(current_lines))
            current_lines = [line]
        else:
            current_lines.append(line)

    # flush last section
    if current_lines:
        body = "".join(current_lines).strip()
        if body:
            sections.append({
                "title": current_title,
                "content": body,
                "char_start": current_start,
            })

    return sections if sections else [{"title": "Document", "content": text.strip(), "char_start": 0}]


def _sliding_window_chunks(
    text: str,
    chunk_size: int,
    overlap: int,
) -> List[tuple[str, int, int]]:
    """
    Split text into (chunk_text, char_start, char_end) tuples using a sliding window.
    Attempts to break on sentence boundaries ('. ') when possible.
    """
    chunks: List[tuple[str, int, int]] = []
    start = 0
    length = len(text)

    while start < length:
        end = min(start + chunk_size, length)

        # Try to break on sentence boundary within the last 20% of the window
        if end < length:
            boundary_zone = text[start + int(chunk_size * 0.8): end]
            last_period = boundary_zone.rfind(". ")
            if last_period != -1:
                end = start + int(chunk_size * 0.8) + last_period + 2

        chunk = text[start:end].strip()
        if chunk:
            chunks.append((chunk, start, end))

        start = max(start + 1, end - overlap)

    return chunks


def _chunk_document(
    full_text: str,
    page_map: List[tuple[int, int]],  # (page_number, char_offset_start)
    chunk_size: int,
    overlap: int,
) -> List[dict]:
    """
    Produce final chunks with section/page metadata.
    page_map: sorted list of (page_number, cumulative_char_offset).
    """
    def _page_for_offset(offset: int) -> int:
        page = 1
        for pg, pg_start in page_map:
            if offset >= pg_start:
                page = pg
            else:
                break
        return page

    sections = _split_into_sections(full_text)
    chunks: List[dict] = []

    for section in sections:
        sec_text = section["content"]
        sec_title = section["title"]
        sec_offset = section["char_start"]

        if len(sec_text) <= chunk_size:
            page = _page_for_offset(sec_offset)
            chunks.append({
                "content": sec_text,
                "section_title": sec_title,
                "page_number": page,
                "char_start": sec_offset,
                "char_end": sec_offset + len(sec_text),
            })
        else:
            for sub_text, rel_start, rel_end in _sliding_window_chunks(sec_text, chunk_size, overlap):
                abs_start = sec_offset + rel_start
                abs_end = sec_offset + rel_end
                page = _page_for_offset(abs_start)
                chunks.append({
                    "content": sub_text,
                    "section_title": sec_title,
                    "page_number": page,
                    "char_start": abs_start,
                    "char_end": abs_end,
                })

    return chunks


def _extract_pdf(data: bytes) -> tuple[str, List[tuple[int, int]]]:
    """Return (full_text, page_map). page_map is [(page_num, cumulative_offset)]."""
    reader = PdfReader(BytesIO(data))
    text_parts: List[str] = []
    page_map: List[tuple[int, int]] = []
    cumulative = 0

    for i, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        page_map.append((i, cumulative))
        text_parts.append(page_text)
        cumulative += len(page_text)

    return "\n".join(text_parts), page_map


def _extract_text_file(data: bytes) -> tuple[str, List[tuple[int, int]]]:
    text = data.decode("utf-8", errors="replace")
    return text, [(1, 0)]


def _embed_batch(client: OpenAI, texts: List[str], batch_size: int = 50) -> List[List[float]]:
    """Embed texts in batches, return list of embedding vectors."""
    all_embeddings: List[List[float]] = []
    for i in range(0, len(texts), batch_size):
        batch = texts[i: i + batch_size]
        response = client.embeddings.create(
            model=env.openai_embedding_model,
            input=batch,
        )
        all_embeddings.extend([item.embedding for item in response.data])
        if i + batch_size < len(texts):
            time.sleep(0.2)  # gentle rate-limit buffer
    return all_embeddings


def _validate_url(url: str) -> None:
    """Reject non-http(s) schemes and private/loopback network addresses (SSRF prevention)."""
    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https"):
        raise ValueError(f"Only http/https URLs are allowed (got {parsed.scheme!r}).")
    hostname = parsed.hostname or ""
    try:
        ip = ipaddress.ip_address(socket.gethostbyname(hostname))
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            raise ValueError("Requests to private or internal network addresses are not allowed.")
    except socket.gaierror:
        pass  # unresolvable host — httpx will handle the connection error


class IngestService:
    def __init__(self) -> None:
        self._openai = OpenAI(api_key=env.openai_api_key)

    def ingest_url(self, db: Session, source_url: str, title: Optional[str] = None) -> IngestResponse:
        _validate_url(source_url)
        logger.info(f"[ingest] Downloading {source_url}")
        # follow_redirects=False: each redirect is re-validated to prevent SSRF via
        # open-redirect chains (e.g. https://public.com → http://169.254.169.254/).
        response = httpx.get(source_url, follow_redirects=False, timeout=60)
        if response.is_redirect:
            redirect_url = str(response.headers.get("location", ""))
            _validate_url(redirect_url)
            logger.info(f"[ingest] Following validated redirect → {redirect_url}")
            response = httpx.get(redirect_url, follow_redirects=False, timeout=60)
        response.raise_for_status()

        content_type = response.headers.get("content-type", "")
        data = response.content

        if "pdf" in content_type or source_url.lower().endswith(".pdf"):
            full_text, page_map = _extract_pdf(data)
        else:
            full_text, page_map = _extract_text_file(data)

        if not full_text.strip():
            raise ValueError("Document appears to contain no extractable text. Scanned PDFs require OCR pre-processing.")

        if not title:
            title = source_url.split("/")[-1].replace("-", " ").replace("_", " ").split(".")[0][:100]

        return self._ingest(db=db, full_text=full_text, page_map=page_map, title=title, source_url=source_url)

    def ingest_file(self, db: Session, file_data: bytes, filename: str, content_type: str) -> IngestResponse:
        logger.info(f"[ingest] Processing uploaded file: {filename}")
        if "pdf" in content_type or filename.lower().endswith(".pdf"):
            full_text, page_map = _extract_pdf(file_data)
        else:
            full_text, page_map = _extract_text_file(file_data)

        if not full_text.strip():
            raise ValueError("Document appears to contain no extractable text. Scanned PDFs require OCR pre-processing.")

        title = filename.rsplit(".", 1)[0].replace("-", " ").replace("_", " ")[:100]
        return self._ingest(db=db, full_text=full_text, page_map=page_map, title=title)

    def _ingest(
        self,
        db: Session,
        full_text: str,
        page_map: List[tuple[int, int]],
        title: str,
        source_url: Optional[str] = None,
    ) -> IngestResponse:
        # 1. Chunk
        raw_chunks = _chunk_document(
            full_text=full_text,
            page_map=page_map,
            chunk_size=env.rag_chunk_size,
            overlap=env.rag_chunk_overlap,
        )
        logger.info(f"[ingest] '{title}': {len(raw_chunks)} chunks produced")

        # 2. Embed
        texts = [c["content"] for c in raw_chunks]
        embeddings = _embed_batch(self._openai, texts)

        # 3. Persist document
        doc = document_repository.create(
            db,
            DocumentCreate(title=title, source_url=source_url),
        )

        # 4. Persist chunks
        chunk_creates = [
            ChunkCreate(
                document_id=doc.id,
                chunk_index=idx,
                content=raw_chunks[idx]["content"],
                section_title=raw_chunks[idx].get("section_title"),
                page_number=raw_chunks[idx].get("page_number"),
                char_start=raw_chunks[idx].get("char_start"),
                char_end=raw_chunks[idx].get("char_end"),
                embedding=embeddings[idx],
            )
            for idx in range(len(raw_chunks))
        ]
        chunk_repository.bulk_insert(db, chunk_creates)
        document_repository.update_total_chunks(db, doc.id, len(chunk_creates))

        return IngestResponse(
            document_id=str(doc.id),
            title=doc.title,
            total_chunks=len(chunk_creates),
            message=f"Document ingested successfully with {len(chunk_creates)} chunks.",
        )


ingest_service = IngestService()
