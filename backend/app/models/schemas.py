from __future__ import annotations
import uuid
from datetime import datetime
from typing import Literal, Optional, List

from pydantic import BaseModel, ConfigDict, Field


# ── Document schemas ──────────────────────────────────────────────────────────

class DocumentCreate(BaseModel):
    title: str
    source_url: Optional[str] = None
    file_path: Optional[str] = None


class DocumentRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    title: str
    source_url: Optional[str]
    file_path: Optional[str]
    total_chunks: int
    created_at: datetime


# ── Chunk schemas ─────────────────────────────────────────────────────────────

class ChunkCreate(BaseModel):
    document_id: uuid.UUID
    chunk_index: int
    content: str
    section_title: Optional[str] = None
    page_number: Optional[int] = None
    char_start: Optional[int] = None
    char_end: Optional[int] = None
    embedding: Optional[List[float]] = None


class ChunkRead(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    document_id: uuid.UUID
    chunk_index: int
    content: str
    section_title: Optional[str]
    page_number: Optional[int]
    char_start: Optional[int]
    char_end: Optional[int]


# ── Query / Answer schemas ────────────────────────────────────────────────────

class QueryRequest(BaseModel):
    question: str = Field(..., min_length=5, max_length=2000)
    document_ids: Optional[List[str]] = Field(
        default=None,
        description="Optional list of document IDs to scope the search. Omit to search all documents.",
    )
    top_k: Optional[int] = Field(default=None, ge=1, le=20)


class Citation(BaseModel):
    document_id: str
    document_title: str
    chunk_id: str
    section_title: Optional[str]
    page_number: Optional[int]
    excerpt: str


class QueryResponse(BaseModel):
    answer: str
    citations: List[Citation]
    confidence: Literal["high", "medium", "low", "insufficient"]
    query_used: str
    retrieved_chunks: int = 0
    latency_ms: Optional[float] = None
    charter_version: str = ""
    tokens_used: Optional[int] = None


# ── Ingest schemas ────────────────────────────────────────────────────────────

class IngestRequest(BaseModel):
    source_url: str = Field(..., description="Public URL of a PDF or text legal document.")
    title: Optional[str] = None


class IngestResponse(BaseModel):
    document_id: str
    title: str
    total_chunks: int
    message: str
