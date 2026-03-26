import logging
import uuid

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import IngestRequest, IngestResponse, DocumentRead, ChunkRead
from app.services import ingest_service
from app.repositories import document_repository, chunk_repository

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("/ingest/url", response_model=IngestResponse, status_code=201)
def ingest_from_url(body: IngestRequest, db: Session = Depends(get_db)):
    """Download and ingest a legal document from a public URL."""
    try:
        return ingest_service.ingest_url(db=db, source_url=body.source_url, title=body.title)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.exception("[ingest/url] Unexpected error")
        raise HTTPException(status_code=500, detail="Ingestion failed due to an internal error.")


@router.post("/ingest/upload", response_model=IngestResponse, status_code=201)
def ingest_upload(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
):
    """Upload and ingest a PDF or plain text legal document."""
    allowed_types = {"application/pdf", "text/plain"}
    if file.content_type not in allowed_types:
        raise HTTPException(status_code=415, detail="Only PDF and plain text files are accepted.")

    data = file.file.read()
    try:
        return ingest_service.ingest_file(
            db=db,
            file_data=data,
            filename=file.filename or "upload",
            content_type=file.content_type or "application/octet-stream",
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    except Exception as exc:
        logger.exception("[ingest/upload] Unexpected error")
        raise HTTPException(status_code=500, detail="Ingestion failed due to an internal error.")


@router.get("/", response_model=list[DocumentRead])
def list_documents(db: Session = Depends(get_db)):
    """List all ingested documents."""
    return document_repository.get_all(db)


@router.get("/chunks/{chunk_id}", response_model=ChunkRead)
def get_chunk(chunk_id: uuid.UUID, db: Session = Depends(get_db)):
    """
    Retrieve a single chunk by its UUID.
    Used for citation verification: callers can confirm that a cited excerpt
    is genuinely present in the source chunk (anti-hallucination check).
    """
    chunk = chunk_repository.get_by_id(db, str(chunk_id))
    if not chunk:
        raise HTTPException(status_code=404, detail="Chunk not found.")
    return chunk


@router.get("/{document_id}", response_model=DocumentRead)
def get_document(document_id: uuid.UUID, db: Session = Depends(get_db)):
    doc = document_repository.get_by_id(db, str(document_id))
    if not doc:
        raise HTTPException(status_code=404, detail="Document not found.")
    return doc


@router.delete("/{document_id}", status_code=204)
def delete_document(document_id: uuid.UUID, db: Session = Depends(get_db)):
    deleted = document_repository.delete(db, str(document_id))
    if not deleted:
        raise HTTPException(status_code=404, detail="Document not found.")
