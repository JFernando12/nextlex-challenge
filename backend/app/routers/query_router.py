import logging

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.db import get_db
from app.models import QueryRequest, QueryResponse
from app.services import qa_service

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/query", tags=["query"])


@router.post("/", response_model=QueryResponse)
def query(body: QueryRequest, db: Session = Depends(get_db)):
    """
    Ask a legal question over the ingested document corpus.
    Returns a grounded answer with source citations.
    """
    try:
        return qa_service.answer(db=db, request=body)
    except Exception:
        logger.exception("[query] Unexpected error")
        raise HTTPException(status_code=500, detail="An internal error occurred while processing the query.")
