from __future__ import annotations
from typing import List, Optional

from sqlalchemy import text
from sqlalchemy.orm import Session

from app.db.models import DocumentChunk
from app.models import ChunkCreate


class ChunkRepository:
    def bulk_insert(self, db: Session, chunks: List[ChunkCreate]) -> int:
        """Insert chunks in batches and return total inserted."""
        db_chunks = [
            DocumentChunk(
                document_id=c.document_id,
                chunk_index=c.chunk_index,
                content=c.content,
                section_title=c.section_title,
                page_number=c.page_number,
                char_start=c.char_start,
                char_end=c.char_end,
                embedding=c.embedding,
            )
            for c in chunks
        ]
        db.add_all(db_chunks)
        db.commit()
        return len(db_chunks)

    def similarity_search(
        self,
        db: Session,
        query_embedding: List[float],
        top_k: int = 8,
        document_ids: Optional[List[str]] = None,
    ) -> List[tuple]:
        """
        Cosine similarity search via pgvector.
        Returns list of (chunk, distance) tuples ordered by ascending distance (closer = better).

        ef_search=200 increases the HNSW beam width at query time for higher recall
        at the cost of slightly more CPU — negligible for prototype corpora.
        """
        db.execute(text("SET LOCAL hnsw.ef_search = 200"))
        query = db.query(
            DocumentChunk,
            DocumentChunk.embedding.cosine_distance(query_embedding).label("distance"),
        )

        if document_ids:
            query = query.filter(DocumentChunk.document_id.in_(document_ids))

        return (
            query.order_by(text("distance"))
            .limit(top_k)
            .all()
        )

    def get_by_id(self, db: Session, chunk_id: str) -> Optional[DocumentChunk]:
        """Fetch a single chunk by its UUID string."""
        return db.query(DocumentChunk).filter(DocumentChunk.id == chunk_id).first()

    def get_by_document(self, db: Session, document_id: str) -> List[DocumentChunk]:
        return (
            db.query(DocumentChunk)
            .filter(DocumentChunk.document_id == document_id)
            .order_by(DocumentChunk.chunk_index)
            .all()
        )


chunk_repository = ChunkRepository()
