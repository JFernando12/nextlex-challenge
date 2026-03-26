from __future__ import annotations
import uuid
from typing import List, Optional

from sqlalchemy.orm import Session

from app.db.models import Document
from app.models import DocumentCreate


class DocumentRepository:
    def create(self, db: Session, data: DocumentCreate) -> Document:
        doc = Document(
            title=data.title,
            source_url=data.source_url,
            file_path=data.file_path,
        )
        db.add(doc)
        db.commit()
        db.refresh(doc)
        return doc

    def update_total_chunks(self, db: Session, document_id: uuid.UUID, total: int) -> None:
        db.query(Document).filter(Document.id == document_id).update({"total_chunks": total})
        db.commit()

    def get_by_id(self, db: Session, document_id: str) -> Optional[Document]:
        return db.query(Document).filter(Document.id == document_id).first()

    def get_all(self, db: Session) -> List[Document]:
        return db.query(Document).order_by(Document.created_at.desc()).all()

    def delete(self, db: Session, document_id: str) -> bool:
        doc = self.get_by_id(db, document_id)
        if not doc:
            return False
        db.delete(doc)
        db.commit()
        return True


document_repository = DocumentRepository()
