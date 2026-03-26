from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.routers import document_router, query_router
from app.db import init_db


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    yield


def create_app() -> FastAPI:
    app = FastAPI(
        title="Nextlex Legal RAG API",
        description="Legal research assistant: ingest documents, ask questions, get cited answers.",
        version="1.0.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(document_router, prefix="/api")
    app.include_router(query_router, prefix="/api")

    @app.get("/health", tags=["health"])
    def health():
        return {"status": "ok", "service": "nextlex-legal-rag"}

    return app


app = create_app()
