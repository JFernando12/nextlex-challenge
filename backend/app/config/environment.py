from pydantic import field_validator
from pydantic_settings import BaseSettings


class Environment(BaseSettings):
    # OpenAI
    openai_api_key: str = ""
    openai_chat_model: str = "gpt-5.4-nano"     # query rewriting: simple, high-frequency → cheapest model ($0.20/M)
    openai_qa_model: str = "gpt-5.4-mini"       # Q&A generation: strict instruction-following required → strongest mini ($0.75/M)
    openai_embedding_model: str = "text-embedding-3-small"
    openai_embedding_dimensions: int = 1536

    # PostgreSQL / pgvector
    database_url: str = "postgresql://nextlex:nextlex@localhost:5432/nextlex_db"

    # RAG defaults
    rag_top_k: int = 8
    rag_chunk_size: int = 800
    rag_chunk_overlap: int = 150
    rag_similarity_threshold: float = 0.35
    rag_hybrid_alpha: float = 0.7
    rag_query_rewriting_enabled: bool = True

    @field_validator("openai_api_key")
    @classmethod
    def _require_api_key(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError(
                "OPENAI_API_KEY is not set. "
                "Add it to backend/.env before starting the server."
            )
        return v

    model_config = {"env_file": ".env", "extra": "ignore"}


env = Environment()
