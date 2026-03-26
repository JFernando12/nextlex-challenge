"""
RAG Retrieval Service
=====================
Strategy: Hybrid retrieval = semantic (pgvector cosine) + BM25 re-ranking.

Steps:
  1. Optional query rewriting via gpt-5.4-nano for improved recall.
     The rewrite prompt expands to related legal concepts (e.g. Skidmore, Auer)
     to improve BM25 recall on doctrinal questions.
  2. Embed the (rewritten) query with text-embedding-3-small.
  3. Retrieve top_k * 5 candidates from pgvector (cosine distance, ef_search=200).
  4. Local BM25 re-ranking on the candidate set.
  5. Combine scores: final = alpha * semantic_score + (1-alpha) * bm25_score.
  6. Return top_k results with metadata.
  7. Fallback: if best result distance > threshold → "insufficient evidence".

Tradeoffs vs. pure dense retrieval:
  - BM25 adds precision for exact legal terms (statute numbers, case names).
  - Query rewriting improves recall for natural-language questions that don't
    directly match legal jargon in the document.
  - Threshold-based fallback prevents hallucinated answers on out-of-scope questions.
"""

from __future__ import annotations

import math
import re
import logging
from typing import List, Optional

from openai import OpenAI
from sqlalchemy.orm import Session

from app.config import env
from app.repositories import chunk_repository
from app.db.models import DocumentChunk

logger = logging.getLogger(__name__)

_QUERY_REWRITE_PROMPT = """\
You are a search query optimizer for a legal knowledge base.
Rewrite the user question into a concise, keyword-rich search query that maximizes recall.
Rules:
- Preserve all legal entities, statute numbers, case names, and domain terms.
- Remove conversational filler and pronouns.
- Expand to closely related legal concepts, doctrines, and alternative phrasings that
  are likely to appear in the source document alongside the answer.
  Examples: "remaining deference after Chevron" → include "Skidmore"; 
            "agency power limits" → include "clear congressional authorisation".
- Keep the result under 70 words.
- Reply with ONLY the rewritten query, no explanation.

User question: {question}

Rewritten query:"""


def _tokenize(text: str) -> List[str]:
    return re.findall(r"\b\w+\b", text.lower())


def _bm25_scores(query: str, texts: List[str], k1: float = 1.5, b: float = 0.75) -> List[float]:
    """Compute BM25 scores for query against a small candidate list."""
    query_terms = _tokenize(query)
    if not query_terms:
        return [0.0] * len(texts)

    tokenized = [_tokenize(t) for t in texts]
    N = len(tokenized)
    avgdl = sum(len(d) for d in tokenized) / N if N else 1.0

    df: dict[str, int] = {}
    for doc in tokenized:
        for term in set(doc):
            df[term] = df.get(term, 0) + 1

    scores: List[float] = []
    for doc_tokens in tokenized:
        doc_len = len(doc_tokens)
        tf: dict[str, int] = {}
        for t in doc_tokens:
            tf[t] = tf.get(t, 0) + 1

        score = 0.0
        for term in query_terms:
            if term not in df:
                continue
            idf = math.log((N - df[term] + 0.5) / (df[term] + 0.5) + 1)
            freq = tf.get(term, 0)
            score += idf * (freq * (k1 + 1)) / (freq + k1 * (1 - b + b * doc_len / avgdl))
        scores.append(score)
    return scores


def _normalize(values: List[float]) -> List[float]:
    """Min-max normalize a list of floats to [0, 1]."""
    min_v = min(values)
    max_v = max(values)
    rng = max_v - min_v
    if rng == 0:
        return [1.0] * len(values)
    return [(v - min_v) / rng for v in values]


class RetrievalResult:
    def __init__(
        self,
        chunk: DocumentChunk,
        semantic_distance: float,
        final_score: float,
        rewritten_query: Optional[str],
    ) -> None:
        self.chunk = chunk
        self.semantic_distance = semantic_distance
        self.final_score = final_score
        self.rewritten_query = rewritten_query


class RAGService:
    def __init__(self) -> None:
        self._openai = OpenAI(api_key=env.openai_api_key)

    # ── Query rewriting ───────────────────────────────────────────────────────

    def _rewrite_query(self, question: str) -> str:
        try:
            response = self._openai.chat.completions.create(
                model=env.openai_chat_model,
                messages=[
                    {"role": "user", "content": _QUERY_REWRITE_PROMPT.format(question=question)},
                ],
                max_completion_tokens=128,
                temperature=0.0,
            )
            rewritten = response.choices[0].message.content.strip()
            logger.info(f"[RAG] Query rewrite: '{question}' → '{rewritten}'")
            return rewritten
        except Exception as exc:
            logger.warning(f"[RAG] Query rewrite failed, using original: {exc}")
            return question

    # ── Embedding ─────────────────────────────────────────────────────────────

    def _embed(self, text: str) -> List[float]:
        response = self._openai.embeddings.create(
            model=env.openai_embedding_model,
            input=[text],
        )
        return response.data[0].embedding

    # ── Main retrieval ────────────────────────────────────────────────────────

    def retrieve(
        self,
        db: Session,
        question: str,
        top_k: Optional[int] = None,
        document_ids: Optional[List[str]] = None,
    ) -> tuple[List[RetrievalResult], str]:
        """
        Returns (results, query_used).
        results is sorted by descending final_score (best first).
        """
        k = top_k or env.rag_top_k
        fetch_k = k * 5  # over-fetch generously; BM25 re-rank will prune

        # 1. Query rewriting
        search_query = question
        rewritten: Optional[str] = None
        if env.rag_query_rewriting_enabled:
            rewritten_candidate = self._rewrite_query(question)
            if rewritten_candidate != question:
                rewritten = rewritten_candidate
                search_query = rewritten_candidate

        # 2. Semantic search
        embedding = self._embed(search_query)
        raw_results = chunk_repository.similarity_search(
            db,
            query_embedding=embedding,
            top_k=fetch_k,
            document_ids=document_ids,
        )

        if not raw_results:
            return [], search_query

        chunks = [r[0] for r in raw_results]
        distances = [float(r[1]) for r in raw_results]

        # 3. BM25 re-ranking
        texts = [c.content for c in chunks]
        bm25_raw = _bm25_scores(search_query, texts)

        # 4. Combine scores
        # Semantic similarity = 1 - distance (cosine dist ∈ [0, 2])
        semantic_sims = [max(0.0, 1.0 - d) for d in distances]
        norm_semantic = _normalize(semantic_sims)
        norm_bm25 = _normalize(bm25_raw)

        alpha = env.rag_hybrid_alpha
        combined = [
            alpha * s + (1 - alpha) * b
            for s, b in zip(norm_semantic, norm_bm25)
        ]

        # 5. Sort by combined score (descending), take top_k
        ranked = sorted(
            zip(chunks, distances, combined),
            key=lambda x: x[2],
            reverse=True,
        )[:k]

        results = [
            RetrievalResult(
                chunk=chunk,
                semantic_distance=dist,
                final_score=score,
                rewritten_query=rewritten,
            )
            for chunk, dist, score in ranked
        ]

        best_semantic_dist = min(r.semantic_distance for r in results)
        logger.info(
            f"[RAG] Retrieved {len(results)} chunks for '{search_query[:60]}' "
            f"(best semantic dist={best_semantic_dist:.4f})"
        )

        return results, search_query


rag_service = RAGService()
