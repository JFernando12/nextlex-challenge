"""
QA Service
==========
Orchestrates the full Q&A pipeline:
  1. Retrieve relevant chunks via RAGService.
  2. Check fallback conditions (no results / weak retrieval).
  3. Build prompt using the Prompt Charter.
  4. Call gpt-5.4-mini via structured output (beta.chat.completions.parse).
  5. Map typed LLMQAResponse to QueryResponse with full citation detail.
"""

from __future__ import annotations

import logging
import time
from typing import List

from openai import OpenAI
from sqlalchemy.orm import Session

from app.config import env
from app.models import QueryRequest, QueryResponse, Citation
from app.prompts import SYSTEM_PROMPT, CHARTER_VERSION, LLMQAResponse, build_user_prompt, build_context_block
from app.services.rag_service import rag_service

logger = logging.getLogger(__name__)

# Distance above which a result is considered "weak" (cosine distance ∈ [0, 2];
# 0 = identical, 2 = opposite).  At 0.7 similarity the distance ≈ 0.3.
_WEAK_DISTANCE_THRESHOLD = 1.0 - env.rag_similarity_threshold  # 0.65 by default


class QAService:
    def __init__(self) -> None:
        self._openai = OpenAI(api_key=env.openai_api_key)

    def answer(self, db: Session, request: QueryRequest) -> QueryResponse:
        _t0 = time.monotonic()

        def _ms() -> float:
            return round((time.monotonic() - _t0) * 1000, 1)

        # ── 1. Retrieve ───────────────────────────────────────────────────────
        results, query_used = rag_service.retrieve(
            db=db,
            question=request.question,
            top_k=request.top_k,
            document_ids=request.document_ids,
        )

        # ── 2. Fallback: no results at all ────────────────────────────────────
        if not results:
            return QueryResponse(
                answer=(
                    "No relevant legal documents were found for your question. "
                    "Please ensure the relevant documents have been ingested, "
                    "or rephrase your question."
                ),
                citations=[],
                confidence="insufficient",
                query_used=query_used,
                retrieved_chunks=0,
                latency_ms=_ms(),
                charter_version=CHARTER_VERSION,
            )

        # ── 3. Fallback: all results are weak ─────────────────────────────────
        # Use the minimum semantic distance across all results: results is sorted
        # by combined (semantic + BM25) score, not by distance alone.  A chunk
        # boosted by BM25 may sit at results[0] despite a poor semantic match, so
        # checking results[0].semantic_distance would give a false "good signal".
        best_distance = min(r.semantic_distance for r in results)
        if best_distance > _WEAK_DISTANCE_THRESHOLD:
            logger.info(
                f"[QA] Weak retrieval: best distance={best_distance:.4f} > threshold={_WEAK_DISTANCE_THRESHOLD:.4f}"
            )
            return QueryResponse(
                answer=(
                    "The retrieved documents do not appear to contain sufficiently relevant "
                    "information to answer this question with confidence. "
                    "Consider uploading documents that directly address this topic."
                ),
                citations=[],
                confidence="insufficient",
                query_used=query_used,
                retrieved_chunks=len(results),
                latency_ms=_ms(),
                charter_version=CHARTER_VERSION,
            )

        # ── 4. Build prompt ───────────────────────────────────────────────────
        # Eagerly load document relationship for citation display
        for r in results:
            _ = r.chunk.document  # trigger lazy load (within session)

        context_block = build_context_block(results)
        user_prompt = build_user_prompt(
            question=request.question,
            retrieved_context=context_block,
        )

        # ── 5. LLM call (structured output via Pydantic) ─────────────────────
        # gpt-5.4-mini is used here (not gpt-5.4-nano/legacy gpt-4o-mini) because the
        # Q&A task requires simultaneous compliance with multiple strict constraints:
        # verbatim excerpt copying, inline [SOURCE_N] placement, calibrated confidence,
        # and the contextual-integrity guardrail.  gpt-5.4-mini is the "strongest mini
        # model yet" (OpenAI, March 2026) at $0.75/M input — 3.3x cheaper than gpt-5.4
        # flagship while delivering the instruction-following fidelity that legal
        # citation accuracy demands.  Query rewriting (rag_service) uses gpt-5.4-nano
        # ($0.20/M) because that task is low-complexity and high call frequency.
        logger.info(
            f"[QA] Calling {env.openai_qa_model} (charter {CHARTER_VERSION}) "
            f"with {len(results)} chunks"
        )
        completion = self._openai.beta.chat.completions.parse(
            model=env.openai_qa_model,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,
            max_completion_tokens=1800,
            response_format=LLMQAResponse,
        )

        # ── 6. Extract typed response ─────────────────────────────────────────
        message = completion.choices[0].message
        tokens_used: int | None = completion.usage.total_tokens if completion.usage else None

        # Model refused (e.g. safety filter triggered)
        if message.refusal:
            logger.warning(f"[QA] Model refused to answer: {message.refusal[:200]}")
            return QueryResponse(
                answer="The model declined to answer this question.",
                citations=[],
                confidence="insufficient",
                query_used=query_used,
                retrieved_chunks=len(results),
                latency_ms=_ms(),
                charter_version=CHARTER_VERSION,
                tokens_used=tokens_used,
            )

        parsed: LLMQAResponse | None = message.parsed
        if parsed is None:
            logger.error("[QA] Structured output parse returned None")
            return QueryResponse(
                answer="An internal error occurred while generating the answer.",
                citations=[],
                confidence="insufficient",
                query_used=query_used,
                retrieved_chunks=len(results),
                latency_ms=_ms(),
                charter_version=CHARTER_VERSION,
                tokens_used=tokens_used,
            )

        answer_text = parsed.answer
        confidence = parsed.confidence

        # Defense-in-depth: if the model signals insufficient evidence, suppress any
        # citations it may have returned despite the schema guidance.
        if confidence == "insufficient":
            return QueryResponse(
                answer=answer_text,
                citations=[],
                confidence=confidence,
                query_used=query_used,
                retrieved_chunks=len(results),
                latency_ms=_ms(),
                charter_version=CHARTER_VERSION,
                tokens_used=tokens_used,
            )

        # Build a lookup: chunk_id → RetrievalResult
        chunk_lookup = {str(r.chunk.id): r for r in results}

        citations: List[Citation] = []
        for llm_cit in parsed.citations:
            chunk_id = llm_cit.chunk_id
            result = chunk_lookup.get(chunk_id)
            if not result:
                logger.warning(f"[QA] Citation references unknown chunk_id={chunk_id!r}, skipping")
                continue
            chunk = result.chunk
            doc = chunk.document
            citations.append(
                Citation(
                    document_id=str(doc.id) if doc else "",
                    document_title=doc.title if doc else "Unknown",
                    chunk_id=chunk_id,
                    section_title=chunk.section_title,
                    page_number=chunk.page_number,
                    excerpt=llm_cit.excerpt or chunk.content[:300],
                )
            )

        return QueryResponse(
            answer=answer_text,
            citations=citations,
            confidence=confidence,
            query_used=query_used,
            retrieved_chunks=len(results),
            latency_ms=_ms(),
            charter_version=CHARTER_VERSION,
            tokens_used=tokens_used,
        )


qa_service = QAService()
