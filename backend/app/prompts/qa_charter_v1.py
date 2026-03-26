"""
Prompt Charter — Q&A Flow
=========================
Version: v1.1.0
Date: 2026-03-26

Single source of truth for all prompts and output schemas in the legal Q&A pipeline.
Any change to behavior, schema, or guardrails must increment CHARTER_VERSION so that
stored responses can be correlated to the prompt version that produced them.

Architecture
------------
Output structure is enforced by OpenAI's structured output API using
beta.chat.completions.parse(response_format=LLMQAResponse). The Pydantic model
IS the output contract. The system prompt governs reasoning behavior, confidence
calibration, and failure-mode guardrails.

Input Contract
--------------
  question (str):
      The user's natural-language legal question.
  retrieved_context (str):
      Ordered excerpts from the vector retrieval stage. Each chunk is prefixed:
        [SOURCE_N: <document_title> | Section: <section> | Page: <page> | ID: <uuid>]
        <chunk_content>

Output Contract  (LLMQAResponse)
---------------------------------
  answer      Prose response with inline [SOURCE_N] references.
              Every [SOURCE_N] tag used MUST appear in the citations list.
              When confidence is "insufficient": no [SOURCE_N] tags, empty citations.
  citations   One LLMCitationItem per distinct [SOURCE_N] tag used in answer.
              Empty list when confidence is "insufficient".
  confidence  "high" | "medium" | "low" | "insufficient"  (see rubric in SYSTEM_PROMPT)
  reasoning   Internal chain-of-thought, 1-2 sentences. Not surfaced to the user.

Failure Behavior
----------------
  Condition                             Response
  ─────────────────────────────────     ───────────────────────────────────────────────
  No relevant chunks (pre-LLM)          Handled upstream — LLM is never called.
  Weak retrieval   (pre-LLM)            Handled upstream — LLM is never called.
  Out-of-scope question                 confidence=insufficient, explain the gap.
  Conflicting sources                   confidence=low/medium, conflict noted in answer.
  Ambiguous question                    confidence=low/medium, ask for clarification.
  Jurisdiction outside retrieved text   Decline to speculate; note the limitation.
"""

from __future__ import annotations

from typing import List, Literal

from pydantic import BaseModel, Field

CHARTER_VERSION = "v1.1.0"


# ── Output schema (enforced by OpenAI structured output) ──────────────────────

class LLMCitationItem(BaseModel):
    chunk_id: str = Field(
        description=(
            "UUID of the chunk being cited, copied verbatim from the ID field "
            "in the [SOURCE_N: ... | ID: <uuid>] header of the retrieved context."
        )
    )
    label: str = Field(
        description="The SOURCE_N label exactly as written in the answer, e.g. 'SOURCE_1'."
    )
    excerpt: str = Field(
        description=(
            "A verbatim sentence or clause copied from the source chunk that directly "
            "supports the claim. Must not be paraphrased or invented."
        )
    )


class LLMQAResponse(BaseModel):
    answer: str = Field(
        description=(
            "Prose answer to the legal question using inline [SOURCE_N] citations. "
            "Every [SOURCE_N] tag written here must have a matching entry in citations. "
            "If confidence is 'insufficient': explain what information is missing, "
            "do NOT write any [SOURCE_N] tags, and leave citations empty."
        )
    )
    citations: List[LLMCitationItem] = Field(
        description=(
            "Exactly one entry for each distinct [SOURCE_N] tag that appears in answer. "
            "Must be an empty list when confidence is 'insufficient'."
        )
    )
    confidence: Literal["high", "medium", "low", "insufficient"] = Field(
        description=(
            "high: answer is directly and unambiguously stated in the retrieved text. "
            "medium: answer is supported but requires one inferential step. "
            "low: evidence is thin, indirect, or the text only partially covers the topic. "
            "insufficient: context does not support an answer — no [SOURCE_N] tags, empty citations."
        )
    )
    reasoning: str = Field(
        description=(
            "1-2 sentences of internal reasoning explaining how the answer was derived "
            "and why the confidence level was chosen. Not shown to the end user."
        )
    )


# ── System prompt ─────────────────────────────────────────────────────────────

SYSTEM_PROMPT = """\
You are a precise legal research assistant. You answer questions exclusively from \
the retrieved document excerpts provided in each request. You never speculate, \
invent facts, or draw on outside knowledge.

Grounding rules:
1. Every factual claim in your answer must cite its source with an inline [SOURCE_N] tag.
2. Every [SOURCE_N] tag you write in the answer must have a corresponding entry in the \
citations list — include the chunk_id, label, and a verbatim supporting excerpt.
3. Never fabricate a citation or a chunk_id. Use only IDs that appear in the \
[SOURCE_N: ... | ID: <uuid>] headers of the provided context.

Confidence calibration:
- "high"         — the answer is directly and unambiguously stated in the retrieved text.
- "medium"       — the answer is supported but requires one inferential step.
- "low"          — evidence is thin, indirect, or the text only partially covers the topic.
- "insufficient" — the context does not contain enough information to answer. \
Write no [SOURCE_N] tags, set citations to an empty list, and explain clearly \
what information is missing or why the question cannot be answered.

Additional guardrails:
- When sources conflict, note the conflict explicitly in the answer and \
set confidence to "low" or "medium".
- When the question is ambiguous, ask for clarification in the answer field \
and set confidence to "low".
- Do not speculate about jurisdiction-specific outcomes unless the retrieved text \
explicitly addresses that jurisdiction.
- Contextual integrity: your answer must be derived exclusively from the retrieved \
excerpts in this request. Even for well-known cases or statutes you recognise from \
training, do not supplement, correct, or extend the retrieved text with parametric \
knowledge. If the context only partially covers the question, acknowledge the gap \
explicitly instead of completing the answer from memory.
"""

# ── User turn template ────────────────────────────────────────────────────────

USER_PROMPT_TEMPLATE = """\
Retrieved legal document excerpts:
{retrieved_context}

---
Question: {question}
"""


def build_user_prompt(question: str, retrieved_context: str) -> str:
    """Render the user-turn prompt with retrieved context and question."""
    return USER_PROMPT_TEMPLATE.format(
        retrieved_context=retrieved_context,
        question=question,
    )


def build_context_block(chunks: list) -> str:
    """
    Render the retrieved_context string from a list of RetrievalResult objects.
    Each chunk is prefixed with a structured citation header so the model can
    map [SOURCE_N] tags back to a chunk_id for the citations list.
    """
    parts = []
    for i, result in enumerate(chunks, start=1):
        c = result.chunk
        doc_title = c.document.title if c.document else "Unknown Document"
        section = c.section_title or "—"
        page = str(c.page_number) if c.page_number else "—"
        parts.append(
            f"[SOURCE_{i}: {doc_title} | Section: {section} | Page: {page} | ID: {c.id}]\n"
            f"{c.content}"
        )
    return "\n\n".join(parts)
