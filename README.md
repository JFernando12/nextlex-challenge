# Nextlex Legal Research RAG System

A compact legal research prototype that ingests public legal documents, retrieves relevant authority, and returns grounded, cited answers to natural-language questions.

---

## Architecture

```
┌─────────────┐    POST /api/documents/ingest/url
│  Client     │─────────────────────────────────────────────────────────┐
│  (curl /    │    POST /api/query/                                      │
│  Postman)   │────────────────────────────────────┐                    │
└─────────────┘                                     │                    │
                                             ┌──────▼──────┐   ┌────────▼────────┐
                                             │  QA Service │   │ Ingest Service  │
                                             └──────┬──────┘   └────────┬────────┘
                               ┌────────────────────┤                   │
                               │                    │              ┌────▼─────┐
                        ┌──────▼──────┐    ┌────────▼────────┐    │ Chunker  │
                        │  Prompt     │    │  RAG Service     │    │ (section-│
                        │  Charter v1 │    │  (hybrid search) │    │ aware)   │
                        └──────┬──────┘    └────────┬────────┘    └────┬─────┘
                               │                    │                  │
                               └──────────┬─────────┘           ┌─────▼──────┐
                                          │                      │  OpenAI    │
                                   ┌──────▼──────┐               │  Embeddings│
                                   │ gpt-5.4-mini│               │  3-small   │
                                   └─────────────┘               └─────┬──────┘
                                                                        │
                                                                 ┌──────▼──────┐
                                                                 │  pgvector   │
                                                                 │  (Postgres) │
                                                                 └─────────────┘
```

### Component decisions

| Component | Choice | Rationale |
|---|---|---|
| Vector DB | pgvector (PostgreSQL) | Transactional consistency, SQL metadata filtering, no extra infra vs. Pinecone/Weaviate |
| Embeddings | `text-embedding-3-small` | Best cost/quality ratio for English legal text at 1536 dims |
| LLM — query rewriting | `gpt-5.4-nano` | Simple, high-frequency task → cheapest GPT-5.4-class model ($0.20/M input). Sufficient for keyword expansion. |
| LLM — Q&A generation | `gpt-5.4-mini` | "Strongest mini model yet" (OpenAI, March 2026). Strict instruction-following required: verbatim excerpt copying, inline SOURCE tags, confidence calibration, contextual-integrity guardrail — all in one structured-output call. 3.3× cheaper than `gpt-5.4` flagship at $0.75/M input. `gpt-4o-mini` (legacy) showed ~0.71 citation word-overlap; `gpt-5.4-mini` closes this gap. |
| Chunking | Section-aware + sliding window | Preserves legal structure; reduces cross-section noise in retrieval |
| Retrieval | Hybrid (semantic cosine + BM25) | BM25 adds precision for exact legal terms (statute §, case names) that dense vectors miss |
| Orchestration | Plain Python (no LangChain) | Fewer abstraction layers = clearer tradeoffs, easier debugging |

---

## Project structure

```
nextlex-challenge/
├── docker-compose.yml
├── README.md
├── backend/
│   ├── Dockerfile
│   ├── pyproject.toml
│   ├── .env.example
│   ├── main.py
│   ├── app/
│   │   ├── config/
│   │   ├── db/
│   │   ├── models/
│   │   ├── prompts/
│   │   ├── repositories/
│   │   ├── routers/
│   │   └── services/
│   ├── data/
│   │   └── documents/
│   └── scripts/
│       ├── seed_documents.py
│       └── eval_harness.py
└── docs/
```

---

## Setup

### Prerequisites
- Docker + Docker Compose
- An OpenAI API key

### 1. Clone and configure

```bash
git clone <repo-url>
cd nextlex-challenge
cp backend/.env.example backend/.env
# Edit backend/.env and set OPENAI_API_KEY=sk-...
```

### 2. Start services

```bash
docker-compose up --build
```

This starts:
- `nextlex_db` — PostgreSQL 16 with pgvector extension
- `nextlex_backend` — FastAPI on port 8000

Tables and the `vector` extension are created automatically on first startup.

### 3. Seed documents

```bash
docker-compose exec backend uv run python scripts/seed_documents.py
```

This ingests Loper Bright Enterprises v. Raimondo (2024) and West Virginia v. EPA (2022).

### 4. Query

Open **http://localhost:8000/docs** in your browser — FastAPI's built-in Swagger UI lets you try every endpoint interactively.

---

## API Reference

| Method | Path | Description |
|---|---|---|
| `GET` | `/health` | Health check |
| `GET` | `/api/documents/` | List all ingested documents |
| `POST` | `/api/documents/ingest/url` | Ingest document from public URL |
| `POST` | `/api/documents/ingest/upload` | Upload a PDF or text file |
| `GET` | `/api/documents/{id}` | Get document metadata |
| `GET` | `/api/documents/chunks/{chunk_id}` | Fetch a chunk by UUID (citation verification) |
| `DELETE` | `/api/documents/{id}` | Delete document and all its chunks |
| `POST` | `/api/query/` | Ask a legal question, get cited answer |

### Query request

```json
{
  "question": "What is the major questions doctrine?",
  "document_ids": ["uuid-optional-scope"],
  "top_k": 8
}
```

### Query response

```json
{
  "answer": "The major questions doctrine holds that [SOURCE_1]...",
  "citations": [
    {
      "document_id": "...",
      "document_title": "West Virginia v. EPA (2022)",
      "chunk_id": "...",
      "section_title": "CHIEF JUSTICE ROBERTS delivered the opinion",
      "page_number": 20,
      "excerpt": "...agencies have the authority..."
    }
  ],
  "confidence": "high",
  "query_used": "major questions doctrine EPA clear congressional authorization",
  "retrieved_chunks": 8,
  "latency_ms": 1842.3,
  "charter_version": "v1.1.0",
  "tokens_used": 847
}
```

---

## Prompt Charter

The full prompt specification lives in [`backend/app/prompts/qa_charter_v1.py`](backend/app/prompts/qa_charter_v1.py).

**Version:** `v1.1.0`

### Input contract
- `question`: user's natural-language legal question
- `retrieved_context`: formatted excerpts tagged `[SOURCE_N: title | section | page | id]`

### Output contract
```json
{
  "answer": "<prose with inline [SOURCE_N] citations>",
  "citations": [{ "chunk_id": "...", "label": "SOURCE_N", "excerpt": "..." }],
  "confidence": "high|medium|low|insufficient",
  "reasoning": "<internal 1-2 sentence chain of thought>"
}
```

### Guardrails
1. Every factual claim must cite a `[SOURCE_N]`.
2. `confidence=insufficient` when evidence is missing — never fabricate.
3. `confidence=high` only for unambiguous, direct support.
4. Conflicting sources must be noted explicitly.
5. No jurisdiction speculation beyond what the text directly states.
6. Contextual integrity: answer from retrieved excerpts only — parametric memory must never fill gaps.

### Changelog
| Version | Change |
|---|---|
| v1.1.0 | Added contextual-integrity guardrail; `latency_ms`, `charter_version`, and `tokens_used` surfaced in response |
| v1.0.0 | Initial release |

### Failure modes handled
| Condition | Behavior |
|---|---|
| No chunks retrieved | Returns `insufficient` + explanation |
| All chunks below similarity threshold | Returns `insufficient` + flags weak signal |
| Out-of-scope question | Returns `insufficient` + says so |
| Conflicting sources | Notes conflict, sets `low`/`medium` |
| Ambiguous question | Asks for clarification in answer |

---

## Chunking Strategy

**Strategy:** Section-aware segmentation with sliding-window fallback.

1. **Header detection** via regex patterns covering common legal structures:
   - `SECTION N`, `§ N.N`, `Article IV`, `IV.`, `1. HEADING`, `ALL-CAPS LINES`
2. Sections ≤ `chunk_size` (800 chars default) → stored as-is.
3. Sections > `chunk_size` → sliding window with `overlap` (150 chars), breaking on sentence boundaries.
4. Metadata stored per chunk: `section_title`, `page_number`, `char_start`, `char_end`.

**Rationale:** Legal questions are often about specific provisions. Chunking at section boundaries maximises the chance that the retrieved chunk contains the complete provision, reducing the need for parent-context lookups. The 800-char limit keeps each chunk within a clear semantic unit while staying well under the 8192-token embedding limit.

---

## Retrieval Strategy

1. **Query rewriting** (gpt-5.4-nano, optional): converts conversational questions to keyword-dense legal search queries, **including related legal concepts** (e.g. "remaining deference after Chevron" expands to include "Skidmore").
2. **Semantic search**: pgvector cosine similarity over 1536-dim embeddings, fetching `top_k × 5` candidates (`ef_search=200` for higher HNSW recall).
3. **BM25 re-ranking**: local BM25 over the candidate set for exact-term precision.
4. **Hybrid scoring**: `final = 0.7 × semantic + 0.3 × BM25` (tunable via `RAG_HYBRID_ALPHA`).
5. **Fallback**: if `best_distance > 1 - threshold` (default 0.65), return `insufficient` without calling the LLM.

---

## Citation Strategy

Citations are first-class objects — not an afterthought — enforced at three layers:

### 1. Context Labelling (retrieval → prompt)
Every chunk injected into the prompt is tagged with a structured header:
```
[SOURCE_1: contract_law_primer.pdf | § Consideration | p.3 | uuid-abc…]
<chunk text>
```
The LLM receives both the UUID and the display label, so it can cite precisely.

### 2. Structured Output Enforcement (prompt → LLM)
The charter instructs the model to:
- Embed inline markers (`[SOURCE_N]`) for **every factual claim** — unsupported claims are a charter violation.
- Return a `citations` list where each entry carries `chunk_id` (UUID), `label` (document / section / page), and `excerpt` — **verbatim text** copied directly from the chunk, not paraphrased.

The response is parsed via `openai.beta.chat.completions.parse(response_format=LLMQAResponse)`, so a missing or malformed `citations` field causes a structured-output error rather than silently dropping citations.

### 3. Citation Verification (response → caller)
Any citation can be independently verified:
```
GET /api/documents/chunks/{chunk_id}
```
This returns the raw chunk text, allowing callers (and the eval harness) to confirm excerpt accuracy via word-overlap scoring.  The `citation_quality` eval dimension does this automatically for every test case.

### Confidence Semantics
| Confidence | Citation behaviour |
|---|---|
| `high` | Multiple corroborating chunks; full `citations` list |
| `medium` | Single chunk or conflicting evidence; citations + caveat in answer |
| `low` | Partial evidence; citations + explicit uncertainty statement |
| `insufficient` | Threshold not met; no LLM call, empty `citations` list |

---

## Evaluation

```bash
# Requires the API to be running and documents to be seeded
docker-compose exec backend uv run python scripts/eval_harness.py --verbose

# Export full scored results to JSON
docker-compose exec backend uv run python scripts/eval_harness.py --verbose --json-out eval_results.json
```

8 test cases covering:
- TC-01/TC-02: Factual holdings (Chevron/Loper Bright, major questions doctrine)
- TC-03/TC-04/TC-08: Out-of-corpus and out-of-domain fallbacks (First Amendment, crypto tax, medical)
- TC-05: Narrow citation test (petitioner name in Loper Bright)
- TC-06: Multi-document synthesis (both cases together)
- TC-07: Nuanced doctrinal retrieval (Skidmore deference after Chevron overruled)

Scoring dimensions per case (each 0.0–1.0):

| Dimension | Description |
|---|---|
| `answer_relevance` | Expected domain keywords present in answer |
| `citation_present` | At least one citation returned when required |
| `confidence_valid` | Confidence value in acceptable set |
| `no_hallucination` | System does not claim high/medium on weak queries |
| `citation_quality` | Cited excerpts are verbatim-grounded in their source chunks (calls `GET /api/documents/chunks/{id}`) |

### Latest run results (`v1.1.0` — gpt-5.4-mini)

```
ID       Description                                  Rel   Cit  Conf  NoHal   CitQ  Score
-------------------------------------------------------------------------------------------
TC-01    Overruling of Chevron deference             1.00  1.00  1.00   1.00   0.94   0.99
TC-02    Major questions doctrine                    1.00  1.00  1.00   1.00   0.96   0.99
TC-03    Out-of-corpus legal — fallback              1.00  1.00  1.00   1.00   1.00   1.00
TC-04    Out-of-scope non-legal — fallback           1.00  1.00  1.00   1.00   1.00   1.00
TC-05    Narrow factual — Loper Bright petitioner    1.00  1.00  1.00   1.00   1.00   1.00
TC-06    Multi-document synthesis                    1.00  1.00  1.00   1.00   0.97   0.99
TC-07    Skidmore deference after Chevron            1.00  1.00  1.00   1.00   1.00   1.00
TC-08    Out-of-domain fallback — medical            1.00  1.00  1.00   1.00   1.00   1.00

Average: 0.99  |  Passed: 8/8  (threshold=0.7)  |  Avg latency: 3.6 s
```

**Notable findings from the eval harness:**
- **TC-07 (0.40 → 1.00)**: The original `gpt-4o-mini` rewriter didn’t map “remaining deference standard” to “Skidmore”. Fixed by expanding the rewrite prompt to explicitly include related legal doctrine terms. Retrieval recall jumped from 0.40 to 1.00.
- **TC-01/TC-02 citation quality (0.71 → 0.94–0.96)**: `citation_quality` detects verbatim grounding via word-overlap against the source chunk. Upgrading from `gpt-4o-mini` to `gpt-5.4-mini` eliminated paraphrasing — the model now quotes excerpts faithfully.
- **citation_quality is the most discriminating dimension** for legal RAG: relevance and hallucination guards are necessary but not sufficient — only verbatim grounding confirms the LLM isn’t silently fabricating authority.

---

## Sample Outputs

### Factual holding — Chevron overruled (TC-01)

**Question:** `What did the Supreme Court hold regarding Chevron deference in Loper Bright?`

```json
{
  "answer": "The Supreme Court in Loper Bright Enterprises v. Raimondo held that Chevron is overruled and that courts may not defer to an agency's interpretation of the law simply because a statute is ambiguous. [SOURCE_1] The Court emphasized that it is the responsibility of the courts to decide what the law means, and it is not appropriate for courts to defer to agency interpretations. [SOURCE_2] The Court also noted that prior cases that relied on Chevron deference remain valid, as they were decided correctly under the APA's requirement that courts exercise their own judgment. [SOURCE_3]",
  "citations": [
    {
      "document_title": "Loper Bright Enterprises v. Raimondo (2024)",
      "section_title": "CHIEF JUSTICE ROBERTS delivered the opinion of the Court.",
      "page_number": 35,
      "excerpt": "Chevron is overruled. Courts must exercise their own judgment in determining the meaning of the law..."
    },
    {
      "document_title": "Loper Bright Enterprises v. Raimondo (2024)",
      "section_title": "CHIEF JUSTICE ROBERTS delivered the opinion of the Court.",
      "page_number": 14,
      "excerpt": "it is 'the responsibility of this Court to say what the law is'"
    },
    {
      "document_title": "Loper Bright Enterprises v. Raimondo (2024)",
      "section_title": "CHIEF JUSTICE ROBERTS delivered the opinion of the Court.",
      "page_number": 34,
      "excerpt": "holdings of those cases that relied on Chevron deference remain subject to statutory stare decisis"
    }
  ],
  "confidence": "high",
  "query_used": "Supreme Court holding Chevron deference Loper Bright Enterprises v. Raimondo, agency interpretation, overruled",
  "retrieved_chunks": 8,
  "latency_ms": 4549.0,
  "charter_version": "v1.1.0",
  "tokens_used": 874
}
```

---

### Nuanced doctrinal question — remaining deference (TC-07)

**Question:** `What deference standard, if any, remains for agency interpretations after the Supreme Court overruled Chevron in Loper Bright?`

```json
{
  "answer": "After overruling Chevron, the Court said courts may not defer to an agency interpretation of the law simply because a statute is ambiguous, and that courts must exercise their own judgment. [SOURCE_1] The Court acknowledged that agency interpretations may still be relevant — for instance, when the agency has particular expertise — but courts are not required to defer to them. [SOURCE_2] Instead, the court indicated that the standard from Skidmore v. Swift & Co. can still apply, where persuasive agency interpretations are given 'respect proportional to [their] power to persuade'. [SOURCE_3]",
  "citations": [
    {
      "document_title": "Loper Bright Enterprises v. Raimondo (2024)",
      "section_title": "CHIEF JUSTICE ROBERTS delivered the opinion of the Court.",
      "page_number": 22,
      "excerpt": "courts may not defer to an agency interpretation of the law simply because a statute is ambiguous"
    },
    {
      "document_title": "Loper Bright Enterprises v. Raimondo (2024)",
      "section_title": "CHIEF JUSTICE ROBERTS delivered the opinion of the Court.",
      "page_number": 17,
      "excerpt": "an agency's interpretation of the law is not binding on courts"
    },
    {
      "document_title": "Loper Bright Enterprises v. Raimondo (2024)",
      "section_title": "CHIEF JUSTICE ROBERTS delivered the opinion of the Court.",
      "page_number": 19,
      "excerpt": "respect proportional to its power to persuade"
    }
  ],
  "confidence": "high",
  "query_used": "remaining deference standard agency interpretation after Chevron overruled Loper Bright Skidmore",
  "retrieved_chunks": 8,
  "latency_ms": 4092.0,
  "charter_version": "v1.1.0",
  "tokens_used": 912
}
```

---

### Out-of-corpus fallback (TC-03)

**Question:** `What does the First Amendment say about freedom of speech?`

```json
{
  "answer": "Insufficient information. The retrieved excerpts do not contain the text of the First Amendment or any statement about freedom of speech, so I cannot answer from the provided sources.",
  "citations": [],
  "confidence": "insufficient",
  "query_used": "First Amendment freedom of speech constitutional provision text",
  "retrieved_chunks": 8,
  "latency_ms": 3024.0,
  "charter_version": "v1.1.0",
  "tokens_used": 312
}
```

The system correctly declines rather than drawing on parametric knowledge — the contextual integrity guardrail at work.

---

## Tradeoffs & Known Limitations

| Limitation | Notes |
|---|---|
| No authentication | Not required per spec; production would need JWT + tenant isolation |
| PDF extraction quality | `pypdf` works well on text-layer PDFs; scanned PDFs need OCR (e.g. Tesseract) |
| Synchronous ingestion | Large documents block the request; production → background worker (Celery/ARQ) |
| HNSW index in-memory build | SQLAlchemy creates the index at startup; for large corpora build it offline instead |
| No re-ranker model | Using BM25 as proxy; production could use a cross-encoder (e.g. `ms-marco-MiniLM`) |
| Embedding cost | ~$0.002 per 1M tokens at `text-embedding-3-small` — negligible for prototype |
| Cost tracking | Every Q&A response returns `tokens_used` (total prompt + completion tokens). Multiply by model rate to get per-query inference cost. |
| Query rewrite adds latency | ~500ms extra on average; disable with `RAG_QUERY_REWRITING_ENABLED=false` |
| Citation paraphrasing | `gpt-5.4-mini` achieves ~0.94 citation word-overlap. Legacy `gpt-4o-mini` scored 0.71. Remaining delta (~6%) is the model optimising answer fluency; a post-processor that maps each excerpt back to its verbatim source span would close this completely. |
| Skidmore chunk distribution | The "Skidmore by name" discussion is addressed by query-rewrite expansion. A parent-chunk or sentence-window strategy would provide additional robustness for deeply nested doctrinal references. |

## Path to Production

1. **Multi-tenancy**: add `tenant_id` column to all tables, enforce RLS in Postgres, scope embeddings by tenant.
2. **Async ingestion**: move PDF download + embedding to a task queue; return job ID, poll for status.
3. **Re-ranker**: add a cross-encoder after BM25 for top-8 results to improve precision.
4. **Observability**: log query latency, retrieval scores, token usage, and confidence distribution to a metrics store.
5. **Prompt versioning**: store `charter_version` with each response; shadow-test new prompt versions before rollout.
6. **Governance**: PII scanning before ingestion; audit log of every query + answer for attorney review.
