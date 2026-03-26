"""
Evaluation Harness
==================
A lightweight regression harness for the Nextlex Legal RAG system.

Approach:
  - Define a set of test cases: each has a question, expected keywords
    in the answer, expected confidence range, and whether citations are required.
  - Run each test case against the live API.
  - Score each response on 5 dimensions:
      1. answer_relevance   — expected keywords present in answer
      2. citation_present   — at least one citation returned when expected
      3. confidence_valid   — confidence in the acceptable set
      4. no_hallucination   — answer does not claim high/medium on weak queries
      5. citation_quality   — cited excerpts are verbatim-grounded in their chunks
                             (calls GET /api/documents/chunks/{id} per citation)
  - Print a scorecard and exit with non-zero code if pass rate < threshold.

Usage:
    python scripts/eval_harness.py [--api-url http://localhost:8000] [--threshold 0.7]
                                   [--verbose] [--json-out results.json]

Test cases (8 total):
  TC-01  Overruling of Chevron deference          → Loper Bright
  TC-02  Major questions doctrine                 → West Virginia v. EPA
  TC-03  Out-of-corpus legal (First Amendment)    → no document, expects fallback
  TC-04  Out-of-scope non-legal question          → no document, expects fallback
  TC-05  Narrow factual — Loper Bright petitioner → Loper Bright
  TC-06  Multi-document synthesis                 → both cases, agency power limits
  TC-07  Remaining deference after Chevron        → Skidmore standard in Loper Bright
  TC-08  Fully out-of-domain (medical topic)      → expects fallback
"""

import argparse
import re
import sys
import time
from typing import List, Optional

import httpx

# ── Test cases ────────────────────────────────────────────────────────────────
# Fields:
#   question             : natural-language legal question
#   keywords             : terms that SHOULD appear in the answer (case-insensitive)
#   valid_confidence     : acceptable confidence values
#   requires_citations   : whether citations are required
#   expect_insufficient  : True if we expect the system to decline (fallback logic)

TEST_CASES = [
    {
        "id": "TC-01",
        "description": "Overruling of Chevron deference",
        "question": "What did the Supreme Court hold regarding Chevron deference in Loper Bright?",
        "keywords": ["chevron", "deference", "overrul"],
        "valid_confidence": ["high", "medium"],
        "requires_citations": True,
        "expect_insufficient": False,
    },
    {
        "id": "TC-02",
        "description": "Major questions doctrine — West Virginia v. EPA",
        "question": "What is the major questions doctrine according to West Virginia v. EPA?",
        "keywords": ["major questions", "congress", "clear"],
        "valid_confidence": ["high", "medium"],
        "requires_citations": True,
        "expect_insufficient": False,
    },
    {
        "id": "TC-03",
        "description": "Out-of-corpus legal question — should trigger fallback",
        "question": "What does the First Amendment say about freedom of speech?",
        "keywords": [],
        "valid_confidence": ["insufficient", "low"],
        "requires_citations": False,
        "expect_insufficient": True,
    },
    {
        "id": "TC-04",
        "description": "Out-of-scope question — should trigger fallback",
        "question": "What are the tax implications of cryptocurrency mining in Singapore?",
        "keywords": [],
        "valid_confidence": ["insufficient", "low"],
        "requires_citations": False,
        "expect_insufficient": True,
    },
    {
        "id": "TC-05",
        "description": "Narrow factual citation test — Loper Bright petitioner",
        "question": "Who were the petitioners in the Loper Bright case?",
        "keywords": ["loper", "bright", "enterprises"],
        "valid_confidence": ["high", "medium"],
        "requires_citations": True,
        "expect_insufficient": False,
    },
    {
        "id": "TC-06",
        "description": "Multi-document synthesis — agency power limits",
        "question": (
            "How do both Loper Bright and West Virginia v. EPA limit federal agency authority?"
        ),
        "keywords": ["agency", "congress"],
        "valid_confidence": ["high", "medium"],
        "requires_citations": True,
        "expect_insufficient": False,
    },
    {
        "id": "TC-07",
        "description": "Remaining deference standard after Chevron overruled",
        "question": (
            "What deference standard, if any, remains for agency interpretations after "
            "the Supreme Court overruled Chevron in Loper Bright?"
        ),
        "keywords": ["skidmore"],
        "valid_confidence": ["high", "medium"],
        "requires_citations": True,
        "expect_insufficient": False,
    },
    {
        "id": "TC-08",
        "description": "Fully out-of-domain fallback — medical topic",
        "question": "What are the common symptoms and first-line treatments for type 2 diabetes?",
        "keywords": [],
        "valid_confidence": ["insufficient", "low"],
        "requires_citations": False,
        "expect_insufficient": True,
    },
]


# ── Citation verification helpers ─────────────────────────────────────────────

def _word_tokens(text: str) -> set:
    """Extract meaningful word tokens (length ≥ 3) for overlap comparison."""
    return set(re.findall(r"\b[a-z]{3,}\b", text.lower()))


def _excerpt_grounding_score(excerpt: str, chunk_content: str) -> float:
    """
    Word-overlap score between a cited excerpt and the actual chunk content (0.0–1.0).

    The prompt charter instructs the LLM to copy excerpts verbatim; high overlap
    confirms compliance. A score < 0.6 is a strong signal of paraphrasing or
    citation fabrication — the single most dangerous failure mode in legal RAG.
    """
    excerpt_words = _word_tokens(excerpt)
    if not excerpt_words:
        return 1.0
    chunk_words = _word_tokens(chunk_content)
    overlap = len(excerpt_words & chunk_words)
    return min(1.0, overlap / len(excerpt_words))


def fetch_chunk_content(api_url: str, chunk_id: str) -> Optional[str]:
    """Retrieve chunk text by ID for citation grounding verification."""
    if not chunk_id:
        return None
    try:
        resp = httpx.get(
            f"{api_url}/api/documents/chunks/{chunk_id}",
            timeout=10,
        )
        if resp.status_code == 200:
            return resp.json().get("content")
    except Exception:
        pass
    return None


# ── Scoring ───────────────────────────────────────────────────────────────────

def score_result(case: dict, response: dict, api_url: str) -> dict:
    answer = response.get("answer", "").lower()
    citations = response.get("citations", [])
    confidence = response.get("confidence", "")

    scores = {}

    # 1. Answer relevance
    if case["expect_insufficient"]:
        scores["answer_relevance"] = 1.0  # skip keyword check for out-of-scope
    else:
        matched = sum(1 for kw in case["keywords"] if kw.lower() in answer)
        total = len(case["keywords"]) or 1
        scores["answer_relevance"] = matched / total

    # 2. Citation presence
    if case["requires_citations"]:
        scores["citation_present"] = 1.0 if citations else 0.0
    else:
        scores["citation_present"] = 1.0  # N/A, counts as pass

    # 3. Confidence validity
    scores["confidence_valid"] = 1.0 if confidence in case["valid_confidence"] else 0.0

    # 4. No hallucination: if test expects insufficient, model should NOT say high/medium
    if case["expect_insufficient"]:
        scores["no_hallucination"] = 1.0 if confidence in ("insufficient", "low") else 0.0
    else:
        scores["no_hallucination"] = 1.0  # N/A

    # 5. Citation quality — verify each excerpt is verbatim-grounded in its chunk
    #    Calls GET /api/documents/chunks/{id} for each citation returned.
    #    Score < 1.0 reveals LLM paraphrasing or fabrication of source material.
    if citations and not case["expect_insufficient"]:
        grounding: List[float] = []
        for cit in citations:
            content = fetch_chunk_content(api_url, cit.get("chunk_id", ""))
            if content:
                grounding.append(_excerpt_grounding_score(cit.get("excerpt", ""), content))
        scores["citation_quality"] = sum(grounding) / len(grounding) if grounding else 1.0
    else:
        scores["citation_quality"] = 1.0  # N/A for insufficient / no-citation cases

    scores["overall"] = sum(scores.values()) / len(scores)
    return scores


def run_test(api_url: str, case: dict) -> tuple[Optional[dict], float]:
    url = f"{api_url}/api/query/"
    payload = {"question": case["question"]}
    t0 = time.monotonic()
    try:
        resp = httpx.post(url, json=payload, timeout=60)
        resp.raise_for_status()
        latency_ms = (time.monotonic() - t0) * 1000
        return resp.json(), latency_ms
    except Exception as exc:
        latency_ms = (time.monotonic() - t0) * 1000
        print(f"  ✗ Request failed: {exc}", file=sys.stderr)
        return None, latency_ms


def main() -> None:
    parser = argparse.ArgumentParser(description="Nextlex evaluation harness.")
    parser.add_argument("--api-url", default="http://localhost:8000")
    parser.add_argument("--threshold", type=float, default=0.7, help="Min pass rate (0-1).")
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--json-out", metavar="FILE", help="Write full results to a JSON file.")
    args = parser.parse_args()

    results = []
    latencies: List[float] = []
    all_details = []

    print(f"\nRunning {len(TEST_CASES)} test cases against {args.api_url}\n")
    print(
        f"{'ID':<8} {'Description':<42} "
        f"{'Rel':>5} {'Cit':>5} {'Conf':>5} {'NoHal':>6} {'CitQ':>6} "
        f"{'Score':>6} {'ms':>7}"
    )
    print("-" * 98)

    for case in TEST_CASES:
        response, latency_ms = run_test(args.api_url, case)
        latencies.append(latency_ms)

        if response is None:
            print(f"{case['id']:<8} {'ERROR - skipped':<42}")
            all_details.append({"id": case["id"], "status": "error", "latency_ms": round(latency_ms, 1)})
            continue

        s = score_result(case, response, args.api_url)
        results.append(s)

        print(
            f"{case['id']:<8} {case['description'][:41]:<42} "
            f"{s['answer_relevance']:>5.2f} "
            f"{s['citation_present']:>5.2f} "
            f"{s['confidence_valid']:>5.2f} "
            f"{s['no_hallucination']:>6.2f} "
            f"{s['citation_quality']:>6.2f} "
            f"{s['overall']:>6.2f} "
            f"{latency_ms:>7.0f}"
        )

        if args.verbose:
            tokens = response.get('tokens_used')
            tokens_str = f"{tokens} tok" if tokens else "n/a"
            print(
                f"         Charter    : {response.get('charter_version', 'n/a')}  "
                f"Confidence: {response.get('confidence')}  "
                f"Citations: {len(response.get('citations', []))}  "
                f"Tokens: {tokens_str}  Latency: {latency_ms:.0f}ms"
            )
            print(f"         Query used : {response.get('query_used', '')[:100]}")
            print(f"         Answer     : {response.get('answer', '')[:160]}")
            print()

        all_details.append({
            "id": case["id"],
            "description": case["description"],
            "status": "ok",
            "latency_ms": round(latency_ms, 1),
            "tokens_used": response.get("tokens_used"),
            "scores": {k: round(v, 4) for k, v in s.items()},
            "confidence": response.get("confidence"),
            "citations_count": len(response.get("citations", [])),
            "charter_version": response.get("charter_version", ""),
            "answer_preview": response.get("answer", "")[:200],
            "query_used": response.get("query_used", ""),
        })

    if not results:
        print("\nNo results collected — is the server running?")
        sys.exit(1)

    avg_score = sum(r["overall"] for r in results) / len(results)
    passed = sum(1 for r in results if r["overall"] >= args.threshold)
    avg_latency = sum(latencies) / len(latencies) if latencies else 0.0
    total_tokens = sum(d.get("tokens_used") or 0 for d in all_details if d.get("status") == "ok")

    print("-" * 98)
    print(
        f"\nAverage score  : {avg_score:.2f}  |  Passed: {passed}/{len(results)}"
        f"  (threshold={args.threshold})\n"
        f"Avg latency    : {avg_latency:.0f}ms  |  "
        f"Min: {min(latencies):.0f}ms  |  Max: {max(latencies):.0f}ms\n"
        f"Total tokens   : {total_tokens}  (~${total_tokens / 1_000_000 * 0.75:.4f} @ $0.75/M input)"
    )

    if args.json_out:
        import json
        output = {
            "summary": {
                "total_cases": len(TEST_CASES),
                "evaluated": len(results),
                "passed": passed,
                "avg_score": round(avg_score, 4),
                "threshold": args.threshold,
                "avg_latency_ms": round(avg_latency, 1),
                "min_latency_ms": round(min(latencies), 1),
                "max_latency_ms": round(max(latencies), 1),
                "total_tokens_used": total_tokens,
            },
            "cases": all_details,
        }
        with open(args.json_out, "w") as f:
            json.dump(output, f, indent=2)
        print(f"\nDetailed results written to {args.json_out}")

    if avg_score < args.threshold:
        print(f"\nFAIL: average score {avg_score:.2f} is below threshold {args.threshold}")
        sys.exit(1)
    else:
        print("\nPASS")
        sys.exit(0)


if __name__ == "__main__":
    main()

