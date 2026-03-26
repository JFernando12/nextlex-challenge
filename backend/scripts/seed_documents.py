"""
seed_documents.py
=================
Downloads a corpus of public-domain legal documents and ingests them
into the running Nextlex backend via the REST API.

Documents selected:
  1. Loper Bright Enterprises v. Raimondo (2024) — SCOTUS overturned Chevron deference
  2. West Virginia v. EPA (2022) — established the major questions doctrine

These two documents provide topical coverage across landmark administrative-law cases.
All are public-domain documents.

Usage:
    python scripts/seed_documents.py [--api-url http://localhost:8000]
"""

import argparse
import sys
import httpx

DOCUMENTS = [
    {
        "title": "Loper Bright Enterprises v. Raimondo (2024)",
        "source_url": "https://www.supremecourt.gov/opinions/23pdf/22-451_7m58.pdf",
    },
    {
        "title": "West Virginia v. EPA (2022)",
        "source_url": "https://www.supremecourt.gov/opinions/21pdf/20-1530_n758.pdf",
    },
]


def ingest(api_url: str, doc: dict) -> None:
    url = f"{api_url}/api/documents/ingest/url"
    print(f"\n→ Ingesting: {doc['title']}")
    print(f"  URL: {doc['source_url']}")
    try:
        resp = httpx.post(url, json=doc, timeout=600)
        resp.raise_for_status()
        data = resp.json()
        print(f"  ✓ document_id={data['document_id']}  chunks={data['total_chunks']}")
    except httpx.HTTPStatusError as e:
        print(f"  ✗ HTTP {e.response.status_code}: {e.response.text[:300]}", file=sys.stderr)
    except Exception as e:
        print(f"  ✗ Error: {e}", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed Nextlex with public legal documents.")
    parser.add_argument("--api-url", default="http://localhost:8000", help="Base URL of the API.")
    args = parser.parse_args()

    print(f"Seeding {len(DOCUMENTS)} documents to {args.api_url} ...")
    for doc in DOCUMENTS:
        ingest(args.api_url, doc)
    print("\nDone.")


if __name__ == "__main__":
    main()
