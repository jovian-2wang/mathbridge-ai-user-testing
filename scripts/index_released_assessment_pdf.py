#!/usr/bin/env python3
"""Create an auditable *per-item* indexing queue from a released assessment PDF.

The script only extracts source text and page/item locations.  It never assigns
a micro-skill, vocabulary, misconception, visual, validator, approval, or
runtime release.  Those are reviewed in the database through the unified
curriculum graph before ``curriculum_promote_indexed_item`` can run.

Usage:
  python scripts/index_released_assessment_pdf.py \
    --pdf /path/2024-staar-6-math.pdf --source-id G6_R093 \
    --item-prefix STAAR.G6.2024 --out data/candidates/staar_2024_g6.json
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from pathlib import Path
from typing import Any


ITEM_START = re.compile(r"(?m)^\s*(?P<number>[1-9][0-9]?)\s+(?=[A-Z])")


def _read_pdf_pages(path: Path) -> list[str]:
    try:
        import fitz  # PyMuPDF
    except ImportError as exc:
        raise SystemExit("PyMuPDF is required: pip install pymupdf") from exc
    document = fitz.open(path)
    try:
        return [page.get_text("text") for page in document]
    finally:
        document.close()


def _item_candidates(pages: list[str], source_id: str, prefix: str) -> list[dict[str, Any]]:
    """Split only clear, numbered text blocks; ambiguous pages stay reviewable."""
    output: list[dict[str, Any]] = []
    seen: set[str] = set()
    for page_number, page_text in enumerate(pages, start=1):
        matches = list(ITEM_START.finditer(page_text))
        for index, match in enumerate(matches):
            number = match.group("number")
            if number in seen:
                # A repeated number normally indicates a continuation page.
                continue
            end = matches[index + 1].start() if index + 1 < len(matches) else len(page_text)
            excerpt = page_text[match.start() : end].strip()
            if len(excerpt) < 24:
                continue
            seen.add(number)
            digest = hashlib.sha256(excerpt.encode("utf-8")).hexdigest()
            output.append(
                {
                    "source_item_id": f"{prefix}.ITEM.{int(number):02d}",
                    "source_id": source_id,
                    "source_locator": {"page_start": page_number, "page_end": page_number, "item_number": number},
                    "item_payload": {
                        "title": f"Released assessment item {number}",
                        "source_text": excerpt,
                        "summary": "Unreviewed source extraction; curriculum mapping not assigned.",
                    },
                    "content_sha256": digest,
                    "indexing_status": "extracted",
                    "teacher_review_status": "pending",
                }
            )
    return output


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True, type=Path)
    parser.add_argument("--source-id", required=True)
    parser.add_argument("--item-prefix", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    pages = _read_pdf_pages(args.pdf)
    payload = {
        "schema": "mathbridge.assessment-item-index.v1",
        "source_id": args.source_id,
        "items": _item_candidates(pages, args.source_id, args.item_prefix),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(payload['items'])} extracted item candidates to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
