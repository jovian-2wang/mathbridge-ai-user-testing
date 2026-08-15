#!/usr/bin/env python3
"""Build per-item candidate files from the STAAR source documents already registered in Supabase.

This is deliberately a source-indexing job, not a runtime publisher.  It reads
only the governed source registry, downloads public released-test PDFs from the
registered URL when a local file is not supplied, and writes item candidates as
``extracted`` / ``pending``.  The SQL builder then imports those candidates for
staff mapping and teacher approval.
"""

from __future__ import annotations

import argparse
import json
import re
import tempfile
import urllib.request
from pathlib import Path
from typing import Any

from ai.curriculum_repository import _client
from index_released_assessment_pdf import _item_candidates, _read_pdf_pages


DEFAULT_INCLUDE = re.compile(r"(?:test|sampler|practice)", re.IGNORECASE)
DEFAULT_EXCLUDE = re.compile(r"(?:answer|key|rationale|expectation|scoring)", re.IGNORECASE)


def _registered_sources() -> list[dict[str, Any]]:
    response = _client().table("curriculum_sources").select("source_id,payload").execute()
    return [row for row in (getattr(response, "data", None) or []) if isinstance(row, dict)]


def _eligible(row: dict[str, Any], include: re.Pattern[str], exclude: re.Pattern[str]) -> bool:
    payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
    text = " ".join(str(payload.get(key) or "") for key in ("provider", "resource_name", "source_file_url"))
    return "staar" in text.lower() and bool(include.search(text)) and not bool(exclude.search(text))


def _download(url: str, destination: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "MathBridge curriculum indexer/1.0"})
    with urllib.request.urlopen(request, timeout=90) as response:
        destination.write_bytes(response.read())


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--include", default=DEFAULT_INCLUDE.pattern)
    parser.add_argument("--exclude", default=DEFAULT_EXCLUDE.pattern)
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    include, exclude = re.compile(args.include, re.IGNORECASE), re.compile(args.exclude, re.IGNORECASE)
    candidates: list[dict[str, Any]] = []
    selected = [row for row in _registered_sources() if _eligible(row, include, exclude)]
    if args.limit is not None:
        selected = selected[: max(args.limit, 0)]

    with tempfile.TemporaryDirectory(prefix="mathbridge-staar-") as directory:
        root = Path(directory)
        for row in selected:
            source_id = str(row.get("source_id") or "").strip()
            payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
            url = str(payload.get("source_file_url") or "").strip()
            if not source_id or not url:
                continue
            pdf_path = root / f"{source_id}.pdf"
            try:
                _download(url, pdf_path)
                candidates.extend(_item_candidates(_read_pdf_pages(pdf_path), source_id, f"STAAR.{source_id}"))
            except Exception as exc:
                print(f"SKIP {source_id}: {exc}")

    payload = {
        "schema": "mathbridge.assessment-item-index.v1",
        "sources_considered": [str(row.get("source_id")) for row in selected],
        "items": candidates,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {len(candidates)} extracted item candidates from {len(selected)} registered STAAR documents.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
