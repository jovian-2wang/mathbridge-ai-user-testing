#!/usr/bin/env python3
"""Validate and optionally import MathBridge curriculum JSONL into Supabase.

The command is a dry run by default. It connects to Supabase only when
``--apply`` is supplied. Candidate records must remain pending and disabled.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable


@dataclass(frozen=True)
class ImportSpec:
    filename: str
    table: str
    primary_key: str
    candidate: bool = False


IMPORT_SPECS = (
    ImportSpec("teks_registry.jsonl", "curriculum_teks", "teks_code"),
    ImportSpec("lesson_registry.jsonl", "curriculum_lessons", "lesson_id"),
    ImportSpec(
        "micro_skills.candidates.jsonl",
        "curriculum_micro_skills",
        "micro_skill_id",
        candidate=True,
    ),
    ImportSpec(
        "prerequisite_map.candidates.jsonl",
        "curriculum_prerequisites",
        "prerequisite_id",
        candidate=True,
    ),
    ImportSpec(
        "vocabulary_registry.candidates.jsonl",
        "curriculum_vocabulary",
        "vocabulary_id",
        candidate=True,
    ),
    ImportSpec(
        "visual_registry.candidates.jsonl",
        "curriculum_visuals",
        "visual_id",
        candidate=True,
    ),
    ImportSpec(
        "misconception_registry.candidates.jsonl",
        "curriculum_misconceptions",
        "misconception_id",
        candidate=True,
    ),
    ImportSpec(
        "hint_ladders.candidates.jsonl",
        "curriculum_hint_ladders",
        "hint_id",
        candidate=True,
    ),
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate MathBridge curriculum JSONL; use --apply to import."
    )
    parser.add_argument(
        "--candidate-dir",
        type=Path,
        default=Path("data/curriculum_runtime/candidate_data"),
        help="Directory containing the eight private JSONL files.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=200,
        help="Rows per Supabase upsert (default: 200).",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write to Supabase. Without this flag, validation only is performed.",
    )
    return parser.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line_number, raw_line in enumerate(handle, start=1):
            line = raw_line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path.name}:{line_number}: invalid JSON: {exc}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path.name}:{line_number}: expected a JSON object")
            rows.append(row)
    return rows


def validate_rows(spec: ImportSpec, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"{spec.filename}: file is empty")

    seen: set[str] = set()
    for position, row in enumerate(rows, start=1):
        record_id = row.get(spec.primary_key)
        if not isinstance(record_id, str) or not record_id.strip():
            raise ValueError(
                f"{spec.filename}:{position}: missing non-empty {spec.primary_key}"
            )
        if record_id in seen:
            raise ValueError(
                f"{spec.filename}:{position}: duplicate {spec.primary_key}={record_id!r}"
            )
        seen.add(record_id)

        if spec.candidate:
            status = str(row.get("teacher_review_status", "")).lower()
            enabled = row.get("runtime_enabled")
            if status != "pending" or enabled is not False:
                raise ValueError(
                    f"{spec.filename}:{position}: candidate {record_id!r} must have "
                    "teacher_review_status='pending' and runtime_enabled=false"
                )


def database_rows(
    spec: ImportSpec, rows: Iterable[dict[str, Any]]
) -> list[dict[str, Any]]:
    prepared = []
    for payload in rows:
        item: dict[str, Any] = {
            spec.primary_key: payload[spec.primary_key],
            "payload": payload,
        }
        if spec.candidate:
            item["teacher_review_status"] = "pending"
            item["runtime_enabled"] = False
        prepared.append(item)
    return prepared


def chunks(rows: list[dict[str, Any]], size: int) -> Iterable[list[dict[str, Any]]]:
    for start in range(0, len(rows), size):
        yield rows[start : start + size]


def get_supabase_client():
    try:
        from dotenv import load_dotenv
        from supabase import create_client
    except ImportError as exc:
        raise RuntimeError(
            "Missing dependencies. Run: pip install python-dotenv supabase"
        ) from exc

    load_dotenv()
    url = os.getenv("SUPABASE_URL", "").strip()
    key = os.getenv("SUPABASE_SERVICE_KEY", "").strip()
    if not url or not key:
        raise RuntimeError(
            "SUPABASE_URL and SUPABASE_SERVICE_KEY are required for --apply"
        )
    return create_client(url, key)


def main() -> int:
    args = parse_args()
    candidate_dir = args.candidate_dir.expanduser().resolve()
    if args.batch_size < 1 or args.batch_size > 1000:
        print("ERROR: --batch-size must be between 1 and 1000", file=sys.stderr)
        return 2

    validated: list[tuple[ImportSpec, list[dict[str, Any]]]] = []
    try:
        for spec in IMPORT_SPECS:
            path = candidate_dir / spec.filename
            if not path.is_file():
                raise FileNotFoundError(f"missing required file: {path}")
            rows = read_jsonl(path)
            validate_rows(spec, rows)
            validated.append((spec, rows))
    except (OSError, ValueError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    total = sum(len(rows) for _, rows in validated)
    mode = "APPLY" if args.apply else "DRY RUN"
    print(f"MathBridge curriculum import: {mode}")
    print(f"Source directory: {candidate_dir}")
    for spec, rows in validated:
        label = "candidate" if spec.candidate else "source-verified"
        print(f"  {spec.filename}: {len(rows)} -> {spec.table} ({label})")
    print(f"Validated total: {total} records")

    if not args.apply:
        print("No database writes performed. Re-run with --apply to import.")
        return 0

    try:
        client = get_supabase_client()
        imported = 0
        for spec, source_rows in validated:
            rows = database_rows(spec, source_rows)
            table_count = 0
            for batch in chunks(rows, args.batch_size):
                client.table(spec.table).upsert(
                    batch, on_conflict=spec.primary_key
                ).execute()
                table_count += len(batch)
            imported += table_count
            print(f"Imported {table_count} rows into {spec.table}")
    except Exception as exc:  # Supabase client exceptions vary by version.
        print(f"ERROR: import stopped: {exc}", file=sys.stderr)
        return 1

    print(f"Import complete: {imported} records upserted")
    print("Candidate records remain pending and runtime_enabled=false.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
