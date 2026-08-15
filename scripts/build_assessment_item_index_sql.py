#!/usr/bin/env python3
"""Convert reviewed assessment item records into safe upsert SQL.

The JSON file is the item-by-item review artifact.  This script only writes
the index table; it cannot promote a record or turn on runtime access.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


REQUIRED = {"source_item_id", "source_id", "source_locator", "item_payload", "content_sha256"}


def _literal(value: Any) -> str:
    return "'" + json.dumps(value, ensure_ascii=False, separators=(",", ":")).replace("'", "''") + "'::jsonb"


def _text_literal(value: Any) -> str:
    return "'" + str(value).replace("'", "''") + "'"


def _array(values: Any) -> str:
    values = values or []
    if not isinstance(values, list) or any(not isinstance(value, str) or not value for value in values):
        raise ValueError("graph identifier lists must contain non-empty strings")
    return "array[" + ",".join(_text_literal(value) for value in values) + "]::text[]"


def _row(item: dict[str, Any]) -> str:
    missing = REQUIRED - item.keys()
    if missing:
        raise ValueError(f"{item.get('source_item_id', '<unknown>')}: missing {sorted(missing)}")
    columns = [
        "source_item_id", "source_id", "source_locator", "item_payload", "content_sha256", "indexing_status",
        "proposed_source_task_id", "lesson_id", "micro_skill_id", "approved_task_spec", "validator_spec",
        "vocabulary_ids", "misconception_ids", "prerequisite_ids", "approved_visual_id", "approved_hints",
        "evidence_rule_spec", "teacher_review_status",
    ]
    values = [
        _text_literal(item["source_item_id"]), _text_literal(item["source_id"]), _literal(item["source_locator"]),
        _literal(item["item_payload"]), _text_literal(item["content_sha256"]), _text_literal(item.get("indexing_status", "extracted")),
        "null" if item.get("proposed_source_task_id") is None else _text_literal(item["proposed_source_task_id"]),
        "null" if item.get("lesson_id") is None else _text_literal(item["lesson_id"]),
        "null" if item.get("micro_skill_id") is None else _text_literal(item["micro_skill_id"]),
        "null" if item.get("approved_task_spec") is None else _literal(item["approved_task_spec"]),
        "null" if item.get("validator_spec") is None else _literal(item["validator_spec"]),
        _array(item.get("vocabulary_ids")), _array(item.get("misconception_ids")), _array(item.get("prerequisite_ids")),
        "null" if item.get("approved_visual_id") is None else _text_literal(item["approved_visual_id"]),
        _literal(item.get("approved_hints", [])),
        "null" if item.get("evidence_rule_spec") is None else _literal(item["evidence_rule_spec"]),
        _text_literal(item.get("teacher_review_status", "pending")),
    ]
    updates = ", ".join(f"{column}=excluded.{column}" for column in columns[1:]) + ", updated_at=now()"
    return f"insert into public.curriculum_source_items ({','.join(columns)}) values ({','.join(values)}) on conflict (source_item_id) do update set {updates};"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    items = payload.get("items") if isinstance(payload, dict) else None
    if not isinstance(items, list):
        raise SystemExit("Expected an object with an items list.")
    sql = ["begin;"]
    sql.extend(_row(item) for item in items if isinstance(item, dict))
    sql.append("commit;")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("\n".join(sql) + "\n", encoding="utf-8")
    print(f"Wrote {len(items)} item-index upserts to {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
