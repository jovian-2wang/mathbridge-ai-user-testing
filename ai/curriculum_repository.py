"""Safe Supabase access for MathBridge's structured curriculum runtime.

This module is deliberately separate from ``ai.rag``. Adding it to the
``curriculum-data-integration`` branch establishes and tests the database
boundary without changing the live tutoring or visual-generation paths.

Runtime candidate records are returned only when both governance gates pass:

* ``teacher_review_status == "approved"``
* ``runtime_enabled is True``

TEKS and lesson rows are source-backed registry metadata and do not use the
candidate approval columns.
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
LOOKUP_INDEX_PATH = (
    PROJECT_ROOT / "data" / "curriculum_runtime" / "lookup_index.json"
)

APPROVED_REVIEW_STATUS = "approved"

# Public names are intentionally mapped to fixed table/id/index names. Callers
# cannot supply arbitrary database identifiers.
_RUNTIME_REGISTRIES: dict[str, tuple[str, str, str]] = {
    "micro_skills": (
        "curriculum_micro_skills",
        "micro_skill_id",
        "micro_skill_ids",
    ),
    "prerequisites": (
        "curriculum_prerequisites",
        "prerequisite_id",
        "prerequisite_ids",
    ),
    "vocabulary": (
        "curriculum_vocabulary",
        "vocabulary_id",
        "vocabulary_ids",
    ),
    "misconceptions": (
        "curriculum_misconceptions",
        "misconception_id",
        "misconception_ids",
    ),
}


class CurriculumRepositoryError(RuntimeError):
    """Raised when the structured curriculum store cannot be read safely."""


def _clean_setting(value: Any, default: str = "") -> str:
    if value is None:
        return str(default or "")

    text = str(value).strip()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"'}:
        text = text[1:-1].strip()
    return text


def _get_secret_or_env(name: str, default: str = "") -> str:
    value = os.getenv(name)
    if value:
        return _clean_setting(value, default)

    try:
        import streamlit as st

        if name in st.secrets:
            return _clean_setting(st.secrets.get(name), default)
    except Exception:
        pass

    return _clean_setting(default)


def _supabase_credentials() -> tuple[str, str]:
    url = _get_secret_or_env("SUPABASE_URL")
    key = (
        _get_secret_or_env("SUPABASE_SERVICE_KEY")
        or _get_secret_or_env("SUPABASE_SERVICE_ROLE_KEY")
        or _get_secret_or_env("SUPABASE_SECRET_KEY")
    )

    missing = []
    if not url:
        missing.append("SUPABASE_URL")
    if not key:
        missing.append("SUPABASE_SERVICE_KEY")

    if missing:
        raise CurriculumRepositoryError(
            "Missing Streamlit Secret(s): " + ", ".join(missing)
        )

    return url, key


@lru_cache(maxsize=1)
def _client_for(url: str, key: str):
    from supabase import create_client

    return create_client(url, key)


def _client():
    url, key = _supabase_credentials()
    try:
        return _client_for(url, key)
    except Exception as exc:
        raise CurriculumRepositoryError(
            "Could not create the Supabase curriculum client."
        ) from exc


@lru_cache(maxsize=1)
def load_lookup_index() -> dict[str, dict[str, list[str]]]:
    """Load the small, non-secret TEKS-to-record lookup committed to GitHub."""
    if not LOOKUP_INDEX_PATH.exists():
        raise CurriculumRepositoryError(
            "Missing data/curriculum_runtime/lookup_index.json."
        )

    try:
        raw = json.loads(LOOKUP_INDEX_PATH.read_text(encoding="utf-8"))
    except Exception as exc:
        raise CurriculumRepositoryError(
            "Could not parse data/curriculum_runtime/lookup_index.json."
        ) from exc

    if not isinstance(raw, dict):
        raise CurriculumRepositoryError("Curriculum lookup index must be an object.")

    return raw


def _payloads(response: Any) -> list[dict[str, Any]]:
    rows = getattr(response, "data", None) or []
    payloads = []

    for row in rows:
        if not isinstance(row, dict):
            continue
        payload = row.get("payload")
        if isinstance(payload, dict):
            payloads.append(payload)

    return payloads


def _read_core_payloads(
    table_name: str,
    id_column: str,
    record_ids: list[str],
) -> list[dict[str, Any]]:
    if not record_ids:
        return []

    try:
        response = (
            _client()
            .table(table_name)
            .select(f"{id_column},payload")
            .in_(id_column, record_ids)
            .execute()
        )
    except Exception as exc:
        raise CurriculumRepositoryError(
            f"Could not read source-backed curriculum table {table_name}."
        ) from exc

    return _payloads(response)


def _read_approved_payloads(
    table_name: str,
    id_column: str,
    record_ids: list[str],
) -> list[dict[str, Any]]:
    """Read candidate records only after both approval gates pass."""
    if not record_ids:
        return []

    try:
        response = (
            _client()
            .table(table_name)
            .select(
                f"{id_column},payload,teacher_review_status,runtime_enabled"
            )
            .in_(id_column, record_ids)
            .eq("teacher_review_status", APPROVED_REVIEW_STATUS)
            .eq("runtime_enabled", True)
            .execute()
        )
    except Exception as exc:
        raise CurriculumRepositoryError(
            f"Could not read approved curriculum table {table_name}."
        ) from exc

    return _payloads(response)


def get_curriculum_bundle(teks_code: str) -> dict[str, Any]:
    """Resolve one TEKS code into source metadata and approved runtime records."""
    normalized_teks = str(teks_code or "").strip().upper()
    index_entry = load_lookup_index().get(normalized_teks)

    if not isinstance(index_entry, dict):
        return {
            "teks_code": normalized_teks,
            "found": False,
            "teks": [],
            "lessons": [],
            **{name: [] for name in _RUNTIME_REGISTRIES},
        }

    result: dict[str, Any] = {
        "teks_code": normalized_teks,
        "found": True,
        "teks": _read_core_payloads(
            "curriculum_teks",
            "teks_code",
            [normalized_teks],
        ),
        "lessons": _read_core_payloads(
            "curriculum_lessons",
            "lesson_id",
            list(index_entry.get("lesson_ids") or []),
        ),
    }

    for public_name, (
        table_name,
        id_column,
        index_key,
    ) in _RUNTIME_REGISTRIES.items():
        result[public_name] = _read_approved_payloads(
            table_name,
            id_column,
            list(index_entry.get(index_key) or []),
        )

    return result


def check_curriculum_connection() -> dict[str, Any]:
    """Perform a small read-only health check without returning private data."""
    index = load_lookup_index()
    try:
        response = (
            _client()
            .table("curriculum_teks")
            .select("teks_code")
            .limit(1)
            .execute()
        )
    except Exception as exc:
        raise CurriculumRepositoryError(
            "Supabase curriculum connection check failed."
        ) from exc

    return {
        "connected": True,
        "lookup_teks_count": len(index),
        "database_read_succeeded": isinstance(
            getattr(response, "data", None), list
        ),
        "governance_filter": (
            "teacher_review_status=approved and runtime_enabled=true"
        ),
    }


__all__ = [
    "CurriculumRepositoryError",
    "check_curriculum_connection",
    "get_curriculum_bundle",
    "load_lookup_index",
]
