"""Approved micro-skill -> STAAR recommendation matcher for MathBridge.

v2 change:
- Reads the approval-gated BASE TABLES directly instead of depending on the
  newly-created runtime view being visible to PostgREST immediately.
- Still requires BOTH teacher_review_status='approved' and runtime_enabled=true.
- Uses only exact structured Grade 6 micro-skill IDs such as G6.M2.R1.
- No LLM, embedding, keyword, or fuzzy matching.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit
from typing import Any

from ai.curriculum_repository import CurriculumRepositoryError, _client


_G6_MICRO_SKILL_RE = re.compile(r"\bG6\.M\d+\.R\d+\b", re.IGNORECASE)
_APPROVED = "approved"


class StaarMatcherError(RuntimeError):
    """Raised when approved STAAR recommendation records cannot be read."""


def _first_exact_g6_micro_skill(*values: Any) -> str:
    for value in values:
        if isinstance(value, str):
            match = _G6_MICRO_SKILL_RE.search(value.strip())
            if match:
                return match.group(0).upper()

        elif isinstance(value, dict):
            preferred_keys = (
                "micro_skill_id",
                "target_micro_skill_id",
                "current_micro_skill_id",
                "active_micro_skill_id",
                "target_skill",
            )
            found = _first_exact_g6_micro_skill(
                *(value.get(key) for key in preferred_keys)
            )
            if found:
                return found

    return ""


def resolve_target_micro_skill_id(
    *,
    student: dict | None = None,
    signals: dict | None = None,
    diagnosis: dict | None = None,
) -> str:
    """Resolve a real structured Grade 6 micro-skill ID; never infer from prose."""
    student = student if isinstance(student, dict) else {}
    signals = signals if isinstance(signals, dict) else {}
    diagnosis = diagnosis if isinstance(diagnosis, dict) else {}

    current_signals = (
        student.get("current_signals")
        if isinstance(student.get("current_signals"), dict)
        else {}
    )
    current_diagnosis = (
        current_signals.get("skill_diagnosis")
        if isinstance(current_signals.get("skill_diagnosis"), dict)
        else {}
    )

    return _first_exact_g6_micro_skill(
        diagnosis,
        signals,
        current_diagnosis,
        current_signals,
        student.get("current_micro_skill_id"),
        student.get("active_micro_skill_id"),
        student.get("target_micro_skill_id"),
    )


@lru_cache(maxsize=1)
def _official_forms_by_document():
    catalog = Path(__file__).resolve().parents[1] / "data/curriculum/staar_grade6_math_forms.json"
    forms = json.loads(catalog.read_text(encoding="utf-8"))
    return {document: item["form"] for item in forms for document in [item["form"], *item["references"]]}


def official_practice_form(source_url):
    """Resolve the registered document to its companion test, never by year alone."""
    if not source_url:
        return ""
    parts = urlsplit(source_url.strip())
    lookup = _official_forms_by_document()
    source = parts._replace(fragment="").geturl()
    if source in lookup:
        return lookup[source]
    # TEA moved the releases from /student-assessment/ to /data-reports/.
    if parts.hostname == "tea.texas.gov":
        alternate = source.replace("/student-assessment/staar/released-test-questions/",
                                   "/data-reports/staar/released-test-questions/")
        if alternate == source:
            alternate = source.replace("/data-reports/staar/released-test-questions/",
                                       "/student-assessment/staar/released-test-questions/")
        return lookup.get(alternate, "")
    return ""


def _item_for_teacher(link: dict[str, Any], item: dict[str, Any]) -> dict[str, Any]:
    return {
        "staar_item_id": item.get("staar_item_id"),
        "year": item.get("assessment_year"),
        "grade": item.get("grade_level"),
        "question_number": item.get("item_number"),
        "teks": item.get("teks_code"),
        "micro_skill_id": link.get("micro_skill_id"),
        "title": item.get("canonical_title"),
        "task_summary": item.get("task_summary"),
        "question_text": item.get("question_text") or item.get("prompt") or item.get("stem"),
        "choices": item.get("choices") or item.get("options"),
        "source": item.get("source_name"),
        "source_url": item.get("source_url"),
        "reason": link.get("reason"),
        "match_type": link.get("match_type"),
        "priority": link.get("priority"),
        "link_id": link.get("link_id"),
    }


def _view_row_for_teacher(row: dict[str, Any]) -> dict[str, Any]:
    """Normalize one approval-gated runtime-view row for Teacher Dashboard."""
    return _item_for_teacher(row, row)


def get_runtime_staar_recommendations(
    micro_skill_id: str,
    *,
    limit: int = 6,
) -> list[dict[str, Any]]:
    """Read approved STAAR matches with runtime-view -> base-table fallback."""
    normalized = str(micro_skill_id or "").strip().upper()
    if not _G6_MICRO_SKILL_RE.fullmatch(normalized):
        return []

    safe_limit = max(1, min(int(limit or 6), 12))

    try:
        client = _client()
    except CurriculumRepositoryError:
        raise
    except Exception as exc:
        raise StaarMatcherError(
            f"Could not create STAAR Supabase client: {type(exc).__name__}: {exc}"
        ) from exc

    view_error: Exception | None = None

    # Path 1: use the approval-gated runtime view.
    try:
        view_response = (
            client
            .table("curriculum_runtime_staar_recommendations")
            .select("*")
            .eq("micro_skill_id", normalized)
            .order("priority")
            .order("assessment_year", desc=True)
            .limit(safe_limit)
            .execute()
        )

        view_rows = [
            row
            for row in (getattr(view_response, "data", None) or [])
            if isinstance(row, dict) and row.get("staar_item_id")
        ]

        if view_rows:
            return [
                _view_row_for_teacher(row)
                for row in view_rows[:safe_limit]
            ]

    except Exception as exc:
        view_error = exc

    # Path 2: direct base-table fallback with both approval gates.
    try:
        link_response = (
            client
            .table("curriculum_staar_micro_skill_links")
            .select(
                "link_id,micro_skill_id,staar_item_id,match_type,"
                "reason,priority,teacher_review_status,runtime_enabled"
            )
            .eq("micro_skill_id", normalized)
            .eq("teacher_review_status", _APPROVED)
            .eq("runtime_enabled", True)
            .order("priority")
            .limit(safe_limit)
            .execute()
        )

        links = [
            row
            for row in (getattr(link_response, "data", None) or [])
            if isinstance(row, dict) and row.get("staar_item_id")
        ]

        if not links:
            return []

        item_ids = list(
            dict.fromkeys(str(row["staar_item_id"]) for row in links)
        )

        item_response = (
            client
            .table("curriculum_staar_items")
            .select("*")
            .in_("staar_item_id", item_ids)
            .eq("teacher_review_status", _APPROVED)
            .eq("runtime_enabled", True)
            .execute()
        )

        items_by_id = {
            str(row.get("staar_item_id")): row
            for row in (getattr(item_response, "data", None) or [])
            if isinstance(row, dict) and row.get("staar_item_id")
        }

        recommendations: list[dict[str, Any]] = []
        for link in links:
            item = items_by_id.get(str(link.get("staar_item_id")))
            if item:
                recommendations.append(_item_for_teacher(link, item))

        return recommendations[:safe_limit]

    except CurriculumRepositoryError:
        raise
    except Exception as base_exc:
        view_detail = (
            f"{type(view_error).__name__}: {view_error}"
            if view_error is not None
            else "no rows returned from runtime view"
        )
        raise StaarMatcherError(
            "Could not read approved STAAR records. "
            f"Runtime view: {view_detail}. "
            f"Base tables: {type(base_exc).__name__}: {base_exc}"
        ) from base_exc


def recommend_staar_for_learning_state(
    *,
    student: dict | None = None,
    signals: dict | None = None,
    diagnosis: dict | None = None,
    limit: int = 6,
) -> list[dict[str, Any]]:
    micro_skill_id = resolve_target_micro_skill_id(
        student=student,
        signals=signals,
        diagnosis=diagnosis,
    )
    if not micro_skill_id:
        return []

    return get_runtime_staar_recommendations(
        micro_skill_id,
        limit=limit,
    )


__all__ = [
    "StaarMatcherError",
    "get_runtime_staar_recommendations",
    "recommend_staar_for_learning_state",
    "resolve_target_micro_skill_id",
]
