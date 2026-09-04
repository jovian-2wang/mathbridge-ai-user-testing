"""Approved micro-skill -> STAAR recommendation matcher for MathBridge.

v2 change:
- Reads the approval-gated BASE TABLES directly instead of depending on the
  newly-created runtime view being visible to PostgREST immediately.
- Still requires BOTH teacher_review_status='approved' and runtime_enabled=true.
- Uses only exact structured Grade 6 micro-skill IDs such as G6.M2.R1.
- No LLM, embedding, keyword, or fuzzy matching.
"""

from __future__ import annotations

import re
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
        "source": item.get("source_name"),
        "source_url": item.get("source_url"),
        "reason": link.get("reason"),
        "match_type": link.get("match_type"),
        "priority": link.get("priority"),
        "link_id": link.get("link_id"),
    }


def get_runtime_staar_recommendations(
    micro_skill_id: str,
    *,
    limit: int = 6,
) -> list[dict[str, Any]]:
    """Read approved links + approved items directly from Supabase base tables."""
    normalized = str(micro_skill_id or "").strip().upper()
    if not _G6_MICRO_SKILL_RE.fullmatch(normalized):
        return []

    safe_limit = max(1, min(int(limit or 6), 12))

    try:
        client = _client()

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

        item_ids = list(dict.fromkeys(str(row["staar_item_id"]) for row in links))

        item_response = (
            client
            .table("curriculum_staar_items")
            .select(
                "staar_item_id,assessment_year,grade_level,item_number,"
                "teks_code,item_type,canonical_title,task_summary,"
                "source_name,source_url,teacher_review_status,runtime_enabled"
            )
            .in_("staar_item_id", item_ids)
            .eq("teacher_review_status", _APPROVED)
            .eq("runtime_enabled", True)
            .execute()
        )

    except CurriculumRepositoryError:
        raise
    except Exception as exc:
        raise StaarMatcherError(
            "Could not read approved STAAR base-table records."
        ) from exc

    items_by_id = {
        str(row.get("staar_item_id")): row
        for row in (getattr(item_response, "data", None) or [])
        if isinstance(row, dict) and row.get("staar_item_id")
    }

    recommendations: list[dict[str, Any]] = []
    for link in links:
        item = items_by_id.get(str(link.get("staar_item_id")))
        if not item:
            # A link is not usable unless its referenced item is also approved/enabled.
            continue
        recommendations.append(_item_for_teacher(link, item))

    return recommendations[:safe_limit]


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
