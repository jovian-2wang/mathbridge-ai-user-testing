"""Approved micro-skill -> STAAR recommendation matcher for MathBridge.

Important boundaries:
- Reads only the approval-gated Supabase runtime view.
- Uses an exact structured Grade 6 micro-skill ID such as G6.M2.R3.
- Does not use an LLM, embeddings, keyword guessing, or fuzzy matching.
- Does not write student state or mastery.
"""

from __future__ import annotations

import re
from typing import Any

from ai.curriculum_repository import CurriculumRepositoryError, _client


_RUNTIME_VIEW = "curriculum_runtime_staar_recommendations"
_COLUMNS = (
    "link_id,micro_skill_id,staar_item_id,assessment_year,grade_level,"
    "item_number,teks_code,item_type,canonical_title,task_summary,"
    "source_name,source_url,match_type,reason,priority"
)
_G6_MICRO_SKILL_RE = re.compile(r"\bG6\.M\d+\.R\d+\b", re.IGNORECASE)


class StaarMatcherError(RuntimeError):
    """Raised when the approved STAAR recommendation view cannot be read."""


def _first_exact_g6_micro_skill(*values: Any) -> str:
    """Return the first exact structured Grade 6 micro-skill ID found."""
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
            preferred = [value.get(key) for key in preferred_keys]
            found = _first_exact_g6_micro_skill(*preferred)
            if found:
                return found
    return ""


def resolve_target_micro_skill_id(
    *,
    student: dict | None = None,
    signals: dict | None = None,
    diagnosis: dict | None = None,
) -> str:
    """Resolve only a structured Grade 6 target; never infer from prose."""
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


def _row_to_teacher_item(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "staar_item_id": row.get("staar_item_id"),
        "year": row.get("assessment_year"),
        "grade": row.get("grade_level"),
        "question_number": row.get("item_number"),
        "teks": row.get("teks_code"),
        "micro_skill_id": row.get("micro_skill_id"),
        "title": row.get("canonical_title"),
        "task_summary": row.get("task_summary"),
        "source": row.get("source_name"),
        "source_url": row.get("source_url"),
        "reason": row.get("reason"),
        "match_type": row.get("match_type"),
        "priority": row.get("priority"),
        "link_id": row.get("link_id"),
    }


def get_runtime_staar_recommendations(
    micro_skill_id: str,
    *,
    limit: int = 6,
) -> list[dict[str, Any]]:
    """Read approved STAAR items for one exact Grade 6 micro-skill."""
    normalized = str(micro_skill_id or "").strip().upper()
    if not _G6_MICRO_SKILL_RE.fullmatch(normalized):
        return []

    safe_limit = max(1, min(int(limit or 6), 12))

    try:
        response = (
            _client()
            .table(_RUNTIME_VIEW)
            .select(_COLUMNS)
            .eq("micro_skill_id", normalized)
            .order("priority")
            .order("assessment_year", desc=True)
            .limit(safe_limit)
            .execute()
        )
    except CurriculumRepositoryError:
        raise
    except Exception as exc:
        raise StaarMatcherError(
            "Could not read approved STAAR recommendations."
        ) from exc

    rows = getattr(response, "data", None) or []
    return [
        _row_to_teacher_item(row)
        for row in rows
        if isinstance(row, dict)
    ][:safe_limit]


def recommend_staar_for_learning_state(
    *,
    student: dict | None = None,
    signals: dict | None = None,
    diagnosis: dict | None = None,
    limit: int = 6,
) -> list[dict[str, Any]]:
    """Resolve the structured target micro-skill, then read approved matches."""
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
