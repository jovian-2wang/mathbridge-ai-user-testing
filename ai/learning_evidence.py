"""Write normalized, auditable learning events to the curriculum database."""

from __future__ import annotations

from typing import Any

from ai.curriculum_repository import _client


def record_curriculum_learning_event(
    *, student_id: str, task: dict[str, Any], learning_state: dict[str, Any],
    event_type: str, outcome: str, correctness: bool | None = None,
    vocabulary_status: str = "", vocabulary_ids: list[str] | None = None,
    math_performance: str = "", possible_misconception_id: str = "",
    confirmed_misconception_id: str = "", visual_id: str = "",
    response_text: str = "", payload: dict[str, Any] | None = None,
) -> bool:
    """Persist a universal evidence event; never estimate mastery here."""
    if not student_id or not task.get("micro_skill_id") or not task.get("source_task_id"):
        return False
    row = {
        "student_id": str(student_id),
        "micro_skill_id": str(task.get("micro_skill_id")),
        "source_task_id": str(task.get("source_task_id")),
        "question_template_id": task.get("question_template_id") or None,
        "workflow_id": str(learning_state.get("workflow_id") or "") or None,
        "workflow_step_id": str(learning_state.get("current_step_id") or "") or None,
        "event_type": str(event_type),
        "outcome": str(outcome),
        "correctness": correctness,
        "hint_level": min(max(int(learning_state.get("hint_level") or 0), 0), 5),
        "vocabulary_status": str(vocabulary_status or learning_state.get("vocabulary_status") or "not_checked"),
        "vocabulary_ids": [str(value) for value in vocabulary_ids or learning_state.get("vocabulary_ids") or [] if str(value)],
        "math_performance": str(math_performance or learning_state.get("math_performance") or "not_yet_classified"),
        "possible_misconception_id": str(possible_misconception_id or learning_state.get("possible_misconception_id") or "") or None,
        "confirmed_misconception_id": str(confirmed_misconception_id or learning_state.get("confirmed_misconception_id") or "") or None,
        "visual_id": str(visual_id or "") or None,
        "response_text": str(response_text or "") or None,
        "payload": payload if isinstance(payload, dict) else {},
    }
    try:
        _client().table("curriculum_student_learning_events").insert(row).execute()
        return True
    except Exception as exc:
        print("CURRICULUM LEARNING EVENT WRITE ERROR:", repr(exc), flush=True)
        return False


__all__ = ["record_curriculum_learning_event"]
