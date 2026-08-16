from __future__ import annotations

"""
Small student-runtime bridge for Visual Contract V1.1.

No curriculum IDs or representation decisions live here.
"""

from typing import Any, Callable, Mapping

from ai.approved_visual_runtime_v1_1 import execute_visual_contract_v1_1


_VISUAL_REQUEST_MARKERS = (
    "show me", "show a", "visual", "diagram", "draw", "picture", "graph", "table", "number line",
    "图", "画", "图片", "图形", "表格", "数轴",
    "mostrar", "muéstrame", "muestrame", "diagrama", "gráfica", "grafica", "tabla",
)


def detect_visual_request(text: str) -> bool:
    value = str(text or "").casefold()
    return any(marker in value for marker in _VISUAL_REQUEST_MARKERS)


def build_visual_runtime_state(
    *,
    user_text: str,
    problem_text: str,
    tutor_reply: str,
    language: str,
    support_level: int,
    turn_type: str,
    probe_count: int = 0,
    visual_selection: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    return {
        "events": {
            "student_requests_visual": detect_visual_request(user_text),
        },
        "metrics": {
            "support_level": max(0, int(support_level)),
            "probe_count": max(0, int(probe_count)),
        },
        "turn": {
            "turn_type": str(turn_type or ""),
        },
        "content": {
            "problem_text": str(problem_text or ""),
            "tutor_reply": str(tutor_reply or ""),
            "language": str(language or ""),
        },
        "visual_selection": dict(visual_selection or {}),
    }


def resolve_student_visual(
    *,
    task: Mapping[str, Any] | None,
    runtime_state: Mapping[str, Any],
    freeform_fallback: Callable[[], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    plan = execute_visual_contract_v1_1(
        task=task,
        runtime_state=runtime_state,
    )

    # If a contract exists, it owns visual semantics and timing.
    if plan.get("visual_contract_attached"):
        return plan

    # Only a task with no contract at all may use the old free-form planner.
    if plan.get("caller_may_use_freeform_fallback") and freeform_fallback:
        return freeform_fallback()

    return plan


__all__ = [
    "build_visual_runtime_state",
    "detect_visual_request",
    "resolve_student_visual",
]
