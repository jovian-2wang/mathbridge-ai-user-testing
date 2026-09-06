from __future__ import annotations

"""
Student runtime bridge for Visual Contract V1.1.

Responsibilities:
- pass runtime observations to the contract executor
- preserve Course Mode contract ownership
- in Free Mode, delegate to the existing authoritative visual stack exactly once
  (course-match visual reuse -> deterministic visual -> fraction visual ->
  plan_visual fallback)
- do NOT re-run a second Free Mode representation-selection / rendering path
  after a concrete Free Mode visual decision has already been made

No curriculum IDs or task-specific representation decisions live here.
"""

from typing import Any, Callable, Mapping

from ai.approved_visual_runtime_v1_1 import (
    execute_visual_contract_v1_1,
)


def build_visual_runtime_state(
    *,
    user_text: str,
    problem_text: str,
    tutor_reply: str,
    language: str,
    support_level: int,
    turn_type: str,
    probe_count: int = 0,
    student_requests_visual: bool = False,
    visual_selection: Mapping[
        str,
        Any,
    ] | None = None,
) -> dict[str, Any]:
    """Build generic runtime observations for Visual Contract V1.1."""
    return {
        "events": {
            "student_requests_visual": bool(
                student_requests_visual
            ),
            "visual_support_requested": bool(
                student_requests_visual
            ),
        },
        "metrics": {
            "support_level": max(
                0,
                int(support_level),
            ),
            "probe_count": max(
                0,
                int(probe_count),
            ),
        },
        "turn": {
            "turn_type": str(
                turn_type
                or ""
            ),
        },
        "content": {
            "user_text": str(
                user_text
                or ""
            ),
            "problem_text": str(
                problem_text
                or ""
            ),
            "tutor_reply": str(
                tutor_reply
                or ""
            ),
            "language": str(
                language
                or ""
            ),
        },
        "visual_selection": dict(
            visual_selection
            or {}
        ),
    }


def resolve_student_visual(
    *,
    task: Mapping[str, Any] | None,
    runtime_state: Mapping[str, Any],
    freeform_fallback: Callable[
        [],
        dict[str, Any],
    ] | None = None,
) -> dict[str, Any]:
    # 1) Course/task contracts keep first ownership exactly as before.
    course_plan = (
        execute_visual_contract_v1_1(
            task=task,
            runtime_state=runtime_state,
        )
    )

    if course_plan.get(
        "visual_contract_attached"
    ):
        return course_plan

    if not (
        course_plan.get(
            "caller_may_use_freeform_fallback"
        )
        and freeform_fallback
    ):
        return course_plan

    # 2) Free Mode should still provide a visual whenever its existing visual
    # stack can produce one.  That stack already covers:
    #   - approved course-task reuse when an exact task match exists
    #   - deterministic visual templates
    #   - structured fraction visuals
    #   - plan_visual() as the general Free Mode visual fallback
    #
    # Do not send the same turn into a second representation-selector /
    # free-visual-contract / constrained-renderer path afterward.
    legacy_plan = (
        freeform_fallback()
    )

    if not isinstance(
        legacy_plan,
        Mapping,
    ):
        return course_plan

    return dict(
        legacy_plan
    )


__all__ = [
    "build_visual_runtime_state",
    "resolve_student_visual",
]
