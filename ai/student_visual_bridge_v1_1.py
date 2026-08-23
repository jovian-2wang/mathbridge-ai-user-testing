from __future__ import annotations

"""
Student runtime bridge for Visual Contract V1.1.

Responsibilities:
- pass runtime observations to the contract executor
- preserve Course Mode contract ownership
- in Free Mode, let the existing planner decide WHETHER a visual is useful
  during the compatibility rollout
- if a Free Mode visual is useful, let the new representation selector decide
  WHAT mathematical representation it should use
- adapt that decision into the SAME Visual Contract V1.1 runtime

No curriculum IDs or task-specific representation decisions live here.
"""

from typing import Any, Callable, Mapping

from ai.approved_visual_runtime_v1_1 import (
    execute_visual_contract_v1_1,
)
from ai.free_visual_contract_adapter import (
    build_free_visual_contract,
)
from ai.visual_representation_selector import (
    select_visual_representation,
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


def _free_mode_structured_plan(
    *,
    runtime_state: Mapping[str, Any],
    legacy_visual_plan: Mapping[str, Any],
) -> dict[str, Any] | None:
    content = (
        runtime_state.get("content")
        if isinstance(
            runtime_state.get(
                "content"
            ),
            Mapping,
        )
        else {}
    )

    problem_text = str(
        content.get("problem_text")
        or content.get("user_text")
        or ""
    ).strip()

    if not problem_text:
        return None

    selector_result = (
        select_visual_representation(
            problem_text=problem_text,
            student_message=str(
                content.get("user_text")
                or ""
            ),
            tutor_reply=str(
                content.get("tutor_reply")
                or ""
            ),
        )
    )

    print(
        "[VISUAL_REPRESENTATION]",
        {
            "recommended_representation": (
                selector_result.get(
                    "recommended_representation"
                )
            ),
            "renderer_name": (
                selector_result.get(
                    "renderer_name"
                )
            ),
            "renderer_available": (
                selector_result.get(
                    "renderer_available"
                )
            ),
            "confidence": (
                selector_result.get(
                    "confidence"
                )
            ),
            "reason": (
                selector_result.get(
                    "reason"
                )
            ),
        },
        flush=True,
    )

    transient_contract = (
        build_free_visual_contract(
            selector_result=(
                selector_result
            ),
            legacy_visual_plan=(
                legacy_visual_plan
            ),
        )
    )

    if not transient_contract:
        return None

    return execute_visual_contract_v1_1(
        task=None,
        runtime_state=runtime_state,
        transient_contract=(
            transient_contract
        ),
    )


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

    # 2) Compatibility timing gate.
    # The old free-form planner may decide WHETHER a visual is useful.
    # Its chosen visual type is NOT authoritative anymore.
    legacy_plan = (
        freeform_fallback()
    )

    if not isinstance(
        legacy_plan,
        Mapping,
    ):
        return course_plan

    if not legacy_plan.get(
        "needs_visual"
    ):
        return dict(
            legacy_plan
        )

    # 3) Only pure Free Mode gets representation semantics from the new
    # selector.  A structured course task without a contract keeps the old
    # fallback behavior until its curriculum visual contract is authored.
    if task is not None:
        return dict(
            legacy_plan
        )

    structured_plan = (
        _free_mode_structured_plan(
            runtime_state=(
                runtime_state
            ),
            legacy_visual_plan=(
                legacy_plan
            ),
        )
    )

    if (
        isinstance(
            structured_plan,
            Mapping,
        )
        and structured_plan.get(
            "needs_visual"
        )
    ):
        return dict(
            structured_plan
        )

    # 4) Safe rollout fallback:
    # if selector/adapter/renderer/quality gate cannot resolve a structured
    # free visual yet, keep the already-working old plan for this turn.
    return dict(
        legacy_plan
    )


__all__ = [
    "build_visual_runtime_state",
    "resolve_student_visual",
]
