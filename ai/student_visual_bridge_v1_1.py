from __future__ import annotations

"""
Student runtime bridge for Visual Contract V1.1.

Responsibilities:
- pass runtime observations to the contract executor
- preserve Course Mode contract ownership and its robust renderer/repair path
- in Free Mode, run the existing visual stack exactly once
- stop immediately when that stack already produced a usable visual
- use the structured selector/contract renderer only as a robustness fallback
  when visual support is needed and the primary stack failed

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
    tutor_recommends_visual: bool = False,
    student_answer_attempt: bool = False,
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
            "tutor_recommends_visual": bool(
                tutor_recommends_visual
            ),
            "visual_support_requested": bool(
                student_requests_visual
                or tutor_recommends_visual
            ),
            "student_answer_attempt": bool(
                student_answer_attempt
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
            allow_exact_target_placement=bool(
                (runtime_state.get("events") or {}).get(
                    "student_answer_attempt",
                    False,
                )
            )
            if isinstance(runtime_state.get("events"), Mapping)
            else False,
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
    last_resort_fallback: Callable[
        [],
        dict[str, Any],
    ] | None = None,
) -> dict[str, Any]:
    # Course Mode / exact approved task keeps full Visual Contract ownership.
    # This preserves approved renderer -> constrained LLM renderer -> repair
    # robustness exactly as before.
    if task is not None:
        return execute_visual_contract_v1_1(
            task=task,
            runtime_state=runtime_state,
        )

    # Pure Free Mode: run the existing authoritative fallback stack ONCE.
    # student.py already handles approved exact-task reuse -> deterministic ->
    # fraction -> plan_visual + quality gate/repair.
    if not freeform_fallback:
        return {
            "needs_visual": False,
            "visual_type": "none",
            "visual_data": {},
            "reason": "No Free Mode visual fallback is available.",
            "reveals_answer": False,
            "generated_by": "Student Visual Bridge V1.1",
            "visual_contract_attached": False,
            "caller_may_use_freeform_fallback": False,
        }

    legacy_plan = freeform_fallback()

    if not isinstance(legacy_plan, Mapping):
        return {
            "needs_visual": False,
            "visual_type": "none",
            "visual_data": {},
            "reason": "Free Mode visual fallback returned no usable plan.",
            "reveals_answer": False,
            "generated_by": "Student Visual Bridge V1.1",
            "visual_contract_attached": False,
            "caller_may_use_freeform_fallback": False,
        }

    legacy_plan = dict(legacy_plan)

    # If the first visual pipeline already produced a usable visual, STOP.
    # This is the duplicate path we remove: do not run selector/renderer again
    # after course reuse, deterministic, fraction, or plan_visual succeeded.
    visual_type = str(legacy_plan.get("visual_type") or "").strip().lower()
    visual_data = legacy_plan.get("visual_data")
    has_concrete_visual = bool(
        legacy_plan.get("needs_visual")
        and (
            legacy_plan.get("visual_contract_attached")
            or visual_type not in {"", "none"}
            or (isinstance(visual_data, Mapping) and bool(visual_data))
        )
    )

    if has_concrete_visual:
        return legacy_plan

    # If the primary Free Mode stack produced no visual, use the robust
    # selector/contract fallback only when visual support is actually needed.
    # That need can come from either a direct learner request OR the existing
    # tutor's pedagogical recommendation. No additional intent/visual LLM is
    # introduced here.
    events = (
        runtime_state.get("events")
        if isinstance(runtime_state.get("events"), Mapping)
        else {}
    )
    visual_support_needed = bool(
        events.get("student_requests_visual")
        or events.get("tutor_recommends_visual")
        or events.get("visual_support_requested")
    )

    if not visual_support_needed:
        return legacy_plan

    # Robustness fallback only: visual support is needed but the primary Free
    # Mode stack produced none. Only in that failure case do we use selector ->
    # Visual Contract -> approved/constrained renderer + repair.
    # This preserves the quality-gated fallback without duplicating successful
    # visual generation on normal turns.
    structured_plan = _free_mode_structured_plan(
        runtime_state=runtime_state,
        legacy_visual_plan=legacy_plan,
    )

    if isinstance(structured_plan, Mapping):
        structured_plan = dict(structured_plan)
        if (
            structured_plan.get("visual_contract_attached")
            or structured_plan.get("needs_visual")
        ):
            return structured_plan

    if last_resort_fallback:
        last_plan = last_resort_fallback()
        if isinstance(last_plan, Mapping):
            return dict(last_plan)

    return legacy_plan


__all__ = [
    "build_visual_runtime_state",
    "resolve_student_visual",
]
