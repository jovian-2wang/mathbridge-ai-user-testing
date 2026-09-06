from __future__ import annotations

"""
Student runtime bridge for Visual Contract V1.1.

Responsibilities:
- pass runtime observations to the contract executor
- preserve Course Mode contract ownership
- in Free Mode, resolve fast/authoritative visuals first
- call the representation selector only when the fast stage is unresolved
- use the generic legacy SVG planner only as a final fallback
- never re-decide a visual that an earlier authoritative stage already resolved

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


VisualFallback = Callable[[], dict[str, Any]]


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
    fallback_visual_plan: Mapping[str, Any] | None = None,
) -> dict[str, Any] | None:
    """Run the Free Mode representation selector exactly once.

    This stage is reached only after approved/deterministic/fraction visual
    paths have reported that they are unresolved.  It therefore owns the first
    LLM-based representation decision for the turn.
    """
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
                fallback_visual_plan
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
    freeform_fallback: VisualFallback | None = None,
    legacy_svg_fallback: VisualFallback | None = None,
) -> dict[str, Any]:
    """Resolve one visual through a strictly one-way decision pipeline.

    Order:
    1. Course/task Visual Contract (authoritative)
    2. Free Mode fast/authoritative candidate
       - approved matched course visual
       - deterministic visual
       - structured fraction visual
    3. Free Mode representation selector + Visual Contract executor
    4. Legacy generic LLM SVG planner, only as last resort

    Once an earlier stage marks ``resolution_status='final'``, later stages are
    never allowed to re-decide the representation.
    """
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

    # 2) Fast/authoritative Free Mode stage.  This callback must not invoke the
    # generic SVG LLM.  It either returns FINAL or explicitly UNRESOLVED.
    fast_plan = freeform_fallback()

    if not isinstance(
        fast_plan,
        Mapping,
    ):
        fast_plan = {
            "needs_visual": False,
            "visual_type": "none",
            "visual_data": {},
            "reason": "Free Mode fast visual stage returned no plan.",
            "resolution_status": "unresolved",
        }

    resolution_status = str(
        fast_plan.get("resolution_status")
        or ""
    ).strip().lower()

    if resolution_status == "final":
        print(
            "[FREE_VISUAL_PIPELINE] fast_final",
            {
                "visual_type": fast_plan.get("visual_type"),
                "resolution_source": fast_plan.get("resolution_source"),
                "needs_visual": fast_plan.get("needs_visual"),
            },
            flush=True,
        )
        return dict(fast_plan)

    # A structured course task without a contract keeps the caller's existing
    # behavior.  Pure Free Mode is the only path that may use the selector.
    if task is not None:
        return dict(fast_plan)

    # 3) Nothing authoritative resolved the turn.  The selector gets ONE chance
    # to choose a structured mathematical representation; the shared Visual
    # Contract executor then tries registered renderers/constrained rendering.
    structured_plan = _free_mode_structured_plan(
        runtime_state=runtime_state,
        fallback_visual_plan=fast_plan,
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
        result = dict(structured_plan)
        result["resolution_status"] = "final"
        result["resolution_source"] = "free_mode_structured_selector"
        print(
            "[FREE_VISUAL_PIPELINE] structured_final",
            {
                "visual_type": result.get("visual_type"),
                "representation_type": result.get("representation_type"),
                "source_resolver": result.get("source_resolver"),
            },
            flush=True,
        )
        return result

    # Keep a failed structured contract around so that if the legacy fallback
    # also cannot produce a safe visual, we return the safer contract-owned
    # suppression/debug information rather than an opaque empty plan.
    structured_failure = (
        dict(structured_plan)
        if isinstance(structured_plan, Mapping)
        else None
    )

    # 4) LAST RESORT only: generic legacy SVG generation.  This is deliberately
    # after the selector, so we never generate/repair a full SVG merely to ask a
    # second LLM which representation should have been used.
    if legacy_svg_fallback:
        print(
            "[FREE_VISUAL_PIPELINE] legacy_svg_last_resort",
            flush=True,
        )
        legacy_plan = legacy_svg_fallback()
        if isinstance(legacy_plan, Mapping):
            result = dict(legacy_plan)
            result.setdefault("resolution_status", "final")
            result.setdefault("resolution_source", "legacy_svg_last_resort")
            return result

    if structured_failure is not None:
        structured_failure.setdefault("resolution_status", "final")
        structured_failure.setdefault(
            "resolution_source",
            "structured_selector_suppressed",
        )
        return structured_failure

    return dict(fast_plan)


__all__ = [
    "build_visual_runtime_state",
    "resolve_student_visual",
]
