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
from ai.visual_disclosure_gate_v1 import inspect_rendered_visual
from ai.visual_renderer_registry_v1_1 import render_registered
from ai.visual_quality_gate_v1_1 import evaluate_visual_quality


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


def _generic_reasoning_frame_plan() -> dict[str, Any]:
    params = {
        "title": "Your Turn",
        "student_action": "Show your next step.",
        "slot_labels": ["First step", "Next step", "Your conclusion"],
    }
    svg = render_registered("reasoning_frame", params)
    contract = {
        "representation": {"renderer": "reasoning_frame", "parameters": params},
        "quality_gate": {
            "enabled": True,
            "checks": ["safe_svg", "valid_viewbox", "text_bounds"],
            "max_text_nodes": 12,
        },
    }
    quality = evaluate_visual_quality(svg, contract)
    return {
        "needs_visual": bool(svg and quality.passed),
        "visual_type": "llm_svg" if svg and quality.passed else "none",
        "visual_data": {"svg": svg, "caption": "Work through the next step."} if svg and quality.passed else {},
        "visual_id": "FREE.REASONING_FRAME",
        "representation_type": "reasoning_frame",
        "generated_by": "Free Mode Safe Scaffold",
        "visual_contract_attached": True,
        "quality_gate": quality.to_dict(),
        "disclosure_gate": {
            "passed": bool(svg and quality.passed),
            "fallback_used": "generic_reasoning_frame",
        },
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
        return _generic_reasoning_frame_plan()

    curriculum_constraints = str(
        content.get("curriculum_visual_constraints") or ""
    ).strip()
    previous_representation = str(
        (runtime_state.get("visual_selection") or {}).get(
            "previous_visual_representation"
        ) or ""
    ).strip()
    supplied_disclosure = (
        (runtime_state.get("visual_selection") or {}).get("disclosure_policy")
        if isinstance(runtime_state.get("visual_selection"), Mapping)
        else None
    )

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
            curriculum_constraints=curriculum_constraints,
            avoid_representation=previous_representation,
            disclosure_policy=supplied_disclosure,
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
        return _generic_reasoning_frame_plan()

    plan = execute_visual_contract_v1_1(
        task=None,
        runtime_state=runtime_state,
        transient_contract=(
            transient_contract
        ),
    )

    contract = plan.get("contract") if isinstance(plan, Mapping) else {}
    contract = contract if isinstance(contract, Mapping) else {}
    metadata = contract.get("metadata") if isinstance(contract.get("metadata"), Mapping) else {}
    disclosure = metadata.get("disclosure_guard") if isinstance(metadata.get("disclosure_guard"), Mapping) else {}
    rep = contract.get("representation") if isinstance(contract.get("representation"), Mapping) else {}
    audit_candidate = {
        "renderer_name": str(rep.get("renderer") or ""),
        "reveals_relations": list(disclosure.get("visible_relations") or []),
        "disclosure_policy": {
            "answer_status": disclosure.get("answer_status") or "withheld",
            "protected_relations": list(disclosure.get("protected_relations") or []),
        },
        "candidate_source": disclosure.get("candidate_source"),
    }
    audit = inspect_rendered_visual(plan, audit_candidate)
    plan["disclosure_gate"] = audit
    print("[VISUAL_DISCLOSURE_GATE]", audit, flush=True)
    if audit.get("passed"):
        return plan

    # A failed diagram is replaced with a generic blank work frame. This is
    # deterministic, uses the already inferred student action, and does not
    # call the LLM a second time.
    fallback_plan = _generic_reasoning_frame_plan()
    fallback_plan["disclosure_gate"]["trigger"] = audit
    return fallback_plan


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
    visual_selection = (
        runtime_state.get("visual_selection")
        if isinstance(runtime_state.get("visual_selection"), Mapping)
        else {}
    )
    force_new_visual = bool(
        visual_support_needed
        and visual_selection.get("force_new_visual")
    )

    # Redraw requests go straight to a fresh representation choice; do not
    # call the legacy deterministic route first or accept its old-style plan.
    if force_new_visual:
        structured_plan = _free_mode_structured_plan(
            runtime_state=runtime_state,
            legacy_visual_plan={},
        )
        # A contract can be attached even when it produced no displayable
        # image (for example, when the constrained renderer times out or the
        # quality gate rejects its SVG). Only a successful visual should stop
        # the redraw path; otherwise try the bounded last-resort renderer.
        if (
            isinstance(structured_plan, Mapping)
            and structured_plan.get("needs_visual")
        ):
            return dict(structured_plan)

        if last_resort_fallback:
            last_plan = last_resort_fallback()
            if isinstance(last_plan, Mapping) and last_plan.get("needs_visual"):
                return dict(last_plan)

        return {
            "needs_visual": False,
            "visual_type": "none",
            "visual_data": {},
            "reason": "A fresh Free Mode visual was requested, but no safe new visual passed validation.",
            "reveals_answer": False,
            "generated_by": "Free Mode Visual Router",
            "visual_contract_attached": False,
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

    # If the first visual pipeline already produced a usable visual, stop here
    # to avoid duplicate selector/renderer calls on normal Free Mode turns.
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
