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

from ai.visuals.approved_visual_runtime_v1_1 import execute_visual_contract_v1_1
from ai.visuals.free_visual_contract_adapter import build_free_visual_contract
from ai.visuals.visual_representation_selector import select_visual_representation
from ai.visuals.visual_disclosure_gate_v1 import inspect_rendered_visual
from ai.visuals.visual_contract_v1_1 import task_visual_contracts


def course_tutor_svg_allowed(task: Mapping[str, Any] | None) -> bool:
    """A course without an authored visual may use the existing Tutor SVG flow."""
    return bool(task is not None and not task_visual_contracts(task))


def reusable_course_visual(task, latest, history):
    """Restore an approved course image, never render history metadata alone."""
    contracts = task_visual_contracts(task)
    if not contracts:
        return {}
    index = latest.get('history_index')
    if isinstance(index, bool) or not isinstance(index, int) or not 0 <= index < len(history):
        return {}
    message = history[index]
    allowed = {c.get('visual_id') for c in contracts}
    data = message.get('visual_data') or {}
    if (message.get('visual_id') not in allowed or not data
            or (message.get('visual_type') == 'llm_svg' and not data.get('svg'))):
        return {}
    keys = ('needs_visual', 'visual_type', 'visual_data', 'visual_id',
            'representation_type', 'template', 'quality_gate', 'source_resolver',
            'generated_by', 'reason', 'measurement')
    return {**{k: message[k] for k in keys if k in message},
            'visual_contract_attached': True}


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
        return {
            "needs_visual": False,
            "visual_type": "none",
            "visual_data": {},
            "reason": "No active math problem is available to draw.",
            "reveals_answer": False,
            "generated_by": "Free Mode Visual Router",
            "visual_contract_attached": False,
        }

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
        return {
            "needs_visual": False,
            "visual_type": "none",
            "visual_data": {},
            "reason": "No valid Free Mode visual contract was available.",
            "reveals_answer": False,
            "generated_by": "Free Mode Visual Router",
            "visual_contract_attached": False,
        }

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

    # Do not turn a malformed/uninspectable contract output into an unrelated
    # generic frame. Let resolve_student_visual try its bounded fallback stack.
    return {
        "needs_visual": False,
        "visual_type": "none",
        "visual_data": {},
        "reason": "The structured Free Mode visual failed SVG/disclosure validation.",
        "reveals_answer": False,
        "generated_by": "Free Mode Visual Router",
        "visual_contract_attached": False,
        "quality_gate": plan.get("quality_gate", {}),
        "source_resolver": plan.get("source_resolver"),
        "disclosure_gate": audit,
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

    # A concept question by itself must not create a blank visual scaffold.
    # Tutor recommendation or an explicit learner request is the visual gate.
    if not visual_support_needed:
        return {
            "needs_visual": False,
            "visual_type": "none",
            "visual_data": {},
            "reason": "No visual was requested or recommended for this turn.",
            "reveals_answer": False,
            "generated_by": "Student Visual Bridge V1.1",
            "visual_contract_attached": False,
        }

    # On a redraw, first build a fresh deterministic visual. If it already
    # uses a different concrete representation from the previous diagram,
    # return it directly and avoid an unnecessary selector LLM call.
    if force_new_visual:
        deterministic_plan = freeform_fallback()
        deterministic_representation = str(
            deterministic_plan.get("representation_type")
            or deterministic_plan.get("template")
            or ""
        ).strip().casefold() if isinstance(deterministic_plan, Mapping) else ""
        visual_selection = (
            runtime_state.get("visual_selection")
            if isinstance(runtime_state.get("visual_selection"), Mapping)
            else {}
        )
        previous_representation = str(
            visual_selection.get("previous_visual_representation") or ""
        ).strip().casefold()
        deterministic_has_specific_svg = bool(
            isinstance(deterministic_plan, Mapping)
            and deterministic_plan.get("needs_visual")
            and isinstance(deterministic_plan.get("visual_data"), Mapping)
            and deterministic_plan.get("visual_data", {}).get("svg")
            and deterministic_representation
            and deterministic_representation != "reasoning_frame"
        )
        if (
            deterministic_has_specific_svg
            and (
                not previous_representation
                or deterministic_representation != previous_representation
            )
        ):
            result = dict(deterministic_plan)
            result["generated_by"] = (
                str(result.get("generated_by") or "Deterministic Visual Templates")
                + " (fresh representation)"
            )
            result["specific_visual_recovery"] = True
            return result

        structured_plan = _free_mode_structured_plan(
            runtime_state=runtime_state,
            legacy_visual_plan=(
                deterministic_plan
                if isinstance(deterministic_plan, Mapping)
                else {}
            ),
        )
        structured_representation = str(
            structured_plan.get("representation_type")
            or structured_plan.get("template")
            or ""
        ).strip().casefold() if isinstance(structured_plan, Mapping) else ""
        if (
            deterministic_has_specific_svg
            and structured_representation == "reasoning_frame"
            and (
                not previous_representation
                or deterministic_representation != previous_representation
            )
        ):
            # A generic frame is technically an SVG, but it is not a valid
            # replacement for a concrete diagram already derived from this
            # problem. Keep the specific current-turn diagram and let the
            # caller run the usual disclosure audit.
            result = dict(deterministic_plan)
            result["generated_by"] = (
                str(result.get("generated_by") or "Deterministic Visual Templates")
                + " (specific-visual recovery)"
            )
            result["specific_visual_recovery"] = True
            return result
        # A validated contract visual stops the redraw path. If both the
        # selector and registered renderer fail, do not make another LLM call.
        structured_is_new_representation = bool(
            not previous_representation
            or (
                structured_representation
                and structured_representation != previous_representation
            )
        )
        if (
            isinstance(structured_plan, Mapping)
            and structured_plan.get("needs_visual")
            and structured_plan.get("visual_data")
            and structured_representation != "reasoning_frame"
            and structured_is_new_representation
        ):
            return dict(structured_plan)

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

    return legacy_plan


__all__ = [
    "reusable_course_visual",
    "course_tutor_svg_allowed",
    "build_visual_runtime_state",
    "resolve_student_visual",
]
