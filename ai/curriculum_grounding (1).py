"""Database-owned instructional workflow for a curriculum task.

This module is deliberately *not* a course router.  It executes the reviewed
workflow attached to a micro-skill in Supabase.  The same state machine is
therefore used for a Grade 4 fraction task, a Grade 5 decimal task, or a Grade
6 ratio task without adding a lesson/grade branch in Python.

The workflow answers a different question than the answer validator: after a
turn, what is the next evidence-producing instructional step?  Its transition
rules, available vocabulary checks, representations, and hint level are all
data records.  The model may phrase a support message, but cannot change a
workflow transition or mastery outcome.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Iterable


_DEFAULT_STATE = {
    "workflow_id": "",
    "current_step_id": "",
    "completed_step_ids": [],
    "hint_level": 0,
    "vocabulary_status": "not_checked",
    "vocabulary_ids": [],
    "possible_misconception_id": "",
    "confirmed_misconception_id": "",
    "math_performance": "not_yet_classified",
    "last_outcome": "",
    "gap_summary": {},
    "action_hypotheses": {},
    "targeted_confirmation_probe": {},
    "support_used_in_attempt": False,
    "prerequisite_evidence": [],
}


def _text(value: Any) -> str:
    return str(value or "").strip()


def _steps(workflow: dict[str, Any] | None) -> list[dict[str, Any]]:
    raw = (workflow or {}).get("steps") if isinstance(workflow, dict) else []
    rows = [dict(item) for item in raw or [] if isinstance(item, dict) and _text(item.get("step_id"))]
    return sorted(rows, key=lambda item: (int(item.get("sequence") or 0), _text(item.get("step_id"))))


def workflow_is_usable(workflow: dict[str, Any] | None) -> bool:
    return bool(isinstance(workflow, dict) and _text(workflow.get("workflow_id")) and _steps(workflow))


def initial_learning_state(workflow: dict[str, Any] | None) -> dict[str, Any]:
    """Start at the first reviewed step; never invent an instructional stage."""
    state = deepcopy(_DEFAULT_STATE)
    if not workflow_is_usable(workflow):
        return state
    steps = _steps(workflow)
    state.update({
        "workflow_id": _text(workflow.get("workflow_id")),
        "current_step_id": _text(steps[0].get("step_id")),
    })
    return state


def normalise_learning_state(
    state: dict[str, Any] | None, workflow: dict[str, Any] | None
) -> dict[str, Any]:
    """Keep session state compatible with a reviewed workflow revision."""
    result = deepcopy(_DEFAULT_STATE)
    if isinstance(state, dict):
        result.update({key: deepcopy(value) for key, value in state.items() if key in result})
    if not workflow_is_usable(workflow):
        return result
    steps = _steps(workflow)
    valid_ids = {_text(item.get("step_id")) for item in steps}
    workflow_id = _text(workflow.get("workflow_id"))
    if result["workflow_id"] != workflow_id or result["current_step_id"] not in valid_ids:
        return initial_learning_state(workflow)
    result["completed_step_ids"] = [
        value for value in result.get("completed_step_ids") or [] if _text(value) in valid_ids
    ]
    result["hint_level"] = min(max(int(result.get("hint_level") or 0), 0), 5)
    return result


def current_step(
    workflow: dict[str, Any] | None, state: dict[str, Any] | None
) -> dict[str, Any]:
    current_id = _text((state or {}).get("current_step_id"))
    return next((step for step in _steps(workflow) if _text(step.get("step_id")) == current_id), {})


def current_step_kind(workflow: dict[str, Any] | None, state: dict[str, Any] | None) -> str:
    return _text(current_step(workflow, state).get("step_kind"))


def _transition_target(step: dict[str, Any], outcomes: Iterable[str]) -> str:
    wanted = {_text(value) for value in outcomes if _text(value)}
    transitions = step.get("transitions") if isinstance(step.get("transitions"), list) else []
    for transition in transitions:
        if not isinstance(transition, dict):
            continue
        trigger = _text(transition.get("when"))
        target = _text(transition.get("next_step_id"))
        if trigger in wanted and target:
            return target
    return ""


def apply_workflow_outcome(
    *, workflow: dict[str, Any] | None, state: dict[str, Any] | None, outcome: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Advance only through a reviewed transition rule.

    Returns the next state and a small audit record.  When no matching rule is
    present the learner remains on the same step rather than being routed to a
    generic/LLM-authored stage.
    """
    next_state = normalise_learning_state(state, workflow)
    step = current_step(workflow, next_state)
    audit = {
        "outcome": _text(outcome),
        "from_step_id": _text(step.get("step_id")),
        "to_step_id": _text(step.get("step_id")),
        "transitioned": False,
    }
    if not step or not _text(outcome):
        return next_state, audit
    target_id = _transition_target(step, [outcome])
    valid_ids = {_text(item.get("step_id")) for item in _steps(workflow)}
    if next_state.get("gap_summary") and target_id:
        target = next((item for item in _steps(workflow) if item.get("step_id") == target_id), {})
        if target.get("step_kind") == "prerequisite":
            from ai.course_action_evidence import prerequisite_probe_allowed
            if not prerequisite_probe_allowed(next_state, str(target.get("grade") or "")):
                audit["blocked_reason"] = "prerequisite_evidence_sequence_required"
                return next_state, audit
    if target_id and target_id in valid_ids:
        previous_id = _text(step.get("step_id"))
        completed = list(next_state.get("completed_step_ids") or [])
        if previous_id and previous_id not in completed:
            completed.append(previous_id)
        next_state["completed_step_ids"] = completed
        next_state["current_step_id"] = target_id
        audit.update({"to_step_id": target_id, "transitioned": target_id != previous_id})
    next_state["last_outcome"] = _text(outcome)
    next_step = current_step(workflow, next_state)
    if audit["transitioned"] and bool(next_step.get("counts_as_procedural_hint")):
        next_state["hint_level"] = min(int(next_state.get("hint_level") or 0) + 1, 5)
    return next_state, audit


def set_vocabulary_state(
    state: dict[str, Any] | None, *, status: str, vocabulary_ids: Iterable[str] = (),
    math_performance: str | None = None,
) -> dict[str, Any]:
    next_state = deepcopy(state if isinstance(state, dict) else _DEFAULT_STATE)
    next_state["vocabulary_status"] = _text(status) or "not_checked"
    next_state["vocabulary_ids"] = [
        _text(value) for value in vocabulary_ids if _text(value)
    ]
    if math_performance:
        next_state["math_performance"] = _text(math_performance)
    return next_state


def set_possible_misconception(
    state: dict[str, Any] | None, misconception_id: str | None
) -> dict[str, Any]:
    next_state = deepcopy(state if isinstance(state, dict) else _DEFAULT_STATE)
    next_state["possible_misconception_id"] = _text(misconception_id)
    return next_state


def set_confirmed_misconception(
    state: dict[str, Any] | None, misconception_id: str | None
) -> dict[str, Any]:
    next_state = deepcopy(state if isinstance(state, dict) else _DEFAULT_STATE)
    next_state["confirmed_misconception_id"] = _text(misconception_id)
    return next_state


def next_step_support(
    *, task: dict[str, Any], workflow: dict[str, Any] | None, state: dict[str, Any] | None
) -> dict[str, Any]:
    """Resolve the reviewed support text/visual selection for the current step.

    A workflow step may name an exact task hint, a task-linked visual role, or
    its own approved student prompt.  We return data only; callers may phrase
    it but must not introduce unapproved quantities or representations.
    """
    step = current_step(workflow, state)
    if not step:
        return {"available": False, "reason": "No approved workflow step is available."}
    hint_id = _text(step.get("hint_id"))
    level = step.get("hint_level")
    hint = next(
        (
            item for item in task.get("hints") or []
            if isinstance(item, dict)
            and ((hint_id and _text(item.get("hint_id")) == hint_id)
                 or (not hint_id and level is not None and int(item.get("level") or -1) == int(level)))
        ),
        {},
    )
    visual_role = _text(step.get("visual_role"))
    visual = next(
        (
            item for item in task.get("visuals") or []
            if isinstance(item, dict) and visual_role and _text(item.get("visual_role")) == visual_role
        ),
        {},
    )
    return {
        "available": True,
        "step": step,
        "student_prompt": _text(step.get("student_prompt")) or _text(hint.get("hint_text")),
        "hint": hint,
        "visual": visual,
    }


__all__ = [
    "apply_workflow_outcome", "current_step", "current_step_kind",
    "initial_learning_state", "next_step_support", "normalise_learning_state",
    "set_confirmed_misconception", "set_possible_misconception",
    "set_vocabulary_state", "workflow_is_usable",
]
