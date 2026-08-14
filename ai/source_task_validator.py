"""Validate source-task evidence using only its database validation contract.

There are no task IDs, grade labels, names, colours, quantities, or lesson
rules in this module. Every active source task owns a reviewed
``rule_spec.validation_contract``. The contract is interpreted by the shared
grade-agnostic evidence engine.
"""

from __future__ import annotations

from typing import Any

from ai.evidence_contract import evaluate_validation_contract, strip_student_wrapper


def _rule_spec(source_task: dict[str, Any]) -> dict[str, Any]:
    for rule in source_task.get("evidence_rules") or []:
        if isinstance(rule, dict) and isinstance(rule.get("rule_spec"), dict):
            return rule["rule_spec"]
    return {}


def _base_result() -> dict[str, Any]:
    return {
        "handled": False,
        "is_answer_attempt": False,
        "evidence_is_correct": False,
        "task_complete": False,
        "answer_status": "not_an_answer_attempt",
        "feedback": "",
        "matched_relationship_ids": [],
        "explanation_quality": "not_yet_validated",
        "misconception": None,
    }


def evaluate_source_task_answer(
    *, source_task: dict[str, Any], latest_student_message: str
) -> dict[str, Any]:
    """Evaluate a response only when its selected task declares a contract."""
    result = _base_result()
    rule_spec = _rule_spec(source_task)
    validator = rule_spec.get("validation_contract")
    if not isinstance(validator, dict):
        return result

    # Some rich source tasks ask for teacher review rather than an automatic
    # correctness claim. That behaviour is declared in the record itself.
    if validator.get("mode") == "teacher_evidence_review":
        text = strip_student_wrapper(latest_student_message)
        if not text:
            return result
        result.update({
            "handled": True,
            "is_answer_attempt": True,
            "answer_status": "submitted_for_evidence_review",
            "feedback": str(
                validator.get("feedback")
                or "Your response has been saved as evidence for teacher review."
            ),
            "explanation_quality": "submitted_for_teacher_evidence_review",
        })
        return result

    checked = evaluate_validation_contract(
        contract=validator,
        response=latest_student_message,
        parameters=source_task.get("task_parameters") or {},
        misconception_signals=[
            item for item in source_task.get("misconceptions") or [] if isinstance(item, dict)
        ],
    )
    if not checked.get("handled"):
        return result
    result.update({
        "handled": True,
        "is_answer_attempt": True,
        "evidence_is_correct": bool(checked.get("evidence_is_correct")),
        "task_complete": bool(checked.get("task_complete")),
        "answer_status": str(checked.get("answer_status") or "not_yet_validated"),
        "feedback": str(checked.get("feedback") or ""),
        "matched_relationship_ids": list(checked.get("matched_evidence_ids") or []),
        "explanation_quality": str(checked.get("explanation_quality") or "not_yet_validated"),
        "misconception": checked.get("misconception"),
    })
    return result


__all__ = ["evaluate_source_task_answer"]
