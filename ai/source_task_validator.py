"""Validate source-task evidence using only its database validation contract.

There are no task IDs, grade labels, names, colours, quantities, lesson rules,
or misconception mappings in this module. Every active source task owns
reviewed evidence/misconception records. This validator only forwards explicit
machine-readable diagnostic tags already authored in those records.

That means:
    wrong answer != misconception
    explicit authored error-pattern match -> diagnostic tag
    diagnostic tag -> adaptive evidence / confirmation rule
"""

from __future__ import annotations

from typing import Any

from ai.evidence_contract import evaluate_validation_contract, strip_student_wrapper


_DIAGNOSTIC_TAG_KEYS = (
    "diagnostic_tag",
    "diagnostic_tags",
    "error_pattern_key",
    "error_pattern_keys",
    "misconception_key",
)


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
        "diagnostic_tag": "",
        "diagnostic_tags": [],
        "error_pattern_key": "",
    }


def _as_tags(value: Any) -> list[str]:
    if isinstance(value, str):
        value = value.strip()
        return [value] if value else []
    if isinstance(value, (list, tuple, set)):
        out: list[str] = []
        for item in value:
            out.extend(_as_tags(item))
        return out
    return []


def _explicit_tags(record: Any) -> list[str]:
    """Read explicit machine-readable tags; never infer them from prose."""
    if not isinstance(record, dict):
        return []

    tags: list[str] = []
    for key in _DIAGNOSTIC_TAG_KEYS:
        tags.extend(_as_tags(record.get(key)))

    # Support records that keep reviewed fields inside payload/rule_spec.
    for nested_key in ("payload", "rule_spec", "metadata"):
        nested = record.get(nested_key)
        if isinstance(nested, dict):
            for key in _DIAGNOSTIC_TAG_KEYS:
                tags.extend(_as_tags(nested.get(key)))

    seen: set[str] = set()
    clean: list[str] = []
    for tag in tags:
        key = tag.casefold()
        if key and key not in seen:
            seen.add(key)
            clean.append(tag)
    return clean


def _matching_misconception_record(
    source_task: dict[str, Any],
    checked_misconception: Any,
) -> dict[str, Any]:
    """Find the authored source-task misconception record when an ID is known."""
    if not isinstance(checked_misconception, dict):
        return {}

    target_id = str(
        checked_misconception.get("misconception_id")
        or checked_misconception.get("id")
        or ""
    ).strip()
    if not target_id:
        return {}

    for item in source_task.get("misconceptions") or []:
        if not isinstance(item, dict):
            continue
        item_id = str(
            item.get("misconception_id")
            or item.get("id")
            or ""
        ).strip()
        if item_id == target_id:
            return item
    return {}


def _diagnostic_tags(
    *,
    source_task: dict[str, Any],
    checked_misconception: Any,
) -> list[str]:
    """Forward only explicit tags from checked/authored misconception records."""
    tags = _explicit_tags(checked_misconception)

    authored = _matching_misconception_record(
        source_task,
        checked_misconception,
    )
    tags.extend(_explicit_tags(authored))

    seen: set[str] = set()
    result: list[str] = []
    for tag in tags:
        key = tag.casefold()
        if key and key not in seen:
            seen.add(key)
            result.append(tag)
    return result


def evaluate_source_task_answer(
    *, source_task: dict[str, Any], latest_student_message: str
) -> dict[str, Any]:
    """Evaluate a response only when its selected task declares a contract."""
    result = _base_result()
    rule_spec = _rule_spec(source_task)
    validator = rule_spec.get("validation_contract")
    if not isinstance(validator, dict):
        return result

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
            item
            for item in source_task.get("misconceptions") or []
            if isinstance(item, dict)
        ],
    )
    if not checked.get("handled"):
        return result

    checked_misconception = checked.get("misconception")
    diagnostic_tags = _diagnostic_tags(
        source_task=source_task,
        checked_misconception=checked_misconception,
    )

    result.update({
        "handled": True,
        "is_answer_attempt": True,
        "evidence_is_correct": bool(checked.get("evidence_is_correct")),
        "task_complete": bool(checked.get("task_complete")),
        "answer_status": str(
            checked.get("answer_status") or "not_yet_validated"
        ),
        "feedback": str(checked.get("feedback") or ""),
        "matched_relationship_ids": list(
            checked.get("matched_evidence_ids") or []
        ),
        "explanation_quality": str(
            checked.get("explanation_quality") or "not_yet_validated"
        ),
        "misconception": checked_misconception,
        "diagnostic_tag": diagnostic_tags[0] if diagnostic_tags else "",
        "diagnostic_tags": diagnostic_tags,
        "error_pattern_key": diagnostic_tags[0] if diagnostic_tags else "",
    })
    return result


__all__ = ["evaluate_source_task_answer"]
