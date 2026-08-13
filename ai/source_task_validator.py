"""Deterministic validation for reviewed, database-backed source tasks.

The validator deliberately reads the rule stored with the selected task.  It
does not contain task IDs, answer constants, or color assumptions.  A task
without a supported ``validator`` specification is left for the normal tutor
flow instead of being guessed by an LLM.
"""

from __future__ import annotations

import re
from fractions import Fraction
from typing import Any


_RATIO_PATTERN = re.compile(
    r"(?<!\d)(?P<left>\d+)\s*(?::|to)\s*(?P<right>\d+)(?!\d)",
    flags=re.IGNORECASE,
)


def _student_message(text: str) -> str:
    """Remove the UI's tutor wrapper before validating an actual response."""
    raw = str(text or "").strip()
    marker = "student message:\n"
    index = raw.lower().rfind(marker)
    if index >= 0:
        return raw[index + len(marker):].strip()
    return raw


def _rule_spec(source_task: dict[str, Any]) -> dict[str, Any]:
    for rule in source_task.get("evidence_rules") or []:
        if isinstance(rule, dict) and isinstance(rule.get("rule_spec"), dict):
            return rule["rule_spec"]
    return {}


def _ratio_pairs(text: str) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    for match in _RATIO_PATTERN.finditer(text):
        left, right = int(match.group("left")), int(match.group("right"))
        if left > 0 and right > 0:
            pairs.append((left, right))
    return pairs


def _is_equivalent(candidate: tuple[int, int], expected: list[Any]) -> bool:
    if len(expected) != 2:
        return False
    try:
        return Fraction(candidate[0], candidate[1]) == Fraction(
            int(expected[0]), int(expected[1])
        )
    except (TypeError, ValueError, ZeroDivisionError):
        return False


def _relationship_label(relationship: dict[str, Any]) -> str:
    return str(
        relationship.get("student_label")
        or relationship.get("id")
        or "the requested comparison"
    )


def _has_required_words(text: str, required_words: list[Any]) -> bool:
    normalized = text.lower()
    return all(str(word).lower() in normalized for word in required_words)


def _feedback(
    validator: dict[str, Any], key: str, **values: str
) -> str:
    """Render teacher-authored validator feedback without task facts in code."""
    feedback = validator.get("feedback")
    template = feedback.get(key) if isinstance(feedback, dict) else ""
    if not isinstance(template, str) or not template.strip():
        return "Review the approved task information and try the next requested comparison."
    try:
        return template.format(**values)
    except (KeyError, ValueError):
        return "Review the approved task information and try the next requested comparison."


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
    }


def evaluate_source_task_answer(
    *, source_task: dict[str, Any], latest_student_message: str
) -> dict[str, Any]:
    """Evaluate a structured source-task response without using an LLM.

    A correct individual relationship is recorded as valid evidence but does
    not complete a multi-part task.  This is important for R1A and for future
    tasks with several required representations.
    """
    result = _base_result()
    rule_spec = _rule_spec(source_task)
    validator = rule_spec.get("validator")
    if not isinstance(validator, dict):
        return result
    if validator.get("validator_type") != "named_ratio_relationships":
        return result

    text = _student_message(latest_student_message)
    pairs = _ratio_pairs(text)
    if not pairs:
        return result

    relationships = [
        item for item in validator.get("relationships") or [] if isinstance(item, dict)
    ]
    if not relationships:
        return result

    matched: list[dict[str, Any]] = []
    unmatched: list[tuple[int, int]] = []
    for pair in pairs:
        matches = [
            relationship
            for relationship in relationships
            if _is_equivalent(pair, relationship.get("expected_ratio") or [])
        ]
        if matches:
            matched.extend(matches)
        else:
            unmatched.append(pair)

    result["handled"] = True
    result["is_answer_attempt"] = True
    result["matched_relationship_ids"] = [
        str(item.get("id")) for item in matched if item.get("id")
    ]

    if not matched:
        submitted = ", ".join(f"{left}:{right}" for left, right in unmatched)
        result.update(
            {
                "answer_status": "incorrect",
                "feedback": _feedback(
                    validator, "incorrect", submitted=submitted
                ),
                "explanation_quality": "ratio_does_not_match_a_stated_relationship",
            }
        )
        return result

    completion = validator.get("completion") or {}
    required_ids = {
        str(value)
        for value in completion.get("required_relationship_ids") or []
        if str(value).strip()
    }
    matched_ids = set(result["matched_relationship_ids"])
    labels_ok = (
        not completion.get("labels_required", False)
        or _has_required_words(text, completion.get("required_label_words") or [])
    )
    relationship_words_ok = (
        not completion.get("relationship_type_words_required", False)
        or _has_required_words(
            text, completion.get("required_relationship_type_words") or []
        )
    )
    task_complete = bool(required_ids) and required_ids.issubset(matched_ids)
    task_complete = task_complete and labels_ok and relationship_words_ok

    first_match = matched[0]
    first_pair = pairs[0]
    label = _relationship_label(first_match)
    result["evidence_is_correct"] = True

    if task_complete and not unmatched:
        result.update(
            {
                "task_complete": True,
                "answer_status": "complete_correct",
                "feedback": _feedback(validator, "complete"),
                "explanation_quality": "complete_labeled_relationship_explanation",
            }
        )
        return result

    equivalent_note = ""
    expected_ratio = first_match.get("expected_ratio") or []
    if len(expected_ratio) == 2 and list(first_pair) != list(expected_ratio):
        equivalent_note = _feedback(
            validator,
            "equivalent_note",
            submitted=f"{first_pair[0]}:{first_pair[1]}",
            expected=f"{expected_ratio[0]}:{expected_ratio[1]}",
        )

    missing = []
    if required_ids:
        missing = [
            _relationship_label(item)
            for item in relationships
            if str(item.get("id")) in required_ids
            and str(item.get("id")) not in matched_ids
        ]
    if not labels_ok:
        next_step = _feedback(validator, "missing_labels")
    elif missing:
        next_step = _feedback(
            validator, "missing_relationships", missing_labels="; ".join(missing)
        )
    elif not relationship_words_ok:
        next_step = _feedback(validator, "missing_relationship_types")
    else:
        next_step = _feedback(validator, "next_explanation")

    result.update(
        {
            "answer_status": "correct_partial",
            "feedback": _feedback(
                validator,
                "correct_partial",
                submitted=f"{first_pair[0]}:{first_pair[1]}",
                relationship_label=label,
                equivalent_note=equivalent_note,
                next_step=next_step,
            ),
            "explanation_quality": "valid_ratio_evidence_task_not_complete",
        }
    )
    return result


__all__ = ["evaluate_source_task_answer"]
