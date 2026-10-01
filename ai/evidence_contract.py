"""Generic, database-authored evidence contracts for MathBridge tasks.

This module is intentionally organised around *mathematical input forms*, not
grades, modules, lesson IDs, colours, or individual questions.  Curriculum
authors put an approved ``validation_contract`` on each task.  The same small
set of deterministic capabilities can then be used by Grade 4, 5, and 6
content without adding a Python branch for a new lesson.

The contract is also deliberately separate from conversation intent.  A child
asking whether an answer is correct is asking a question; that sentence must
not be silently recorded as a failed answer attempt.
"""

from __future__ import annotations

import ast
import re
from fractions import Fraction
from typing import Any


_RATIO_PATTERN = re.compile(
    r"(?<!\d)(?P<left>[-+]?\d+(?:\.\d+)?)\s*(?::|/|to)\s*"
    r"(?P<right>[-+]?\d+(?:\.\d+)?)(?!\d)",
    flags=re.IGNORECASE,
)
_NUMBER_PATTERN = re.compile(
    r"[-+]?\d+(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)?"
)
_EXPRESSION_NODES = (
    ast.Expression,
    ast.BinOp,
    ast.Add,
    ast.Sub,
    ast.Mult,
    ast.Div,
    ast.USub,
    ast.Name,
    ast.Load,
    ast.Constant,
)


def strip_student_wrapper(text: str) -> str:
    """Return the message itself when an older UI wrapper is present."""
    raw = str(text or "").strip()
    marker = "student message:\n"
    index = raw.casefold().rfind(marker)
    return raw[index + len(marker):].strip() if index >= 0 else raw


def is_question_like(text: str) -> bool:
    """Conservative no-network guard used if intent classification is unavailable.

    This detects punctuation and common interrogative endings without looking at
    the mathematical topic.  The LLM intent classifier is the primary route;
    this guard merely prevents an obvious question such as ``3:7 不对吗？`` from
    being recorded as a wrong answer when the model is temporarily unavailable.
    """
    message = strip_student_wrapper(text).strip()
    if not message:
        return False
    if message.startswith("¿") or message.endswith(("?", "？", "吗", "呢", "么")):
        return True
    first_word = re.split(r"[\s,;:!]+", message.casefold(), maxsplit=1)[0] if message else ""
    return first_word in {
        "why", "how", "what", "which", "is", "are", "does", "do", "can",
        "por", "porque", "porqué", "cómo", "como", "qué", "que",
        "cuál", "cual", "quién", "quien", "dónde", "donde", "cuándo", "cuando",
        "puedo", "puede", "podemos", "es", "son", "está", "esta", "hay",
    }


def _fraction(value: Any) -> Fraction | None:
    try:
        return Fraction(str(value).replace(" ", ""))
    except (TypeError, ValueError, ZeroDivisionError):
        return None


def _ratio_pairs(text: str) -> list[tuple[Fraction, Fraction]]:
    pairs: list[tuple[Fraction, Fraction]] = []
    for match in _RATIO_PATTERN.finditer(text):
        left, right = _fraction(match.group("left")), _fraction(match.group("right"))
        if left is not None and right not in {None, Fraction(0)}:
            pairs.append((left, right))
    return pairs


def _labeled_relationships(
    text: str, match: re.Match, relationships: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Bind a numeric pair to its local, authored ordered quantity label.

    Bare ratios retain the contract's existing numeric matching. An explicit
    label cannot be reassigned to another relationship just because its numbers
    match that other relationship. No curriculum vocabulary is built in.
    """
    boundaries = list(re.finditer(r"[;,\n]|\.(?!\d)", text))
    start = max((m.end() for m in boundaries if m.end() <= match.start()), default=0)
    end = min((m.start() for m in boundaries if m.start() >= match.end()), default=len(text))
    previous = list(_RATIO_PATTERN.finditer(text, start, match.start()))
    if previous:
        start = previous[-1].end()
    prefix = " ".join(text[start:match.start()].casefold().split())
    suffix = " ".join(text[match.end():end].casefold().split())
    for is_prefix, context in ((True, prefix), (False, suffix)):
        labeled = []
        for relationship in relationships:
            label = " ".join(str(relationship.get("student_label") or "").casefold().split())
            if label and re.search(r"(?<!\w)" + re.escape(label) + r"(?!\w)", context):
                labeled.append((context.rfind(label), relationship))
        if labeled:
            # The nearest preceding label owns this pair; for postfix labels
            # use the first label after the pair.
            target = (max if is_prefix else min)(position for position, _ in labeled)
            return [r for position, r in labeled if position == target]
        if re.search(r"[a-z][a-z ]*\s+(?:to|versus)\s+[a-z]", context):
            return []  # Explicit but undeclared quantity names/order.
    return relationships


def _number(text: str) -> Fraction | None:
    match = _NUMBER_PATTERN.search(str(text or "").replace("$", ""))
    return _fraction(match.group(0)) if match else None


def _resolve(value: Any, parameters: dict[str, Any]) -> Any:
    if isinstance(value, dict):
        if "parameter" in value:
            return parameters.get(str(value["parameter"]))
        if "expression" in value:
            expression = str(value["expression"])
            tree = ast.parse(expression, mode="eval")
            if not all(isinstance(node, _EXPRESSION_NODES) for node in ast.walk(tree)):
                raise ValueError("Unsupported approved expression")
            return eval(  # noqa: S307 - AST node allowlist above is the boundary.
                compile(tree, "<approved-validation-expression>", "eval"),
                {"__builtins__": {}},
                dict(parameters),
            )
        if "operation" in value:
            left = _fraction(_resolve(value.get("left"), parameters))
            right = _fraction(_resolve(value.get("right"), parameters))
            if left is None or right is None:
                raise ValueError("Approved formula could not resolve")
            operation = str(value.get("operation"))
            operations = {
                "add": left + right,
                "subtract": left - right,
                "multiply": left * right,
                "divide": left / right,
            }
            if operation not in operations:
                raise ValueError("Unsupported approved operation")
            return operations[operation]
    return value


def _feedback(contract: dict[str, Any], key: str, **values: str) -> str:
    messages = contract.get("feedback")
    template = messages.get(key) if isinstance(messages, dict) else ""
    if not isinstance(template, str) or not template.strip():
        return "Review the task information and explain your next step."
    try:
        return template.format(**values)
    except (KeyError, ValueError):
        return "Review the task information and explain your next step."


def _declared_misconception(
    *, submitted: str, parameters: dict[str, Any], signals: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """Use only the task's explicitly declared distractor/error mappings."""
    normalized = str(submitted).strip().casefold()
    for signal in signals:
        if not isinstance(signal, dict):
            continue
        candidate = signal.get("response_equals", signal.get("expected_response"))
        if candidate is not None and str(_resolve(candidate, parameters)).strip().casefold() == normalized:
            return signal
        option_id = signal.get("option_id")
        if option_id is not None and str(option_id).strip().casefold() == normalized:
            return signal
    return None


def _completion_met(
    contract: dict[str, Any], *, text: str, matched_ids: set[str]
) -> bool:
    completion = contract.get("completion") if isinstance(contract.get("completion"), dict) else {}
    required_ids = {str(item) for item in completion.get("required_evidence_ids") or [] if str(item).strip()}
    if required_ids and not required_ids.issubset(matched_ids):
        return False
    required_terms = [str(term).casefold() for term in completion.get("required_terms") or [] if str(term).strip()]
    if required_terms and not all(term in text.casefold() for term in required_terms):
        return False
    return bool(required_ids or completion.get("allow_single_response", True))


def _base_result() -> dict[str, Any]:
    return {
        "handled": False,
        "correct": False,
        "evidence_is_correct": False,
        "task_complete": False,
        "answer_status": "not_an_answer_attempt",
        "feedback": "",
        "matched_evidence_ids": [],
        "misconception": None,
        "explanation_quality": "not_yet_validated",
    }


def evaluate_validation_contract(
    *,
    contract: dict[str, Any] | None,
    response: str,
    parameters: dict[str, Any] | None = None,
    options: list[dict[str, Any]] | None = None,
    misconception_signals: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate one approved contract with no curriculum-specific code path.

    Supported contracts are deliberately few and reusable: ``choice`` with an
    option identifier, ``numeric`` with an exact value/formula, and
    ``ratio_pairs`` with one or more equivalent ordered relationships.  New
    curricula choose a contract in data; they never add a lesson ID here.
    """
    result = _base_result()
    contract = contract if isinstance(contract, dict) else {}
    parameters = parameters if isinstance(parameters, dict) else {}
    options = [item for item in options or [] if isinstance(item, dict)]
    signals = [item for item in misconception_signals or [] if isinstance(item, dict)]
    text = strip_student_wrapper(response)
    input_kind = str(contract.get("input_kind") or "")
    if not input_kind or not text:
        return result

    if input_kind == "choice":
        submitted = text.strip()
        choice_id = ""
        for option in options:
            if submitted.casefold() in {
                str(option.get("option_id") or "").casefold(),
                str(option.get("label") or "").casefold(),
            }:
                choice_id = str(option.get("option_id") or submitted)
                break
        if not choice_id:
            return result
        expected = str(_resolve((contract.get("expected") or {}).get("option_id"), parameters) or "")
        correct = bool(expected and choice_id == expected)
        result.update({
            "handled": True,
            "correct": correct,
            "evidence_is_correct": correct,
            "task_complete": correct,
            "answer_status": "complete_correct" if correct else "incorrect",
            "feedback": _feedback(contract, "complete" if correct else "incorrect", submitted=choice_id),
            "misconception": None if correct else _declared_misconception(submitted=choice_id, parameters=parameters, signals=signals),
            "explanation_quality": "deterministic_choice_validation",
        })
        return result

    if input_kind == "numeric":
        submitted = _number(text)
        if submitted is None:
            return result
        expected = _fraction(_resolve((contract.get("expected") or {}).get("value"), parameters))
        units = [str(item).casefold().replace("$", "dollars") for item in contract.get("accepted_units") or []]
        normalized = text.casefold().replace("$", "dollars")
        units_required = bool(contract.get("units_required"))
        unit_ok = not units_required or any(unit in normalized for unit in units)
        correct = expected is not None and submitted == expected and unit_ok
        result.update({
            "handled": True,
            "correct": bool(correct),
            "evidence_is_correct": bool(correct),
            "task_complete": bool(correct),
            "answer_status": "complete_correct" if correct else "incorrect",
            "feedback": _feedback(contract, "complete" if correct else "incorrect", submitted=str(submitted)),
            "misconception": None if correct else _declared_misconception(submitted=text, parameters=parameters, signals=signals),
            "explanation_quality": "deterministic_numeric_validation",
        })
        return result

    if input_kind != "ratio_pairs":
        return result

    pairs = _ratio_pairs(text)
    relationships = [item for item in contract.get("relationships") or [] if isinstance(item, dict)]
    if not pairs or not relationships:
        return result
    result["handled"] = True
    matched: list[dict[str, Any]] = []
    unmatched: list[tuple[Fraction, Fraction]] = []
    numeric_matches = [m for m in _RATIO_PATTERN.finditer(text)
                       if _fraction(m.group("left")) is not None
                       and _fraction(m.group("right")) not in {None, Fraction(0)}]
    for pair, numeric_match in zip(pairs, numeric_matches):
        pair_matches = []
        for relationship in _labeled_relationships(text, numeric_match, relationships):
            expected = relationship.get("expected") if isinstance(relationship.get("expected"), dict) else {}
            left = _fraction(_resolve(expected.get("left"), parameters))
            right = _fraction(_resolve(expected.get("right"), parameters))
            if left is not None and right not in {None, Fraction(0)} and pair[0] * right == pair[1] * left:
                pair_matches.append(relationship)
        if pair_matches:
            matched.extend(pair_matches)
        else:
            unmatched.append(pair)
    matched_ids = {str(item.get("evidence_id")) for item in matched if item.get("evidence_id")}
    result["matched_evidence_ids"] = sorted(matched_ids)
    if not matched or unmatched:
        submitted = ", ".join(f"{left}:{right}" for left, right in unmatched)
        result.update({
            "answer_status": "incorrect",
            "feedback": _feedback(contract, "incorrect", submitted=submitted),
            "misconception": _declared_misconception(submitted=submitted, parameters=parameters, signals=signals),
            "explanation_quality": "ratio_does_not_match_declared_relationship",
        })
        return result

    complete = _completion_met(contract, text=text, matched_ids=matched_ids) and not unmatched
    first_match = matched[0]
    first_pair = pairs[0]
    first_expected = first_match.get("expected") if isinstance(first_match.get("expected"), dict) else {}
    expected_left = _resolve(first_expected.get("left"), parameters)
    expected_right = _resolve(first_expected.get("right"), parameters)
    submitted = f"{first_pair[0]}:{first_pair[1]}"
    result.update({
        "correct": True,
        "evidence_is_correct": True,
        "task_complete": complete,
        "answer_status": "complete_correct" if complete else "correct_partial",
        "feedback": _feedback(
            contract,
            "complete" if complete else "correct_partial",
            submitted=submitted,
            relationship_label=str(first_match.get("student_label") or first_match.get("evidence_id") or "the requested relationship"),
            expected=f"{expected_left}:{expected_right}",
            equivalent_note="",
            next_step="",
        ),
        "explanation_quality": "complete_declared_relationship_evidence" if complete else "valid_relationship_evidence_task_not_complete",
    })
    return result


__all__ = [
    "evaluate_validation_contract",
    "is_question_like",
    "strip_student_wrapper",
]
