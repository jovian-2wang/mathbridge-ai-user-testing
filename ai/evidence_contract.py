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


def _free_operation(prompt: str) -> tuple[str, str, str] | None:
    """Read the operation and both operands without conflating equal results."""
    number = r"[+-]?\d+(?:\.\d+)?"
    match = re.fullmatch(
        rf"\s*(?:(?:what is|calculate|evaluate|compute|cuánto es|计算|求)\s*)?"
        rf"({number})\s*(divided by|multiplied by|times|plus|minus|[+*/×÷−-])\s*({number})"
        r"(?:\s*(?:等于多少|是多少))?\s*[?？.。=]*\s*", prompt.lstrip("¿"), re.I)
    if not match:
        return None
    a, op, b = match.groups()
    op = op.casefold()
    symbol = ({"/": "÷", "divided by": "÷", "*": "×", "times": "×", "multiplied by": "×",
               "plus": "+", "minus": "−", "-": "−"}).get(op, op)
    return a, symbol, b


def _free_calculation(prompt: str) -> tuple[Fraction, str] | None:
    operation = _free_operation(prompt)
    if not operation:
        return None
    a, op, b = operation
    x, y = Fraction(a), Fraction(b)
    if op == "÷":
        return (x / y, f"{b} × □ = {a}") if y else None
    if op == "×":
        return x * y, f"□ ÷ {b} = {a}" if y else ""
    if op == "+":
        return x + y, f"□ − {b} = {a}"
    return x - y, f"□ + {b} = {a}"


def _numbered_free_parts(problem: str) -> list[str]:
    # Explicit ordered labels establish the number of required answers locally.
    markers = list(re.finditer(
        r"(?:^|\s)(?:[(（]([1-9]\d*|[a-z])[)）]|([1-9]\d*|[a-z])[.)](?=\s))\s*", problem, re.I))
    labels = [(m[1] or m[2]).lower() for m in markers]
    if len(labels) >= 2 and (labels == [str(i+1) for i in range(len(labels))]
                              or labels == [chr(97+i) for i in range(len(labels))]):
        parts = [problem[m.end():markers[i+1].start() if i+1 < len(markers) else None].strip()
                 for i, m in enumerate(markers)]
        if all(parts):
            return parts
    return []


def _free_part_prompts(problem: str, proposed) -> list[str]:
    if _free_calculation(problem):
        return [problem]
    if not isinstance(proposed, list) or not proposed:
        return []
    parts = []
    offset = 0
    for item in proposed:
        text = item.strip() if isinstance(item, str) else ""
        pos = problem.find(text, offset)
        if not text or pos < 0:
            return []
        parts.append(text)
        offset = pos + len(text)
    return parts


def _free_focus(value, count):
    if not isinstance(value, dict):
        return {}
    i = value.get("part")
    if type(i) is int and 1 <= i <= count and value.get("kind") in ("step", "part"):
        return {"part": i, "kind": value["kind"]}
    return {}


def _closed_numeric_value(expression):
    """Evaluate bounded, closed arithmetic exactly; unsupported notation abstains."""
    if '÷' in expression:
        # A written fraction is one operand of the elementary division sign.
        # Replacing ÷ with / first would turn a ÷ b/c into (a/b)/c.
        expression = re.sub(r'(?<![\w./])(\d+(?:\.\d+)?\s*/\s*\d+(?:\.\d+)?)(?![\w./])',
                            r'(\1)', expression)
    expression = expression.translate(str.maketrans({'×': '*', '÷': '/', '−': '-'})).strip()
    if not expression or len(expression) > 200:
        return None
    try:
        tree = ast.parse(expression, mode='eval')
        if sum(1 for _ in ast.walk(tree)) > 80:
            return None

        def value(node):
            if isinstance(node, ast.Constant) and type(node.value) in (int, float):
                return Fraction(ast.get_source_segment(expression, node))
            if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
                v = value(node.operand)
                return -v if isinstance(node.op, ast.USub) else v
            if isinstance(node, ast.BinOp):
                a, b = value(node.left), value(node.right)
                if isinstance(node.op, ast.Add):
                    return a + b
                if isinstance(node.op, ast.Sub):
                    return a - b
                if isinstance(node.op, ast.Mult):
                    return a * b
                if isinstance(node.op, ast.Div):
                    return a / b
            raise ValueError('Not closed arithmetic')

        return value(tree.body)
    except (SyntaxError, ValueError, TypeError, ZeroDivisionError, OverflowError, RecursionError):
        return None


def _numeric_equality_failure(quote):
    # Inspect maximal mathematical runs, never a convenient suffix of a
    # symbolic, percentage, approximate, or otherwise unsupported expression.
    for match in re.finditer(r'[\d.,\s()+*/×÷−=^%<>!≈~\-]+', quote):
        if ((match.start() and quote[match.start()-1].isalnum() and not match.group()[0].isspace()) or
                (match.end() < len(quote) and quote[match.end()].isalnum() and not match.group()[-1].isspace())):
            continue
        claim = match.group().strip().rstrip('.').strip()
        if '=' not in claim or claim.startswith(('+', '-', '−', '=', '/', '*', '×', '÷')):
            continue
        sides = claim.split('=')
        values = [_closed_numeric_value(side) for side in sides]
        if all(v is not None for v in values) and any(v != values[0] for v in values[1:]):
            return {'kind': 'numeric_equality', 'claim': claim}
    return None


_ANSWER_LABEL = re.compile(
    r"(?:[(（]([1-9]\d*|[a-z])[)）]|\b(?:part|parte)\s+([1-9]\d*|[a-z])\b|"
    r"第\s*([1-9]\d*)\s*问|(?<![\w.])([1-9]\d*|[a-z])[.)](?=\s))", re.I)
_ANSWER_INTRO = re.compile(
    r"(?:(?:my |the )?(?:final )?answers?(?: (?:are|is|to))?|"
    r"(?:mis? )?respuestas?(?: (?:son|es))?|(?:我的)?答案(?:是|为)?)?[\s:：]*", re.I)


def _labelled_submission(text, parts, report):
    """Read complete label/value pairs. A question or a worked example is not a submission."""
    text = text.strip()
    labels = list(_ANSWER_LABEL.finditer(text))
    if not labels or not _ANSWER_INTRO.fullmatch(text[:labels[0].start()]):
        return None
    updates = []
    model_updates = report.get("updates")
    for j, mark in enumerate(labels):
        label = next(v for v in mark.groups() if v).lower()
        if label.isdigit() and len(label) > len(str(len(parts))):
            return None
        i = int(label) if label.isdigit() else ord(label) - ord("a") + 1
        if not 1 <= i <= len(parts):
            return None
        value = text[mark.end():labels[j+1].start() if j+1 < len(labels) else None].strip()
        if j+1 < len(labels):
            value = re.sub(r"(?:\b(?:and|y)\b|和|及)\s*$", "", value, flags=re.I)
        value = value.strip(" \t\n,，;；").removesuffix(".").removesuffix("。").strip()
        value = re.sub(r"^(?:[:：=]\s*)", "", value).strip()
        if not value or "?" in value or "？" in value:
            return None
        # A typed value can stand alone for a locally calculable task. For other
        # rubrics take only a verdict grounded in this part's own answer text.
        if parts[i-1].get("literal_task") and _free_calculation(parts[i-1]["prompt"]) and _NUMBER_PATTERN.fullmatch(value):
            updates.append({"part": i, "quote": value})
        else:
            if report.get("action") not in ("answer", "revise") or not isinstance(model_updates, list):
                return None
            matches = [u for u in model_updates if isinstance(u, dict) and u.get("part") == i
                       and u.get("quote") == value]
            if len(matches) != 1:
                return None
            updates.append(matches[0])
    return updates


def free_attempt_state(problem, previous, report, student_text, *, opening=False, solved=False, step_validation=None,
                       solution_evidence=None):
    """Merge evidence from this submission only. Earlier replies remain immutable."""
    previous = previous if isinstance(previous, dict) and previous.get("problem") == problem else {}
    report = report if isinstance(report, dict) else {}
    evidence = [q for q in (solution_evidence or [])
                if isinstance(q, str) and q.strip() and q in student_text]
    parts = [dict(p) for p in previous.get("parts", [])]
    if not parts:
        explicit = _numbered_free_parts(problem)
        parts = [{"prompt": p, "status": "missing", "literal_task": p == problem or p in explicit or p.endswith(("?", "？"))}
                 for p in (explicit or _free_part_prompts(problem, report.get("parts")) or [problem])]
    count = len(parts)
    focus = _free_focus(previous.get("focus"), count)
    reported_focus = report.get("next_focus")
    next_focus = _free_focus(reported_focus, count)
    if next_focus:
        part = parts[next_focus["part"]-1]
        asked = reported_focus.get("asked_calculation")
        if part.get("literal_task") and isinstance(asked, str):
            operation = _free_operation(asked)
            if operation and operation == _free_operation(part["prompt"]):
                next_focus["kind"] = "part"
    state = {"problem": problem, "parts": parts, "focus": {}}
    action = report.get("action")
    bare = _NUMBER_PATTERN.fullmatch(student_text.strip())
    labelled = None if opening or bare else _labelled_submission(student_text, parts, report)
    if labelled:
        action = "answer"
    if opening or (not bare and action == "help"):
        state["focus"] = next_focus
        return state, "help"
    if bare and not focus and (solved or count != 1 or previous.get("last_question")):
        return state, "clarify"
    if bare and focus.get("kind") == "part" and action != "step":
        # The same-call understanding can identify a reply to the displayed
        # teaching question as an intermediate step. Its scoped judgment must
        # not be overwritten by an older, broader part-focus label.
        action = "answer"
    if not labelled and focus.get("kind") == "step" and bare:
        # A bare value answers the displayed teaching step. A non-bare final
        # submission already carries its scope in action + original part ID +
        # exact student quote below; a second optional anchor must not veto it.
        action = "step"
    if action == "step":
        i = focus.get("part")
        if not i:
            return state, "clarify"
        verdict = report.get("step_verdict")
        # The local scaffold checker reads one numeric value. Its verdict owns
        # a bare reply to that step, never a worked explanation or an explicit
        # submission to the original question. Resolve scope before verdict.
        if bare and isinstance(step_validation,dict) and step_validation.get('handled'):
            verdict = 'correct' if step_validation.get('correct') else 'incorrect'
        failure = next((f for q in evidence if (f := _numeric_equality_failure(q))), None)
        if failure:
            verdict = 'incorrect'
            state['validation_failure'] = failure
        elif verdict == 'correct':
            parts[i-1].pop('validation_failure', None)
        state["step_status"] = verdict if verdict in ("correct", "incorrect") else "uncertain"
        pending = parts[i-1]["status"] != "correct"
        state["focus"] = {"kind": "part", "part": i} if pending else {}
        return state, "step"
    if action not in ("answer", "revise") or not parts:
        return state, "clarify"
    updates = labelled or report.get("updates")
    if bare and (focus.get("kind") == "part" or count == 1):
        target = focus.get("part", 1)
        if parts[target-1].get("literal_task") and _free_calculation(parts[target-1]["prompt"]):
            updates = [{"part": target, "quote": student_text.strip()}]
    if not isinstance(updates, list) or not updates:
        return state, "clarify"
    changes = {}
    for update in updates:
        if not isinstance(update, dict):
            return state, "clarify"
        i = update.get("part")
        quote = update.get("quote")
        if (type(i) is not int or not 1 <= i <= count or i in changes or
                not isinstance(quote, str) or not quote.strip() or quote not in student_text):
            return state, "clarify"
        if bare and focus and i != focus["part"]:
            return state, "clarify"
        verdict = update.get("verdict")
        calc = _free_calculation(parts[i-1]["prompt"]) if parts[i-1].get("literal_task") else None
        if calc:
            value = quote.strip()
            if not _NUMBER_PATTERN.fullmatch(value):
                # For a numeric task an inferred/model verdict cannot substitute for a value.
                return state, "clarify"
            tokens = [m.group() for m in _NUMBER_PATTERN.finditer(student_text)
                      if not (student_text[:m.start()].endswith("(") and student_text[m.end():].startswith(")"))]
            if value not in tokens:
                return state, "clarify"
            number = _fraction(value)
            if number is None:
                return state, "clarify"
            verdict = "correct" if number == calc[0] else "incorrect"
        if verdict not in ("correct", "incorrect"):
            return state, "clarify"
        # A verdict is constrained by the student's attributed work. Extend a
        # short answer quote only when its ownership is unambiguous (one update).
        owned = [quote] + ([q for q in evidence if quote in q] if len(updates) == 1 else [])
        failure = next((f for q in owned if (f := _numeric_equality_failure(q))), None)
        changes[i] = {"quote": quote.strip(), "status": 'incorrect' if failure else verdict,
                      'validation_failure': failure}
    for i, change in changes.items():
        parts[i-1].update(change)
    pending = next((i for i,p in enumerate(parts, 1) if p["status"] != "correct"), None)
    state["focus"] = {"kind": "part", "part": pending} if pending else {}
    if pending:
        target = parts[pending-1]
        if target["status"] == "incorrect" and not (target.get("literal_task") and _free_calculation(target["prompt"])):
            state["focus"]["kind"] = "step"
    return state, "incomplete" if pending else "complete"


def free_retry_focus(state, outcome, report, student_text):
    """Keep same-turn teaching attached to the adjudicated part and step.

    A correct intermediate step advances the teaching focus, not the problem's
    completion state. An explicit request for help has no verdict to override.
    """
    if state.get('validation_failure') or any(p.get('validation_failure') for p in state['parts']):
        return {}
    focus = _free_focus(report.get("next_focus"), len(state["parts"]))
    if not report.get("retry_text") or not focus or focus["part"] != state["focus"].get("part"):
        return {}
    part = state["parts"][focus["part"] - 1]
    if outcome == "step" and report.get("action") in {"step", "help"}:
        # Help/uncertainty makes no correctness claim. A deterministic step
        # validator may supply the verdict while the same response teaches.
        claimed = report.get("step_verdict") if report.get("action") == "step" else None
        if claimed not in {"correct", "incorrect"} or state.get("step_status") == claimed:
            return focus
    if (outcome != "incomplete" or report.get("action") not in ("answer", "revise")
            or part["status"] != "incorrect" or (part.get("literal_task") and _free_calculation(part["prompt"]))):
        return {}
    for update in report.get("updates") or []:
        if (isinstance(update, dict) and update.get("part") == focus["part"]
                and update.get("verdict") == "incorrect" and update.get("quote") == part.get("quote")
                and part["quote"] in student_text):
            return focus
    return {}


def free_attempt_feedback(state, outcome, language, *, retry_text=""):
    """Generate both languages from identical statuses, keeping the next result open."""
    def pair(en, zh, es):
        if language == "English/Chinese":
            return "English: " + en + "\n\n中文: " + zh
        if language == "English/Spanish":
            return "English: " + en + "\n\nEspañol: " + es
        return en

    failure = state.get('validation_failure') or next(
        (p['validation_failure'] for p in state.get('parts', []) if p.get('validation_failure')), None)
    if failure:
        claim = failure['claim']
        return pair(
            f'The two sides of “{claim}” are not equal. Recalculate the expression and send the corrected equality.',
            f'“{claim}”的两边不相等。请重新计算，并写出修正后的等式。',
            f'Los dos lados de «{claim}» no son iguales. Vuelve a calcular y escribe la igualdad corregida.')

    if outcome == "skip":
        return pair("You can start a new question.", "你可以开始一道新题。", "Puedes empezar otra pregunta.")
    if outcome == "clarify":
        return pair("Which part are you answering or changing? Give the part and your answer.",
                    "你想回答或修改哪一问？请告诉我是哪一问，以及你的答案。",
                    "¿Qué parte quieres responder o cambiar? Indica la parte y tu respuesta.")
    if outcome == "step":
        if retry_text:
            return retry_text
        status = state["step_status"]
        en, zh, es = {
            "correct": ("That step is correct.", "这一步答对了。", "Ese paso es correcto."),
            "incorrect": ("Check that step again.", "请再检查刚才这一步。", "Revisa ese paso."),
            "uncertain": ("Let's connect that step to the original question.", "我们把这一步和原题联系起来。", "Relacionemos ese paso con la pregunta original."),
        }[status]
        i = state["focus"].get("part")
        if i:
            en += f" Now try the original question in part {i}."
            zh += f"现在试着回答原题的第 {i} 问。"
            es += f" Ahora intenta responder la parte {i} del problema original."
        return pair(en, zh, es)
    if outcome == "complete":
        return pair("Correct! You have finished the problem.", "答对了！这道题完成了。", "¡Correcto! Completaste el problema.")
    parts = state["parts"]
    correct = ", ".join(str(i) for i,p in enumerate(parts, 1) if p["status"] == "correct")
    i = state["focus"]["part"]
    p = parts[i-1]
    en = f"Correct so far: {correct}. " if correct else ""
    zh = f"已答对第 {correct} 问。" if correct else ""
    es = f"Partes correctas: {correct}. " if correct else ""
    if retry_text:
        progress = pair(en.strip(), zh.strip(), es.strip()) if correct else ""
        return (progress + "\n\n" + retry_text).strip()
    if p["status"] == "incorrect":
        en += f"Check your answer to part {i}."
        zh += f"请再检查第 {i} 问。"
        es += f"Revisa la parte {i}."
        calc = _free_calculation(p["prompt"]) if p.get("literal_task") else None
        if calc and calc[1]:
            check = calc[1]
            en += f" What value makes {check} true?"
            zh += f"什么数能使 {check} 成立？"
            es += f" ¿Qué número hace que se cumpla {check}?"
        else:
            quote = p.get("quote", "")
            en += f" What does “{quote}” represent in this problem? How does it relate to the quantity you need to find?"
            zh += f"你写的“{quote}”在这道题里表示什么？它和题目要求的量有什么关系？"
            es += f" ¿Qué representa «{quote}» en este problema? ¿Cómo se relaciona con la cantidad que necesitas hallar?"
    else:
        en += f"What is your answer to part {i}?"
        zh += f"第 {i} 问，你的答案是什么？"
        es += f"¿Cuál es tu respuesta a la parte {i}?"
    return pair(en, zh, es)
