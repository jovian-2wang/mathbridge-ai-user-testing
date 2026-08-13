"""Database-backed runtime for approved original practice templates.

The textbook source-task graph and the original practice bank are two kinds of
curriculum records, but both are read from Supabase and are approval-gated.
This adapter deliberately does not read a local JSON question bank at runtime.
"""

from __future__ import annotations

import ast
import copy
import random
import re
from fractions import Fraction
from typing import Any

try:  # The production repository supplies this shared Supabase client.
    from ai.curriculum_repository import CurriculumRepositoryError, _client
except ModuleNotFoundError:  # Allows pure deterministic-validator tests in this package.
    class CurriculumRepositoryError(RuntimeError):
        pass

    def _client() -> Any:
        raise CurriculumRepositoryError("The shared curriculum repository is unavailable.")


_PRACTICE_PREFIX = "PRACTICE:"
_EXPRESSION_NODES = (
    ast.Expression, ast.BinOp, ast.Add, ast.Sub, ast.Mult, ast.Div,
    ast.USub, ast.Name, ast.Load, ast.Constant,
)


def is_practice_template_task(task: dict[str, Any] | None) -> bool:
    return bool(
        isinstance(task, dict)
        and str(task.get("task_kind") or "") == "practice_template"
        and str(task.get("question_template_id") or "")
    )


def _rows(response: Any) -> list[dict[str, Any]]:
    return [row for row in (getattr(response, "data", None) or []) if isinstance(row, dict)]


def _read_templates(micro_skill_id: str | None = None) -> list[dict[str, Any]]:
    """Read the released practice graph from its canonical tables.

    The previous implementation read two newly-created PostgREST *views*.
    The database could correctly contain the 16 released templates while an
    already-running API schema cache did not yet expose those views.  That
    made the Similar problem button see an empty graph.  These are the same
    approval gates, evaluated from the existing canonical tables, so there is
    still one database truth but no dependency on an extra REST-view refresh.
    """
    try:
        query = (
            _client()
            .table("curriculum_question_templates")
            .select("question_template_id,micro_skill_id,payload")
            .eq("teacher_review_status", "approved")
            .eq("runtime_enabled", True)
        )
        if micro_skill_id:
            query = query.eq("micro_skill_id", str(micro_skill_id).strip())
        candidates = _rows(query.order("question_template_id").execute())
        if not candidates:
            return []

        skill_ids = sorted({
            str(row.get("micro_skill_id") or "").strip()
            for row in candidates
            if str(row.get("micro_skill_id") or "").strip()
        })
        validator_ids = sorted({
            str(((row.get("payload") or {}).get("answer_spec") or {}).get("validator_rule_id") or "").strip()
            for row in candidates
            if isinstance(row.get("payload"), dict)
        })
        if not skill_ids or not validator_ids:
            return []

        enabled_skills = {
            str(row.get("micro_skill_id") or "")
            for row in _rows(
                _client()
                .table("curriculum_micro_skills")
                .select("micro_skill_id")
                .in_("micro_skill_id", skill_ids)
                .eq("teacher_review_status", "approved")
                .eq("runtime_enabled", True)
                .execute()
            )
        }
        enabled_validators = {
            str(row.get("validator_rule_id") or "")
            for row in _rows(
                _client()
                .table("curriculum_question_validator_rules")
                .select("validator_rule_id")
                .in_("validator_rule_id", validator_ids)
                .eq("teacher_review_status", "approved")
                .eq("runtime_enabled", True)
                .execute()
            )
        }
        return [
            row
            for row in candidates
            if str(row.get("micro_skill_id") or "") in enabled_skills
            and str(((row.get("payload") or {}).get("answer_spec") or {}).get("validator_rule_id") or "")
            in enabled_validators
        ]
    except Exception as exc:
        # Keep the original database/API error visible in Streamlit logs.  It
        # must not be replaced by an unhelpful generic message during a future
        # schema or permission issue.
        print("PRACTICE TEMPLATE TABLE READ ERROR:", repr(exc), flush=True)
        raise CurriculumRepositoryError(
            "Could not read approved practice templates from the curriculum database."
        ) from exc


def _approved_vocabulary(question_template_id: str) -> list[dict[str, Any]]:
    """Read canonical vocabulary linked to one released template.

    This follows the same direct-table strategy as ``_read_templates``: the
    link and vocabulary records are the source of truth, and both are checked
    for the student-runtime approval gate.
    """
    if not question_template_id:
        return []
    try:
        links = _rows(
            _client()
            .table("curriculum_question_template_vocabulary")
            .select("vocabulary_id,is_required_before_procedural_hint")
            .eq("question_template_id", question_template_id)
            .execute()
        )
        vocabulary_ids = [
            str(row.get("vocabulary_id") or "")
            for row in links
            if str(row.get("vocabulary_id") or "")
        ]
        if not vocabulary_ids:
            return []
        vocabulary_rows = _rows(
            _client()
            .table("curriculum_vocabulary")
            .select("vocabulary_id,payload")
            .in_("vocabulary_id", vocabulary_ids)
            .eq("teacher_review_status", "approved")
            .eq("runtime_enabled", True)
            .execute()
        )
    except Exception as exc:
        print("PRACTICE VOCABULARY TABLE READ ERROR:", repr(exc), flush=True)
        raise CurriculumRepositoryError(
            "Could not read approved vocabulary from the curriculum database."
        ) from exc
    payload_by_id = {
        str(row.get("vocabulary_id") or ""): row.get("payload")
        for row in vocabulary_rows
        if isinstance(row.get("payload"), dict)
    }
    vocabulary: list[dict[str, Any]] = []
    for row in links:
        payload = payload_by_id.get(str(row.get("vocabulary_id") or ""))
        if not isinstance(payload, dict):
            continue
        vocabulary.append(
            {
                "vocabulary_id": row.get("vocabulary_id"),
                "canonical_term": payload.get("canonical_term"),
                "student_friendly_definition_en": payload.get("student_friendly_definition_en"),
                "is_required_before_procedural_hint": bool(row.get("is_required_before_procedural_hint")),
            }
        )
    return vocabulary


def _safe_expression(expression: str, values: dict[str, Any]) -> Any:
    tree = ast.parse(str(expression), mode="eval")
    if not all(isinstance(node, _EXPRESSION_NODES) for node in ast.walk(tree)):
        raise ValueError("Unsupported database parameter expression")
    return eval(compile(tree, "<approved-template-expression>", "eval"), {"__builtins__": {}}, values)


def _satisfies(candidate: Any, constraint: Any, values: dict[str, Any]) -> bool:
    text = str(constraint or "").casefold()
    unequal = re.search(r"not equal to ([a-z_]+)", text)
    if unequal and candidate == values.get(unequal.group(1)):
        return False
    lower = re.search(r"must be less than ([a-z_]+)", text)
    if lower and lower.group(1) in values and not candidate < values[lower.group(1)]:
        return False
    divisor = re.search(r"divides ([a-z_]+)", text)
    if divisor and divisor.group(1) in values and values[divisor.group(1)] % candidate != 0:
        return False
    return True


def _render(value: Any, values: dict[str, Any]) -> Any:
    if isinstance(value, str):
        return re.sub(r"\{\{([^}]+)\}\}", lambda match: str(values[match.group(1)]), value)
    if isinstance(value, list):
        return [_render(item, values) for item in value]
    if isinstance(value, dict):
        return {key: _render(item, values) for key, item in value.items()}
    return value


def _instance(template: dict[str, Any], rng: random.Random | None = None) -> dict[str, Any]:
    rng = rng or random.Random()
    values: dict[str, Any] = {}
    for key, specification in (template.get("parameter_schema") or {}).items():
        if not isinstance(specification, dict):
            raise ValueError("Invalid approved parameter specification")
        if "derive" in specification:
            values[key] = _safe_expression(str(specification["derive"]), values)
            continue
        options = list(specification.get("values") or [])
        valid = [
            value for value in options
            if _satisfies(value, specification.get("constraint"), values)
        ]
        if not valid:
            raise ValueError(f"No valid approved values for {key}")
        values[key] = rng.choice(valid)
    return {
        "parameters": values,
        "prompt": _render(template.get("task_prompt_template") or "", values),
        "options": _render(template.get("options") or [], values),
        "hint_ladder": _render(template.get("hint_ladder") or [], values),
        "allowed_visual": _render(template.get("allowed_visual") or {}, values),
        "misconception_signals": _render(template.get("misconception_signals") or [], values),
    }


def _to_runtime_task(row: dict[str, Any], rng: random.Random | None = None) -> dict[str, Any]:
    template = row.get("payload") if isinstance(row.get("payload"), dict) else {}
    instance = _instance(template, rng)
    template_id = str(row.get("question_template_id") or template.get("question_template_id") or "")
    visual = instance.get("allowed_visual") if isinstance(instance.get("allowed_visual"), dict) else {}
    show = str(visual.get("show") or "on_hint_level_3_or_request")
    renderer = str(visual.get("visual_id") or "")
    vocabulary = _approved_vocabulary(template_id)
    signals = instance.get("misconception_signals") or []
    misconceptions = [
        {
            "misconception_id": signal.get("misconception_id"),
            "error_pattern": signal.get("signal_type"),
            "confirm_question": signal.get("confirm_question"),
            "confirmation_required": True,
        }
        for signal in signals
        if isinstance(signal, dict) and signal.get("misconception_id")
    ]
    hints = [
        {
            "hint_id": f"{template_id}.H{item.get('level')}",
            "level": item.get("level"),
            "purpose": item.get("purpose"),
            "hint_text": item.get("student_message"),
        }
        for item in instance.get("hint_ladder") or []
        if isinstance(item, dict)
    ]
    return {
        "source_task_id": f"{_PRACTICE_PREFIX}{template_id}",
        "question_template_id": template_id,
        "task_kind": "practice_template",
        "micro_skill_id": row.get("micro_skill_id"),
        "is_primary": False,
        "sequence_in_skill": 1000,
        "canonical_title": str(template.get("title") or template_id),
        "task_summary": "Teacher-approved original practice template.",
        "task_spec": {
            "context": instance.get("prompt"),
            "required_actions": ["Give the answer requested by this approved practice task."],
            "response_mode": [template.get("item_type")],
            "options": instance.get("options") or [],
        },
        "visuals": ([{
            "visual_id": visual.get("visual_id"),
            "visual_role": "required",
            "visual_spec": {
                "renderer": renderer,
                "show": show,
                "title": template.get("title"),
                "parameters": visual.get("parameters") or {},
                "caption": f"Approved representation for {template.get('title') or template_id}.",
            },
        }] if renderer else []),
        "vocabulary": vocabulary,
        "misconceptions": misconceptions,
        "prerequisites": [],
        "hints": hints,
        "evidence_rules": [{
            "evidence_rule_id": (template.get("answer_spec") or {}).get("validator_rule_id"),
            "rule_spec": template.get("evidence_rule") or {},
        }],
        "practice_template": copy.deepcopy(template),
        "practice_instance": instance,
    }


def get_runtime_practice_task_graph(micro_skill_id: str) -> list[dict[str, Any]]:
    return [_to_runtime_task(row) for row in _read_templates(micro_skill_id)]


def get_runtime_practice_catalog() -> list[dict[str, Any]]:
    return [_to_runtime_task(row) for row in _read_templates()]


def _ratio(text: Any) -> tuple[Fraction, Fraction] | None:
    match = re.search(r"([-+]?\d+(?:\.\d+)?)\s*(?::|/|to)\s*([-+]?\d+(?:\.\d+)?)", str(text or ""), re.I)
    if not match:
        return None
    try:
        left, right = Fraction(match.group(1)), Fraction(match.group(2))
    except (ValueError, ZeroDivisionError):
        return None
    return (left, right) if right else None


def _number(value: Any) -> Fraction | None:
    match = re.search(r"[-+]?\d+(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?)?", str(value or "").replace("$", ""))
    if not match:
        return None
    try:
        return Fraction(match.group(0).replace(" ", ""))
    except (ValueError, ZeroDivisionError):
        return None


def _formula(specification: dict[str, Any], values: dict[str, Any]) -> Fraction:
    def resolve(value: Any) -> Fraction:
        if isinstance(value, dict):
            return _formula(value, values)
        return Fraction(str(values[value])) if isinstance(value, str) and value in values else Fraction(str(value))
    left, right = resolve(specification["left"]), resolve(specification["right"])
    operations = {"multiply": left * right, "divide": left / right, "add": left + right, "subtract": left - right}
    return operations[str(specification["op"])]


def _signal(task: dict[str, Any], response: str) -> dict[str, Any] | None:
    for item in (task.get("practice_instance") or {}).get("misconception_signals") or []:
        if not isinstance(item, dict):
            continue
        if str(response).strip() == str(item.get("option_id") or "").strip():
            return item
    return None


def evaluate_practice_template_answer(task: dict[str, Any], response: str) -> dict[str, Any]:
    """Validate an approved, generated instance without an LLM."""
    template = task.get("practice_template") if isinstance(task.get("practice_template"), dict) else {}
    instance = task.get("practice_instance") if isinstance(task.get("practice_instance"), dict) else {}
    answer_spec = template.get("answer_spec") if isinstance(template.get("answer_spec"), dict) else {}
    rule_id = str(answer_spec.get("validator_rule_id") or "")
    received = str(response or "").strip()
    result = {"handled": bool(rule_id), "correct": False, "validator_rule_id": rule_id, "misconception": None}
    if rule_id == "VR_CHOICE":
        option_id = received
        matched_option = False
        for option in instance.get("options") or []:
            if not isinstance(option, dict):
                continue
            if received == str(option.get("option_id") or ""):
                matched_option = True
                option_id = received
                break
            if received.casefold() == str(option.get("label") or "").casefold():
                matched_option = True
                option_id = str(option.get("option_id") or received)
                break
        if not matched_option:
            result["handled"] = False
            return result
        result["correct"] = option_id == str(answer_spec.get("correct_option_id") or "")
        result["misconception"] = None if result["correct"] else _signal(task, option_id)
    elif rule_id == "VR_ORDERED_RATIO":
        pair = _ratio(received)
        if not pair:
            result["handled"] = False
            return result
        parameters = instance.get("parameters") or {}
        try:
            expected = (Fraction(str(parameters[answer_spec["numerator_param"]])), Fraction(str(parameters[answer_spec["denominator_param"]])))
        except (KeyError, ValueError, ZeroDivisionError):
            expected = None
        result["correct"] = bool(pair and expected and pair[0] * expected[1] == pair[1] * expected[0])
        if pair and expected and not result["correct"] and pair[0] * expected[0] == pair[1] * expected[1]:
            result["misconception"] = next((item for item in (instance.get("misconception_signals") or []) if isinstance(item, dict)), None)
    elif rule_id == "VR_NUMERIC_FORMULA":
        submitted = _number(received)
        if submitted is None:
            result["handled"] = False
            return result
        try:
            expected = _formula(answer_spec["formula"], instance.get("parameters") or {})
        except (KeyError, ValueError, ZeroDivisionError):
            expected = None
        units = [str(unit).casefold().replace("$", "dollars") for unit in answer_spec.get("accepted_units") or []]
        normalized = received.casefold().replace("$", "dollars")
        unit_ok = not answer_spec.get("require_unit") or any(unit in normalized for unit in units)
        result["correct"] = bool(submitted is not None and expected is not None and submitted == expected and unit_ok)
        result["misconception"] = None if result["correct"] else _signal(task, received)
    return result


def record_practice_template_attempt(*, student_id: str, task: dict[str, Any], response: str, validation: dict[str, Any], hint_level: int) -> bool:
    if not is_practice_template_task(task):
        return False
    try:
        _client().table("student_question_attempts").insert({
            "student_id": str(student_id),
            "question_template_id": str(task["question_template_id"]),
            "micro_skill_id": str(task.get("micro_skill_id") or ""),
            "instance_parameters": (task.get("practice_instance") or {}).get("parameters") or {},
            "response_text": str(response),
            "validation_result": validation,
            "correctness": bool(validation.get("correct")),
            "hint_level": min(max(int(hint_level), 0), 5),
            "visual_id": next((item.get("visual_id") for item in task.get("visuals") or [] if isinstance(item, dict)), None),
            "vocabulary_support_needed": bool(hint_level == 0),
        }).execute()
        return True
    except Exception as exc:
        print("PRACTICE ATTEMPT WRITE ERROR:", repr(exc), flush=True)
        return False


__all__ = [
    "evaluate_practice_template_answer", "get_runtime_practice_catalog",
    "get_runtime_practice_task_graph", "is_practice_template_task",
    "record_practice_template_attempt",
]
