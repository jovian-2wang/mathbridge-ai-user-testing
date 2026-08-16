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
from typing import Any

from ai.evidence_contract import evaluate_validation_contract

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
    try:
        query = _client().table("curriculum_runtime_question_templates").select(
            "question_template_id,micro_skill_id,payload"
        )
        if micro_skill_id:
            query = query.eq("micro_skill_id", str(micro_skill_id).strip())
        return _rows(query.order("question_template_id").execute())
    except Exception as exc:
        raise CurriculumRepositoryError(
            "Could not read approved practice templates from the curriculum database."
        ) from exc


def _approved_vocabulary(question_template_id: str) -> list[dict[str, Any]]:
    """Read the template→canonical-vocabulary links from the runtime view."""
    if not question_template_id:
        return []
    try:
        rows = _rows(
            _client()
            .table("curriculum_runtime_question_template_vocabulary")
            .select("vocabulary_id,is_required_before_procedural_hint,vocabulary_payload")
            .eq("question_template_id", question_template_id)
            .execute()
        )
    except Exception as exc:
        raise CurriculumRepositoryError(
            "Could not read approved vocabulary from the curriculum database."
        ) from exc
    try:
        support_rows = _rows(
            _client()
            .table("curriculum_runtime_question_template_vocabulary_support")
            .select("question_template_id,vocabulary_id,rephrased_task_prompt,priority,access_check_payload,aliases")
            .eq("question_template_id", question_template_id)
            .execute()
        )
    except Exception as exc:
        print("PRACTICE VOCABULARY SUPPORT VIEW UNAVAILABLE:", repr(exc), flush=True)
        support_rows = []
    support_by_vocabulary = {
        str(row.get("vocabulary_id") or ""): row
        for row in support_rows if row.get("vocabulary_id")
    }
    vocabulary: list[dict[str, Any]] = []
    for row in rows:
        payload = row.get("vocabulary_payload") if isinstance(row.get("vocabulary_payload"), dict) else {}
        support = support_by_vocabulary.get(str(row.get("vocabulary_id") or ""), {})
        access_check = support.get("access_check_payload") if isinstance(support.get("access_check_payload"), dict) else {}
        vocabulary.append(
            {
                "vocabulary_id": row.get("vocabulary_id"),
                "canonical_term": payload.get("canonical_term"),
                "student_friendly_definition_en": payload.get("student_friendly_definition_en"),
                "is_required_before_procedural_hint": bool(row.get("is_required_before_procedural_hint")),
                "aliases": list(support.get("aliases") or []),
                "access_checks": ([access_check] if access_check else []),
                "rephrased_task_prompt": support.get("rephrased_task_prompt"),
                "priority": support.get("priority"),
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
            "evidence_rule_id": str(template.get("evidence_rule_id") or f"{template_id}.VALIDATION"),
            "rule_spec": template.get("evidence_rule") or {},
        }],
        "practice_template": copy.deepcopy(template),
        "practice_instance": instance,
    }


def get_runtime_practice_task_graph(micro_skill_id: str) -> list[dict[str, Any]]:
    return [_to_runtime_task(row) for row in _read_templates(micro_skill_id)]


def get_runtime_practice_catalog() -> list[dict[str, Any]]:
    return [_to_runtime_task(row) for row in _read_templates()]


def evaluate_practice_template_answer(task: dict[str, Any], response: str) -> dict[str, Any]:
    """Validate an instance through its own data contract, without an LLM.

    ``answer_spec.validation_contract`` is authored with the template.  The
    runtime does not know a grade, TEKS, template ID, or legacy validator rule
    name.  A future course uses the same engine by storing another approved
    contract.
    """
    template = task.get("practice_template") if isinstance(task.get("practice_template"), dict) else {}
    instance = task.get("practice_instance") if isinstance(task.get("practice_instance"), dict) else {}
    answer_spec = template.get("answer_spec") if isinstance(template.get("answer_spec"), dict) else {}
    checked = evaluate_validation_contract(
        contract=answer_spec.get("validation_contract") or answer_spec,
        response=response,
        parameters=instance.get("parameters") or {},
        options=instance.get("options") or [],
        misconception_signals=instance.get("misconception_signals") or [],
    )
    return {
        "handled": bool(checked.get("handled")),
        "correct": bool(checked.get("correct")),
        "answer_status": checked.get("answer_status"),
        "feedback": checked.get("feedback"),
        "misconception": checked.get("misconception"),
        "validation_contract": answer_spec.get("validation_contract") or {},
    }


def record_practice_template_attempt(
    *, student_id: str, task: dict[str, Any], response: str,
    validation: dict[str, Any], hint_level: int,
    vocabulary_support_needed: bool | None = None,
) -> bool:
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
            "vocabulary_support_needed": (
                bool(vocabulary_support_needed)
                if vocabulary_support_needed is not None else False
            ),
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
