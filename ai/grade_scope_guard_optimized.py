from __future__ import annotations

"""Pure grade-scope normalization for MathBridge.

The Tutor LLM now returns grade-scope metadata in its existing response.
This module performs only deterministic validation and notice formatting; it
does not call a model.
"""

from typing import Any


def _student_message(response_language: str, active_grade_level: str) -> str:
    grade = str(active_grade_level or "6").strip() or "6"
    mode = str(response_language or "English").strip()

    english = (
        f"This topic is usually taught beyond Grade {grade}. "
        f"I can still help you work through it step by step, and I’ll connect it "
        f"to the Grade {grade} ideas you already know."
    )
    spanish = (
        f"Este tema normalmente se estudia después del grado {grade}. "
        f"Puedo ayudarte con las ideas de matemáticas del grado {grade} que te "
        f"preparan para este tema, o podemos continuar con un problema de grado {grade}."
    )
    chinese = (
        "这个内容通常会在六年级之后学习。"
        "不过我还是可以一步一步帮你解决，并把它和你已经学过的六年级知识联系起来。"
        if grade == "6"
        else
        f"这个内容通常会在 {grade} 年级之后学习。"
        f"我可以先帮你学习与它相关的 {grade} 年级基础知识，"
        f"或者我们也可以继续做一道 {grade} 年级数学题。"
    )

    if mode == "Spanish":
        return spanish
    if mode == "Chinese":
        return chinese
    if mode == "English/Spanish":
        return f"English: {english}\n\nEspañol: {spanish}"
    if mode == "English/Chinese":
        return f"English: {english}\n\n中文：{chinese}"
    return english


def check_grade_scope(
    *,
    tutor_scope: dict[str, Any] | None = None,
    active_grade_level: str = "6",
    response_language: str = "English",
    subject_domain: str = "math",
    **_legacy_args: Any,
) -> dict[str, Any]:
    """Normalize Tutor-produced grade metadata without another LLM call."""
    data = tutor_scope if isinstance(tutor_scope, dict) else {}

    request_type = str(data.get("request_type") or "unclear").strip().casefold()
    if request_type not in {
        "new_math_request",
        "current_problem_followup",
        "non_math",
        "unclear",
    }:
        request_type = "unclear"

    status = str(data.get("scope_status") or "unclear").strip().casefold()
    if status not in {"within_scope", "above_scope", "unclear", "not_applicable"}:
        status = "unclear"

    confidence = str(data.get("confidence") or "low").strip().casefold()
    if confidence not in {"high", "medium", "low"}:
        confidence = "low"

    try:
        estimated_min_grade = int(data.get("estimated_min_grade"))
    except (TypeError, ValueError):
        estimated_min_grade = None
    try:
        active_grade = int(str(active_grade_level or "6").strip())
    except (TypeError, ValueError):
        active_grade = 6

    if (
        request_type == "new_math_request"
        and estimated_min_grade is not None
        and estimated_min_grade > active_grade
    ):
        status = "above_scope"

    if (
        request_type in {"current_problem_followup", "non_math"}
        or str(subject_domain or "math").strip().casefold() != "math"
    ):
        status = "not_applicable"

    handled = request_type == "new_math_request" and status == "above_scope"

    return {
        "handled": handled,
        "scope_status": status,
        "confidence": confidence,
        "reason": str(data.get("reason") or "").strip(),
        "student_message": (
            _student_message(response_language, active_grade_level)
            if handled
            else ""
        ),
        "request_type": request_type,
        "topic": str(data.get("topic") or "").strip(),
        "required_procedure": str(data.get("required_procedure") or "").strip(),
        "estimated_min_grade": estimated_min_grade,
    }


__all__ = ["check_grade_scope"]
