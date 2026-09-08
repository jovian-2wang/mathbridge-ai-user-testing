from __future__ import annotations

"""Grade-scope routing guard for MathBridge Student Chat.

This module does one job only:
- decide whether the student's latest message is clearly asking for mathematics
  that is usually taught beyond the active grade level.

It does NOT:
- judge correctness,
- diagnose misconceptions,
- choose prerequisites,
- choose hints or visuals,
- change the active source task,
- change mastery.

If classification is uncertain or the model call fails, the guard does not
block the normal tutoring flow.
"""

import json
import os
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from config import LLM_MODEL


_SYSTEM_PROMPT = """\
You are the MathBridge Grade Scope Guard.

Your job is semantic curriculum routing, not keyword matching.

Decide whether the student's LATEST MESSAGE is asking to learn or solve
mathematics that is usually beyond the ACTIVE GRADE LEVEL.

Do this in four conceptual checks:
1. Is this actually a NEW mathematics request, or only a short answer,
   clarification, hint request, visual request, language request, or follow-up
   about the CURRENT PROBLEM?
2. What mathematical topic is the learner asking about?
3. What kind of mathematical procedure/reasoning is required to make progress?
4. What is the earliest typical U.S. grade level at which that topic/procedure
   is normally taught as a primary skill?

For ACTIVE GRADE LEVEL 6:
- Treat arithmetic, fractions/decimals/percents, ratios/rates, rational-number
  reasoning, Grade-6 expressions/equations/inequalities, coordinate-plane work,
  area/volume/statistics, and other standard Grade-6-or-earlier work as
  within_scope.
- For algebra, distinguish Grade-6 equation reasoning from later algebra by the
  PROCEDURE required, not by the mere presence of a variable. Grade-6 equations
  use the standard Grade-6 level of inverse-operation reasoning; algebra that
  requires a later-course solving procedure belongs above_scope.
- Likewise, later-course functions, slope/intercept analysis, systems,
  polynomial/quadratic procedures, trigonometry, and other post-Grade-6 topics
  are above_scope when the requested procedure itself is beyond Grade 6.

Important routing rules:
- Do NOT classify above_scope merely because the wording sounds advanced.
- Do NOT classify a short response to the current problem as a new above-grade
  request.
- If curriculum sequencing is genuinely ambiguous, return unclear.
- Do NOT solve the problem.
- Do NOT diagnose the student.
- This guard never blocks tutoring; it only decides whether MathBridge should
  show its existing "beyond Grade 6, but I can still help" notice.

Return ONLY valid JSON:
{
  "request_type": "new_math_request | current_problem_followup | non_math | unclear",
  "topic": "short curriculum topic label",
  "required_procedure": "short description of the mathematical procedure needed",
  "estimated_min_grade": 1,
  "scope_status": "within_scope | above_scope | unclear | not_applicable",
  "confidence": "high | medium | low",
  "reason": "short routing reason"
}
"""



def _safe_json(raw: str) -> dict[str, Any]:
    text = str(raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)

    try:
        value = json.loads(text)
    except Exception:
        first = text.find("{")
        last = text.rfind("}")
        if first >= 0 and last > first:
            try:
                value = json.loads(text[first:last + 1])
            except Exception:
                value = {}
        else:
            value = {}

    return value if isinstance(value, dict) else {}


def _student_message(language: str, grade_level: str) -> str:
    grade = str(grade_level or "6").strip()
    mode = str(language or "English").strip()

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
        f"这个内容通常会在六年级之后学习。"
        f"不过我还是可以一步一步帮你解决，并把它和你已经学过的六年级知识联系起来。"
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
    latest_student_message: str,
    active_grade_level: str = "6",
    current_problem: str = "",
    response_language: str = "English",
    course_mode: bool = False,
) -> dict[str, Any]:
    """Classify one student turn without changing any tutoring state."""

    latest = str(latest_student_message or "").strip()
    if not latest:
        return {
            "handled": False,
            "scope_status": "not_applicable",
            "confidence": "high",
            "reason": "Empty message.",
            "student_message": "",
        }

    # Fail open: if the classifier is unavailable, never block the tutor.
    if not os.getenv("OPENAI_API_KEY"):
        return {
            "handled": False,
            "scope_status": "unclear",
            "confidence": "low",
            "reason": "Scope classifier unavailable.",
            "student_message": "",
        }

    payload = {
        "active_grade_level": str(active_grade_level or "6"),
        "course_mode": bool(course_mode),
        "current_problem": str(current_problem or ""),
        "latest_student_message": latest,
    }

    try:
        llm = ChatOpenAI(
            model=LLM_MODEL,
            temperature=0,
            api_key=os.getenv("OPENAI_API_KEY"),
            timeout=12,
            max_retries=0,
        )
        response = llm.invoke([
            SystemMessage(content=_SYSTEM_PROMPT),
            HumanMessage(
                content=json.dumps(payload, ensure_ascii=False, indent=2)
            ),
        ])
        parsed = _safe_json(str(response.content))
    except Exception as exc:
        return {
            "handled": False,
            "scope_status": "unclear",
            "confidence": "low",
            "reason": f"Scope classifier error: {type(exc).__name__}",
            "student_message": "",
        }

    request_type = str(
        parsed.get("request_type") or "unclear"
    ).strip().lower()
    if request_type not in {
        "new_math_request",
        "current_problem_followup",
        "non_math",
        "unclear",
    }:
        request_type = "unclear"

    status = str(parsed.get("scope_status") or "unclear").strip().lower()
    if status not in {
        "within_scope",
        "above_scope",
        "unclear",
        "not_applicable",
    }:
        status = "unclear"

    confidence = str(parsed.get("confidence") or "low").strip().lower()
    if confidence not in {"high", "medium", "low"}:
        confidence = "low"

    # Generic semantic consistency check:
    # if the model identifies a NEW math request and estimates that the
    # earliest typical grade for the requested procedure is above the active
    # grade, surface the existing notice. This is topic-agnostic; there are no
    # equation patterns, keywords, or hard-coded examples in the runtime logic.
    try:
        estimated_min_grade = int(parsed.get("estimated_min_grade"))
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

    # A follow-up about the current problem must not suddenly become an
    # above-grade request unless the learner has actually introduced a new
    # mathematical task.
    if request_type in {"current_problem_followup", "non_math"}:
        status = "not_applicable"

    handled = (
        request_type == "new_math_request"
        and status == "above_scope"
    )

    result = {
        "handled": handled,
        "scope_status": status,
        "confidence": confidence,
        "reason": str(parsed.get("reason") or "").strip(),
        "student_message": (
            _student_message(response_language, str(active_grade_level or "6"))
            if handled
            else ""
        ),
        "request_type": request_type,
        "topic": str(parsed.get("topic") or "").strip(),
        "required_procedure": str(
            parsed.get("required_procedure") or ""
        ).strip(),
        "estimated_min_grade": estimated_min_grade,
    }

    print(
        "[GRADE_SCOPE]",
        {
            "request_type": result["request_type"],
            "topic": result["topic"],
            "required_procedure": result["required_procedure"],
            "estimated_min_grade": result["estimated_min_grade"],
            "scope_status": result["scope_status"],
            "confidence": result["confidence"],
        },
        flush=True,
    )

    return result


__all__ = ["check_grade_scope"]
