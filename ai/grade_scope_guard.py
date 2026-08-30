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

Your only task is routing. Decide whether the student's LATEST MESSAGE is
clearly asking to learn or solve mathematics that is usually taught beyond the
ACTIVE GRADE LEVEL.

For ACTIVE GRADE LEVEL 6, use this boundary:
- Grade-6-level or below includes arithmetic, fractions/decimals/percents,
  ratios and unit rates, rational-number reasoning, basic expressions,
  coordinate-plane work, area/volume/statistics, and simple one-variable
  equations appropriate for Grade 6.
- Clearly above Grade 6 includes, for example, multi-step linear equations with
  variables on both sides, systems of equations, slope/intercept-line analysis,
  exponent laws beyond Grade-6 foundations, quadratics, polynomials,
  functions taught after Grade 6, geometry/trigonometry beyond Grade 6,
  and other clearly later-course topics.

Important:
1. A short answer, calculation, explanation request, hint request, language
   request, clarification, or follow-up about the CURRENT PROBLEM is NOT an
   above-grade request.
2. Do not classify a student as above grade merely because their wording is
   unusual or advanced.
3. If the latest message is not a new math-learning request, return
   "not_applicable".
4. If the grade boundary is uncertain or varies by curriculum, return
   "unclear". Do not block.
5. Return "above_scope" when the underlying mathematical topic is beyond the
   active grade, even if the arithmetic inside the problem is easy.
6. For Grade 6, an equation with variable terms on both sides is an
   above-scope algebra topic; do not downgrade it to within_scope merely
   because it can be solved in a few steps.
7. Return "within_scope" when it is clearly appropriate for the active grade
   or below.
8. Do not solve the problem.
9. Do not diagnose the student.\n10. Return ONLY valid JSON:
{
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

    # This guard no longer blocks the tutor; it only adds a gentle notice.
    # Therefore, any explicit above_scope classification should surface the
    # notice, even when confidence is low. The confidence value is still
    # returned for provenance/debugging.
    handled = status == "above_scope"

    return {
        "handled": handled,
        "scope_status": status,
        "confidence": confidence,
        "reason": str(parsed.get("reason") or "").strip(),
        "student_message": (
            _student_message(response_language, str(active_grade_level or "6"))
            if handled
            else ""
        ),
    }


__all__ = ["check_grade_scope"]
