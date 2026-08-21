from __future__ import annotations
import json
import re
from typing import Any

from ai import tutor_chain as _tutor_llm

_ALLOWED_RELATIONSHIPS = {
    "same_problem",
    "related_extension",
    "related_new_problem",
    "unrelated_new_problem",
}

_SYSTEM_PROMPT = """
You are a math tutoring routing classifier.

Your ONLY job is to determine how the student's latest message is related to
the CURRENT active math problem. Do not solve either problem and do not teach.

Return exactly one relationship_type:

1. same_problem
   The student is answering the current problem or asking for support that
   remains inside the same problem: clarification, why, vocabulary, a hint,
   a visual, translation, checking work, or another step.

2. related_extension
   The student is asking a conceptual or explanatory extension that still
   belongs to the current mathematical situation. It does not need to become
   a separate problem.

3. related_new_problem
   The student has introduced a genuinely new problem or new set of quantities,
   but there is a meaningful mathematical connection to the current problem
   or skill. The connection must be mathematically substantive.

4. unrelated_new_problem
   The student has introduced a genuinely different problem whose mathematical
   goal is not meaningfully connected to the current active problem.

Important:
- A short answer, fraction, ratio, equation step, "why?", vocabulary question,
  visual request, translation request, or hint request is not a new problem
  merely because it contains numbers or a question mark.
- Do not force a connection between unrelated topics.
- Course metadata, when present, describes only the CURRENT task.
- bridge_text is used only for related_extension or related_new_problem.
- confidence must be between 0.0 and 1.0.
- reason must be a short system-facing explanation, not chain-of-thought.

Return ONLY valid JSON:
{
  "relationship_type": "same_problem",
  "confidence": 0.0,
  "reason": "",
  "bridge_text": ""
}
""".strip()


def _safe_json_loads(raw: str) -> dict[str, Any]:
    text = str(raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        value = json.loads(text)
    except Exception:
        first, last = text.find("{"), text.rfind("}")
        if first != -1 and last > first:
            try:
                value = json.loads(text[first:last + 1])
            except Exception:
                value = {}
        else:
            value = {}
    return value if isinstance(value, dict) else {}


def _fallback(reason: str) -> dict[str, Any]:
    return {
        "relationship_type": "same_problem",
        "confidence": 0.0,
        "reason": reason,
        "bridge_text": "",
        "classifier_status": "fallback",
    }


def _invoke_existing_tutor_llm(payload: dict[str, Any]) -> str:
    """
    Reuse the same LLM stack already loaded/configured by ai.tutor_chain.
    No direct langchain_openai/langchain_core/OpenAI imports live here.
    """
    llm = _tutor_llm.ChatOpenAI(
        model=_tutor_llm.LLM_MODEL,
        temperature=0,
    )
    messages = [
        _tutor_llm.SystemMessage(content=_SYSTEM_PROMPT),
        _tutor_llm.HumanMessage(
            content=json.dumps(payload, ensure_ascii=False, default=str)
        ),
    ]
    response = llm.invoke(messages)
    return str(getattr(response, "content", "") or "")


def classify_problem_relationship(
    *,
    current_problem: str,
    latest_student_message: str,
    current_micro_skill_id: str = "",
    current_task_title: str = "",
    current_task_spec: dict[str, Any] | None = None,
    course_mode: bool = False,
    recent_problem_turns: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    current_problem = str(current_problem or "").strip()
    latest_student_message = str(latest_student_message or "").strip()

    if not current_problem:
        return _fallback("No active problem is available.")
    if not latest_student_message:
        return _fallback("The latest student message is empty.")

    payload = {
        "mode": "course" if course_mode else "free",
        "current_problem": current_problem,
        "latest_student_message": latest_student_message,
        "current_course_context": {
            "micro_skill_id": str(current_micro_skill_id or ""),
            "task_title": str(current_task_title or ""),
            "task_spec": current_task_spec if isinstance(current_task_spec, dict) else {},
        } if course_mode else {},
        "recent_problem_turns": (
            recent_problem_turns[-4:]
            if isinstance(recent_problem_turns, list)
            else []
        ),
    }

    try:
        data = _safe_json_loads(_invoke_existing_tutor_llm(payload))
        relationship_type = str(data.get("relationship_type") or "").strip().lower()

        if relationship_type not in _ALLOWED_RELATIONSHIPS:
            return _fallback(
                f"Invalid relationship_type: {relationship_type!r}."
            )

        try:
            confidence = float(data.get("confidence", 0.0))
        except Exception:
            confidence = 0.0

        confidence = max(0.0, min(confidence, 1.0))
        reason = str(data.get("reason") or "").strip()
        bridge_text = str(data.get("bridge_text") or "").strip()

        if relationship_type not in {"related_extension", "related_new_problem"}:
            bridge_text = ""

        return {
            "relationship_type": relationship_type,
            "confidence": confidence,
            "reason": reason,
            "bridge_text": bridge_text,
            "classifier_status": "ok",
        }

    except Exception as exc:
        return _fallback(
            f"Problem relationship classifier failed: {type(exc).__name__}: {exc}"
        )
