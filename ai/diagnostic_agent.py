import json
import os
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from config import LLM_MODEL


_PROMPT = """\
You are the MathBridge Skill Diagnostic Agent.

Your job is to diagnose the underlying skill state behind a Grade 6 student's
latest tutoring interaction. Do not simply restate the current topic. Look for
whether the student appears to have mastered the target skill, which prerequisite
skill may be missing, and what misconception or uncertainty the next tutor
question should test.

Use the current problem, recent conversation, curriculum context, prior learning
signals, learner context, and behavioral features. Evidence can include wrong
answers, very short replies, repeated help requests, hint dependence, unclear
reasoning, or a correct answer with weak explanation.

Important rules:
- Do not overstate certainty. These are tutoring signals, not a formal assessment.
- Separate the current Grade 6 target skill from possible Grade 4/5 prerequisite gaps.
- If the evidence is weak, say confidence is low or moderate.
- A misconception must be tied to evidence from the student's words or behavior.
- The next_diagnostic_question should reveal the underlying thinking, not just
  tell the student a procedure.
- Prefer questions such as "What does ___ mean?", "Which quantity is one group?",
  "What relationship connects these values?", or "How could you check this?"
- Do not give the final answer to the math problem.
- Return ONLY valid JSON.

Return this exact JSON shape:
{
  "target_skill": "specific skill being practiced",
  "mastery_judgment": "mastered | developing | not yet mastered | insufficient evidence",
  "missing_prerequisite_skills": ["possible missing prerequisite skill"],
  "possible_misconceptions": ["possible misconception or confusion"],
  "evidence": ["brief evidence item"],
  "confidence": "low | moderate | high",
  "next_diagnostic_question": "one question the tutor should ask next",
  "teacher_note": "one concise teacher-facing interpretation"
}
"""


def _safe_json_loads(raw_content: str) -> dict[str, Any]:
    cleaned = str(raw_content or "").strip()

    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        first = cleaned.find("{")
        last = cleaned.rfind("}")
        if first != -1 and last > first:
            try:
                payload = json.loads(cleaned[first:last + 1])
            except json.JSONDecodeError:
                payload = {}
        else:
            payload = {}

    return payload if isinstance(payload, dict) else {}


def _as_clean_list(value: Any, max_items: int = 4) -> list[str]:
    if isinstance(value, str):
        items = [item.strip() for item in re.split(r"[;\n]", value) if item.strip()]
        if not items and value.strip():
            items = [value.strip()]
    elif isinstance(value, list):
        items = [str(item).strip() for item in value if str(item).strip()]
    else:
        items = []

    return items[:max_items]


def _latest_user_text(chat_history: list[dict]) -> str:
    for message in reversed(chat_history or []):
        if message.get("role") in {"user", "student", "human"}:
            return str(message.get("content", "")).strip()
    return ""


def _fallback_skill_name(current_problem: str, signals: dict[str, Any]) -> str:
    concept = str(signals.get("concept") or "").strip()
    problem = str(current_problem or "").lower()

    if "equation" in concept.lower() or re.search(r"\b[a-zA-Z]\s*=", problem) or re.search(r"\d+\s*[a-zA-Z]\s*=", problem):
        return "interpreting and solving one-step equations"

    if "triangle" in problem and ("area" in problem or "height" in problem or "base" in problem):
        return "using the triangle area relationship"

    if "unit rate" in concept.lower() or "per" in problem:
        return "finding and interpreting unit rates"

    if "ratio" in concept.lower() or ":" in problem:
        return "ratio reasoning"

    if "fraction" in concept.lower() or re.search(r"\d+\s*/\s*\d+", problem):
        return "fraction reasoning"

    if "division" in concept.lower() or "/" in problem or "divided" in problem:
        return "division reasoning"

    return concept or "the current math skill"


def _fallback_diagnosis(
    chat_history: list[dict],
    current_problem: str,
    signals: dict[str, Any],
) -> dict[str, Any]:
    latest = _latest_user_text(chat_history)
    support_text = str(signals.get("hints_used") or "0")
    support_match = re.search(r"\d+", support_text)
    support_count = int(support_match.group(0)) if support_match else 0

    if support_count >= 2 or latest in {"?", "how", "what"}:
        mastery = "developing"
        confidence = "moderate"
    elif signals.get("misconception") not in {None, "", "—"}:
        mastery = "not yet mastered"
        confidence = "moderate"
    else:
        mastery = "insufficient evidence"
        confidence = "low"

    target_skill = _fallback_skill_name(current_problem, signals)
    next_question = (
        "What does each number or quantity in the problem represent before you choose a step?"
    )

    if re.search(r"\d+\s*[a-zA-Z]\s*=", str(current_problem or "")):
        next_question = "What does the variable term represent in this equation before we solve it?"
    elif "triangle" in str(current_problem or "").lower() and "area" in str(current_problem or "").lower():
        next_question = "How is a triangle with this base and height related to a rectangle with the same base and height?"

    return {
        "target_skill": target_skill,
        "mastery_judgment": mastery,
        "missing_prerequisite_skills": [
            "interpreting what each quantity represents",
            "connecting the problem situation to the correct relationship",
        ][: 1 if confidence == "low" else 2],
        "possible_misconceptions": _as_clean_list(signals.get("misconception"), 2),
        "evidence": [
            f"Latest student message: {latest}" if latest else "Recent conversation did not include a clear explanation from the student.",
            f"Support requests counted: {support_count}.",
        ],
        "confidence": confidence,
        "next_diagnostic_question": next_question,
        "teacher_note": (
            "Use the next question to check the student's reasoning before giving a procedure."
        ),
        "generated_by": "Fallback Skill Diagnostic Agent",
    }


def _normalize_diagnosis(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {}

    allowed_mastery = {
        "mastered",
        "developing",
        "not yet mastered",
        "insufficient evidence",
    }
    allowed_confidence = {"low", "moderate", "high"}

    mastery = str(payload.get("mastery_judgment") or "insufficient evidence").strip().lower()
    if mastery not in allowed_mastery:
        mastery = "insufficient evidence"

    confidence = str(payload.get("confidence") or "low").strip().lower()
    if confidence not in allowed_confidence:
        confidence = "low"

    result = {
        "target_skill": str(payload.get("target_skill") or "the current math skill").strip(),
        "mastery_judgment": mastery,
        "missing_prerequisite_skills": _as_clean_list(
            payload.get("missing_prerequisite_skills"),
            max_items=4,
        ),
        "possible_misconceptions": _as_clean_list(
            payload.get("possible_misconceptions"),
            max_items=4,
        ),
        "evidence": _as_clean_list(payload.get("evidence"), max_items=4),
        "confidence": confidence,
        "next_diagnostic_question": str(payload.get("next_diagnostic_question") or "").strip(),
        "teacher_note": str(payload.get("teacher_note") or "").strip(),
        "generated_by": "Skill Diagnostic Agent",
    }

    if not result["next_diagnostic_question"]:
        result["next_diagnostic_question"] = (
            "What does each quantity mean, and how does that help you choose the next step?"
        )

    if not result["evidence"]:
        result["evidence"] = ["The diagnosis is based on recent tutoring signals and conversation context."]

    return result


def generate_skill_diagnosis(
    chat_history: list[dict],
    current_problem: str = "",
    curriculum_context: str = "",
    signals: dict[str, Any] | None = None,
    prior_signals_history: list[dict] | None = None,
    context_profile: dict[str, Any] | None = None,
    response_language: str | None = None,
) -> dict[str, Any]:
    """Return a structured skill/prerequisite/misconception diagnosis.

    This function is intentionally additive: if the LLM is unavailable, it
    returns a conservative fallback so the rest of the app can keep running.
    """

    signals = signals or {}
    prior_signals_history = prior_signals_history or []
    context_profile = context_profile or {}

    diagnostic_input = {
        "current_problem": current_problem,
        "recent_conversation": (chat_history or [])[-10:],
        "curriculum_context": str(curriculum_context or "")[:2500],
        "current_signals": signals,
        "prior_signals": prior_signals_history[-5:],
        "context_profile": context_profile,
        "response_language": response_language or "English",
    }

    if not os.getenv("OPENAI_API_KEY"):
        return _fallback_diagnosis(chat_history, current_problem, signals)

    try:
        llm = ChatOpenAI(
            model=LLM_MODEL,
            temperature=0,
            api_key=os.getenv("OPENAI_API_KEY"),
        )

        response = llm.invoke(
            [
                SystemMessage(content=_PROMPT),
                HumanMessage(
                    content=json.dumps(
                        diagnostic_input,
                        ensure_ascii=False,
                        indent=2,
                    )
                ),
            ]
        )

        normalized = _normalize_diagnosis(_safe_json_loads(str(response.content)))
        if normalized:
            return normalized

    except Exception as exc:
        print("SKILL DIAGNOSTIC AGENT ERROR:", repr(exc))

    return _fallback_diagnosis(chat_history, current_problem, signals)
