import json
import os
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from config import LLM_MODEL


_PROMPT = """\
You are the MathBridge Skill Diagnostic Agent.

Your job is to infer the student's current skill state from a tutoring
interaction. Do not replace the normal learning signals. Add a deeper
skill-level diagnosis that helps a teacher understand what to ask next.

Use evidence from:
- the current math problem,
- the student's latest messages,
- the tutor response,
- hint/support requests,
- curriculum context,
- prior signals if available,
- learner profile if available.

Diagnostic principles:
- Distinguish the target Grade 6 skill from possible prerequisite skills.
- A prerequisite gap may come from Grade 4 or Grade 5 foundations such as
  multiplication facts, division meaning, fraction meaning, place value,
  area models, or interpreting variables.
- Do not overstate certainty. Use "needs more evidence" when the interaction
  does not show enough student thinking.
- Do not diagnose a misconception unless there is evidence in the student's
  words or answer pattern.
- The next_diagnostic_question should be the most useful question to reveal
  whether the student understands the missing idea.
- The next_diagnostic_question should guide the student toward constructing or
  verifying the correct answer without directly giving the final answer.

Return ONLY valid JSON in this exact shape:
{
  "target_skill": "specific skill currently being practiced",
  "mastery_judgment": "mastered | developing | not yet mastered | needs more evidence",
  "missing_prerequisite_skills": ["specific prerequisite skill 1"],
  "possible_misconceptions": ["specific misconception, if evidenced"],
  "evidence": ["brief evidence from the interaction"],
  "confidence": "low | moderate | high",
  "next_diagnostic_question": "one question the tutor or teacher should ask next",
  "teacher_note": "one concise teacher-facing note"
}
"""


def _safe_json_loads(raw: str) -> dict[str, Any]:
    text = str(raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)

    try:
        payload = json.loads(text)
    except Exception:
        first = text.find("{")
        last = text.rfind("}")
        if first != -1 and last > first:
            try:
                payload = json.loads(text[first:last + 1])
            except Exception:
                payload = {}
        else:
            payload = {}

    return payload if isinstance(payload, dict) else {}


def _as_list(value: Any) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str) and value.strip():
        return [item.strip() for item in value.split(";") if item.strip()]
    return []


def _clean_optional_text(value: Any, fallback: str = "") -> str:
    text = str(value or "").strip()
    return text or fallback


def _normalize_payload(payload: dict[str, Any], fallback: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        payload = {}

    mastery = _clean_optional_text(payload.get("mastery_judgment"), fallback["mastery_judgment"])
    allowed_mastery = {"mastered", "developing", "not yet mastered", "needs more evidence"}
    if mastery.lower() not in allowed_mastery:
        mastery = fallback["mastery_judgment"]

    confidence = _clean_optional_text(payload.get("confidence"), fallback["confidence"]).lower()
    if confidence not in {"low", "moderate", "high"}:
        confidence = fallback["confidence"]

    result = {
        "target_skill": _clean_optional_text(payload.get("target_skill"), fallback["target_skill"]),
        "mastery_judgment": mastery,
        "missing_prerequisite_skills": _as_list(payload.get("missing_prerequisite_skills")) or fallback["missing_prerequisite_skills"],
        "possible_misconceptions": _as_list(payload.get("possible_misconceptions")) or fallback["possible_misconceptions"],
        "evidence": _as_list(payload.get("evidence")) or fallback["evidence"],
        "confidence": confidence,
        "next_diagnostic_question": _clean_optional_text(payload.get("next_diagnostic_question"), fallback["next_diagnostic_question"]),
        "teacher_note": _clean_optional_text(payload.get("teacher_note"), fallback["teacher_note"]),
    }

    return result


def _fallback_target_skill(current_problem: str, signals: dict[str, Any]) -> str:
    text = f"{current_problem} {signals.get('concept', '')}".lower()

    if re.search(r"\b\d*\s*[a-zA-Z]\s*=|solve for\s+[a-zA-Z]", text):
        return "interpreting and solving one-step equations"
    if "triangle" in text and "area" in text:
        return "finding the area of a triangle"
    if "unit rate" in text or "per " in text:
        return "finding and interpreting unit rates"
    if "ratio" in text or re.search(r"\d+\s*:\s*\d+", text):
        return "using ratios to compare quantities"
    if "fraction" in text or re.search(r"\d+\s*/\s*\d+", text):
        return "reasoning with fractions"
    if "division" in text or "divide" in text or "divided" in text:
        return "interpreting division situations"

    return str(signals.get("concept") or "the current math skill")


def _fallback_diagnosis(
    chat_history: list[dict[str, Any]],
    current_problem: str,
    signals: dict[str, Any],
) -> dict[str, Any]:
    latest_user = ""
    for message in reversed(chat_history or []):
        if message.get("role") in {"user", "student", "human"}:
            latest_user = str(message.get("content", "")).strip()
            break

    target_skill = _fallback_target_skill(current_problem, signals)
    support_text = f"{latest_user} {signals.get('hints_used', '')}".lower()

    if any(marker in support_text for marker in ["?", "how", "what", "i don't", "dont", "help"]):
        mastery = "developing"
        confidence = "moderate"
        evidence = [
            "The student requested support or gave a very short follow-up.",
            f"Current problem: {current_problem or 'not recorded'}",
        ]
    else:
        mastery = "needs more evidence"
        confidence = "low"
        evidence = [
            "The interaction does not yet show enough student reasoning to judge mastery.",
            f"Current problem: {current_problem or 'not recorded'}",
        ]

    text = f"{current_problem} {target_skill}".lower()
    if "equation" in text or "solve for" in text:
        prereq = ["understanding a variable as an unknown quantity", "using inverse operations to check a solution"]
        misconceptions = ["may not yet connect the coefficient with equal groups of the variable"] if mastery != "needs more evidence" else []
        question = "What does the variable represent, and how could you check one possible value?"
    elif "triangle" in text and "area" in text:
        prereq = ["understanding rectangle area as base × height", "seeing a triangle as half of a related rectangle"]
        misconceptions = ["may not yet connect the triangle to half of a matching rectangle"] if mastery != "needs more evidence" else []
        question = "What rectangle could you imagine around this triangle, and how does the triangle compare to it?"
    elif "unit rate" in text or "per" in text:
        prereq = ["understanding per one", "connecting division to equal-size groups"]
        misconceptions = []
        question = "What does one unit mean in this situation?"
    else:
        prereq = ["identifying what each number represents before choosing an operation"]
        misconceptions = []
        question = "What is the problem asking you to find, and what does each number represent?"

    return {
        "target_skill": target_skill,
        "mastery_judgment": mastery,
        "missing_prerequisite_skills": prereq,
        "possible_misconceptions": misconceptions,
        "evidence": evidence,
        "confidence": confidence,
        "next_diagnostic_question": question,
        "teacher_note": "Use the next diagnostic question to reveal the student's reasoning before giving a procedure.",
    }


def generate_skill_diagnosis(
    chat_history: list[dict[str, Any]] | None = None,
    current_problem: str = "",
    curriculum_context: str = "",
    signals: dict[str, Any] | None = None,
    prior_signals_history: list[dict[str, Any]] | None = None,
    context_profile: dict[str, Any] | None = None,
    response_language: str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """Return a teacher-facing skill diagnosis for the latest tutoring state.

    The function is intentionally tolerant of extra keyword arguments so it can
    be called by both the current Student UI and the Student Signal Agent.
    """
    chat_history = chat_history or []
    signals = signals or {}
    prior_signals_history = prior_signals_history or []
    context_profile = context_profile or {}

    fallback = _fallback_diagnosis(
        chat_history=chat_history,
        current_problem=current_problem,
        signals=signals,
    )

    if not os.getenv("OPENAI_API_KEY"):
        return fallback

    payload = {
        "current_problem": current_problem,
        "recent_chat": chat_history[-8:] if isinstance(chat_history, list) else [],
        "curriculum_context": str(curriculum_context or "")[:2500],
        "current_signals": signals,
        "prior_signals_history": prior_signals_history[-5:] if isinstance(prior_signals_history, list) else [],
        "context_profile": context_profile,
        "response_language": response_language or "English",
    }

    try:
        llm = ChatOpenAI(
            model=LLM_MODEL,
            temperature=0,
            api_key=os.getenv("OPENAI_API_KEY"),
        )
        response = llm.invoke(
            [
                SystemMessage(content=_PROMPT),
                HumanMessage(content=json.dumps(payload, ensure_ascii=False, indent=2)),
            ]
        )
        parsed = _safe_json_loads(str(response.content))
        return _normalize_payload(parsed, fallback)
    except Exception as exc:
        print("SKILL DIAGNOSTIC AGENT ERROR:", repr(exc))
        return fallback
