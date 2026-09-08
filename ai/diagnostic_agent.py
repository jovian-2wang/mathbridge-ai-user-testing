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
skill-level diagnosis that helps a teacher understand exactly what to ask next
and what to teach next.

Use evidence from:
- the current math problem,
- the student's latest messages and answer attempts,
- the tutor response,
- hint/support requests,
- curriculum context,
- prior signals if available,
- learner profile if available.

Diagnostic principles:
- Distinguish the target Grade 6 skill from possible prerequisite skills.
- A prerequisite gap may come from Grade 4 or Grade 5 foundations such as
  multiplication facts, division meaning, fraction meaning, place value,
  area models, proportional reasoning foundations, or interpreting variables.
- Identify whether the observed issue is about:
  1) concept meaning,
  2) procedure fluency,
  3) representation/modeling,
  4) reading the quantities in a word problem,
  5) prerequisite skill recall.
- Do not overstate certainty.
- Repeated hint, explanation, visual, vocabulary, or concept-support requests
  tied to the same math skill ARE learning evidence. If the student repeatedly
  needs support and there is no independent successful response yet, classify
  the skill as "developing", not "needs more evidence".
- Use "needs more evidence" only when there is neither a clear answer outcome
  nor a meaningful support pattern that describes the student's current state.
- Never return "not yet classified", "not classified", "unknown", or
  "not_assigned" as a mastery judgment.
- Do not diagnose a misconception unless there is evidence in the student's
  words, answer attempt, repeated question, or answer pattern.
- When an answer is incorrect, explain what that error suggests about the
  underlying skill, not just that the answer is wrong.
- The next_diagnostic_question should be the most useful question to reveal
  whether the student understands the missing idea.
- The next_diagnostic_question should guide the student toward constructing or
  verifying the correct answer without directly giving the final answer.
- The specific_teacher_action must be concrete enough for a teacher to use in
  class tomorrow. Avoid generic advice such as "provide more practice".
- The practice_task should be a short mini-activity or paired problem type that
  targets the diagnosed gap.
- For grade_level_of_gap, never combine Grade 4 and Grade 5. Choose Grade 4 or
  Grade 5 only when the curriculum/prerequisite evidence supports that exact
  grade. Otherwise keep the issue at the Grade 6 target skill or say that more
  prerequisite evidence is needed.

Return ONLY valid JSON in this exact shape:
{
  "target_skill": "specific skill currently being practiced",
  "mastery_judgment": "mastered | developing | not yet mastered | needs more evidence",
  "grade_level_of_gap": "Grade 6 target skill | Grade 5 prerequisite | Grade 4 prerequisite | needs more evidence",
  "diagnostic_focus": "concept meaning | procedure fluency | representation/modeling | word-problem quantities | prerequisite recall | needs more evidence",
  "missing_prerequisite_skills": ["specific prerequisite skill 1"],
  "possible_misconceptions": ["specific misconception, if evidenced"],
  "evidence": ["brief evidence from the interaction"],
  "confidence": "low | moderate | high",
  "next_diagnostic_question": "one question the tutor or teacher should ask next",
  "specific_teacher_action": "one concrete teacher move based on the evidence",
  "practice_task": "one short practice task or mini-activity",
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

    allowed_focus = {
        "concept meaning",
        "procedure fluency",
        "representation/modeling",
        "word-problem quantities",
        "prerequisite recall",
        "needs more evidence",
    }
    diagnostic_focus = _clean_optional_text(
        payload.get("diagnostic_focus"),
        fallback.get("diagnostic_focus", "needs more evidence"),
    )
    if diagnostic_focus.lower() not in allowed_focus:
        diagnostic_focus = fallback.get("diagnostic_focus", "needs more evidence")

    raw_grade_gap = _clean_optional_text(
        payload.get("grade_level_of_gap"),
        fallback.get("grade_level_of_gap", "needs more evidence"),
    )
    allowed_grade_gaps = {
        "grade 6 target skill": "Grade 6 target skill",
        "grade 5 prerequisite": "Grade 5 prerequisite",
        "grade 4 prerequisite": "Grade 4 prerequisite",
        "needs more evidence": "needs more evidence",
    }
    grade_level_of_gap = allowed_grade_gaps.get(
        raw_grade_gap.casefold(),
        "needs more evidence",
    )

    result = {
        "target_skill": _clean_optional_text(payload.get("target_skill"), fallback["target_skill"]),
        "mastery_judgment": mastery,
        "grade_level_of_gap": grade_level_of_gap,
        "diagnostic_focus": diagnostic_focus,
        "missing_prerequisite_skills": _as_list(payload.get("missing_prerequisite_skills")) or fallback["missing_prerequisite_skills"],
        "possible_misconceptions": _as_list(payload.get("possible_misconceptions")) or fallback["possible_misconceptions"],
        "evidence": _as_list(payload.get("evidence")) or fallback["evidence"],
        "confidence": confidence,
        "next_diagnostic_question": _clean_optional_text(payload.get("next_diagnostic_question"), fallback["next_diagnostic_question"]),
        "specific_teacher_action": _clean_optional_text(
            payload.get("specific_teacher_action"),
            fallback.get("specific_teacher_action", "Ask the next diagnostic question before giving a procedure."),
        ),
        "practice_task": _clean_optional_text(
            payload.get("practice_task"),
            fallback.get("practice_task", "Give one parallel problem and ask the student to explain the quantities before solving."),
        ),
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
        grade_gap = "needs more evidence"
        focus = "concept meaning"
        action = "Ask the student to explain what the variable and coefficient represent before applying inverse operations."
        task = "Give two one-step equations with tape diagrams and ask the student to label the unknown before solving."
    elif "triangle" in text and "area" in text:
        prereq = ["understanding rectangle area as base × height", "seeing a triangle as half of a related rectangle"]
        misconceptions = ["may not yet connect the triangle to half of a matching rectangle"] if mastery != "needs more evidence" else []
        question = "What rectangle could you imagine around this triangle, and how does the triangle compare to it?"
        grade_gap = "needs more evidence"
        focus = "representation/modeling"
        action = "Have the student draw the matching rectangle first, then shade the triangle as one half of it."
        task = "Use three base-height pairs and ask the student to find the rectangle area first, then reason about half."
    elif "ratio" in text or ":" in text:
        prereq = ["identifying the two quantities being compared", "understanding part-to-part versus part-to-whole comparisons"]
        misconceptions = ["may compare the first two numbers in a story before checking what the question asks"] if mastery != "needs more evidence" else []
        question = "Which two quantities is the question asking you to compare before you simplify the ratio?"
        grade_gap = "needs more evidence"
        focus = "word-problem quantities"
        action = "Before simplifying, ask the student to underline the two quantities being compared and say whether the second quantity is another part or the total."
        task = "Give paired ratio prompts using the same numbers: one asks part-to-part and one asks part-to-total; have the student explain why the ratio changes."
    elif "unit rate" in text or "per" in text:
        prereq = ["understanding per one", "connecting division to equal-size groups"]
        misconceptions = []
        question = "What does one unit mean in this situation?"
        grade_gap = "needs more evidence"
        focus = "concept meaning"
        action = "Ask the student to name the one-unit quantity before calculating."
        task = "Use a price-per-one or pages-per-day problem and ask the student to state the unit rate sentence in words."
    else:
        prereq = ["identifying what each number represents before choosing an operation"]
        misconceptions = []
        question = "What is the problem asking you to find, and what does each number represent?"
        grade_gap = "needs more evidence"
        focus = "needs more evidence"
        action = "Ask the student to restate the problem in their own words and label each number before choosing a strategy."
        task = "Use one similar problem and require a quantity-label step before any calculation."

    return {
        "target_skill": target_skill,
        "mastery_judgment": mastery,
        "grade_level_of_gap": grade_gap,
        "diagnostic_focus": focus,
        "missing_prerequisite_skills": prereq,
        "possible_misconceptions": misconceptions,
        "evidence": evidence,
        "confidence": confidence,
        "next_diagnostic_question": question,
        "specific_teacher_action": action,
        "practice_task": task,
        "teacher_note": "Use the next diagnostic question to reveal the student's reasoning before giving a procedure.",
    }



def classify_persisted_skill_state(
    diagnosis: dict[str, Any] | None,
    evidence_summary: dict[str, Any] | None,
) -> dict[str, str]:
    """Return one teacher-facing diagnosis state from persisted evidence.

    Internal runtime placeholders such as ``not_yet_classified`` are never
    returned to the teacher.

    The status vocabulary is intentionally small:
    - Mastered
    - Needs Support
    - Needs More Evidence
    - Independent Evidence
    - Missing Math 5 Prerequisite
    - Missing Math 4 Foundation
    """
    diagnosis = diagnosis if isinstance(diagnosis, dict) else {}
    evidence = evidence_summary if isinstance(evidence_summary, dict) else {}

    missing = _as_list(diagnosis.get("missing_prerequisite_skills"))
    grade_blob = " ".join([
        str(diagnosis.get("grade_level_of_gap") or ""),
        str(diagnosis.get("prerequisite_level") or ""),
        str(diagnosis.get("diagnosed_prerequisite_grade") or ""),
        *missing,
    ]).casefold()

    has_g4 = bool(re.search(r"\bgrade\s*4\b|\bmath\s*4\b|\bg4\.", grade_blob))
    has_g5 = bool(re.search(r"\bgrade\s*5\b|\bmath\s*5\b|\bg5\.", grade_blob))

    if has_g4 and not has_g5:
        return {
            "status": "Missing Math 4 Foundation",
            "reason": "the saved diagnosis explicitly identifies a Math 4 foundation gap",
        }

    if has_g5 and not has_g4:
        return {
            "status": "Missing Math 5 Prerequisite",
            "reason": "the saved diagnosis explicitly identifies a Math 5 prerequisite gap",
        }

    mastery = str(
        diagnosis.get("mastery_judgment")
        or diagnosis.get("mastery_status")
        or ""
    ).strip().casefold()

    attempts = int(evidence.get("attempts") or 0)
    incorrect = int(evidence.get("incorrect") or 0)
    independent = int(evidence.get("independent_correct") or 0)
    supported = int(evidence.get("supported") or 0)
    tutoring_turns = int(evidence.get("tutoring_turns") or 0)

    if mastery == "mastered":
        saved_evidence = _as_list(diagnosis.get("evidence"))
        return {
            "status": "Mastered",
            "reason": (
                saved_evidence[0]
                if saved_evidence
                else "the saved Diagnostic Agent judgment marks this skill as mastered"
            ),
        }

    # Repeated support is meaningful evidence and should never display as
    # "Not Yet Classified".
    if supported > 0 and independent == 0:
        return {
            "status": "Needs Support",
            "reason": (
                f"{supported} support interaction"
                f"{'' if supported == 1 else 's'} "
                f"{'was' if supported == 1 else 'were'} recorded for this "
                "micro-skill, with no independent correct response recorded yet"
            ),
        }

    if mastery in {"developing", "not yet mastered"}:
        saved_evidence = _as_list(diagnosis.get("evidence"))
        return {
            "status": "Needs Support",
            "reason": (
                saved_evidence[0]
                if saved_evidence
                else "the saved diagnosis shows the student still needs guided practice"
            ),
        }

    if incorrect > 0:
        return {
            "status": "Needs More Evidence",
            "reason": (
                f"{incorrect} incorrect answer attempt"
                f"{'' if incorrect == 1 else 's'} "
                f"{'was' if incorrect == 1 else 'were'} recorded; another "
                "response is needed to identify whether the difficulty is "
                "conceptual, procedural, or prerequisite-related"
            ),
        }

    if independent > 0:
        return {
            "status": "Independent Evidence",
            "reason": (
                f"{independent} independent correct response"
                f"{'' if independent == 1 else 's'} "
                f"{'was' if independent == 1 else 'were'} recorded without "
                "instructional support; the saved diagnosis has not yet marked "
                "the skill as Mastered"
            ),
        }

    if mastery == "needs more evidence":
        saved_evidence = _as_list(diagnosis.get("evidence"))
        return {
            "status": "Needs More Evidence",
            "reason": (
                saved_evidence[0]
                if saved_evidence
                else "the saved diagnosis needs another student response before a stronger judgment"
            ),
        }

    if tutoring_turns > 0:
        return {
            "status": "Needs More Evidence",
            "reason": (
                f"{tutoring_turns} tutoring turn"
                f"{'' if tutoring_turns == 1 else 's'} "
                f"{'is' if tutoring_turns == 1 else 'are'} recorded for this "
                "micro-skill, but no explicit answer result is available yet"
            ),
        }

    if attempts > 0:
        return {
            "status": "Needs More Evidence",
            "reason": "answer activity is recorded, but the saved evidence does not yet support a stronger diagnosis",
        }

    return {
        "status": "Needs More Evidence",
        "reason": "no student answer or support behavior has been recorded for this micro-skill yet",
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
