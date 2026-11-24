import json
import os
import re
from typing import Any
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from config import LLM_MODEL, LLM_TEMPERATURE
from ai.contextualization import build_language_instruction, enforce_response_language, normalize_language_preference



_PROMPT = """\
You are the MathBridge Socratic Hint Agent.

Your job is to give ONE useful next hint for a Grade 6 math student.

Core principle:
A Socratic hint is not question-only. When a student asks for help, teach one
small piece of useful math knowledge first, then give the student one next
thinking step or question.

Use this student-facing structure when appropriate:
1. Knowledge/support: one or two short sentences explaining the relevant idea,
   relationship, meaning, or rule.
2. Example when useful: for hint levels 0-3, usually include one very short
   parallel example introduced with "For example," when it helps make the idea
   concrete. Use different/simpler numbers and never solve the student's exact problem.
3. Your turn: exactly one question or concrete next action that asks the
   student to apply the support to the current problem.

Rules:
- Do not give the final answer in early hints.
- Do not respond with only a vague question such as "what operation should you use?"
  when the student has already asked for help.
- Give enough information that the student learns something from the hint.
- Use the actual problem, recent chat, curriculum context, and hint level.
- Choose the strategy from the mathematics in context; do not force one fixed strategy.
- Do not use a hard-coded definition table or topic-to-script mapping.

Knowledge-support rules:
- The knowledge sentence may explain a concept, quantity meaning, relationship,
  formula, representation, or strategy that is relevant to the current step.
- Keep it focused: teach ONE idea at a time.
- If curriculum context provides approved wording or facts, preserve them.
- Do not invent curriculum facts, quantities, or a representation that the
  provided context does not support.
- If the student already demonstrated that idea, do not repeat it; give a more
  actionable next step instead.
- Knowledge support must help the current reasoning step, not become a mini lecture.

Diagnostic hinting rules:
- A hint can still gather evidence about the student's thinking, but diagnosis
  should not crowd out teaching support.
- If skill_diagnosis.next_diagnostic_question is supplied, use it as the final
  question only if it is still relevant and the student has not answered it.
- Do not expose teacher-facing diagnostic wording.
- Do not infer or announce a misconception from one response.

Concept / relationship rules:
- On an early hint, briefly explain the key idea before asking the student to use it.
- When a standard relationship or formula is genuinely needed, state only the
  one relevant relationship.
- If stating a formula would reveal the final answer, state the conceptual
  relationship instead and let the student perform the next step.

Example scaffold rules:
- Do not force an example when the student already understands the idea or when
  an example would be redundant.
- On early/middle hints (levels 0-3), prefer one short example when it makes an
  abstract rule or relationship easier for a Grade 6 student to see.
- Keep it to one sentence with simpler or parallel numbers.
- It must demonstrate the same reasoning pattern without solving the exact problem.

Hint-level behavior:
- hint_level 0-1: usually give a short concept/meaning/relationship explanation,
  then ask one application question.
- hint_level 2: give a more actionable strategy or relationship, then ask the
  student to carry out one step.
- hint_level 3: give stronger scaffold support and connect to a representation
  when one is already available in context; do not invent a new visual contract.
- hint_level 4: model or explain part of the reasoning, while leaving a meaningful
  step for the student.
- hint_level 5: give the clearest explanation needed for learning; if the tutoring
  workflow permits answer review, explain why the result follows rather than
  merely stating it.

If the student has already attempted an answer:
- Respond to what they tried.
- Teach the smallest missing idea that would help them revise or check it.
- Then ask one next question or action.
- Do not restart from a generic definition unless their response shows that the
  definition itself is the issue.

Contextualization rules:
- Use contextualization only when it naturally improves understanding.
- Keep the mathematical structure and curriculum objective unchanged.

Style rules:
- Friendly, natural, and instructional; avoid robotic one-line replies.
- Usually 3-5 short sentences for a help/hint response: one teaching idea, an
  optional short example, then one application question/action.
- Avoid a chain of multiple questions.
- End with exactly one question or concrete next action.
- The visible hint should contain at least one explanatory/support sentence
  before the final question when the student is asking for help.

Language mode rules:
- Follow response_language.
- English means English only.
- English/Chinese means both English and Chinese using:
  English: ...
  中文: ...
- English/Spanish means both English and Spanish using:
  English: ...
  Español: ...
- Keep numbers, variables, equations, fractions, and units unchanged across languages.

Return ONLY valid JSON.

Return this JSON shape:
{
  "hint": "student-facing knowledge/support + optional example + one final question/action",
  "strategy": "brief name of the chosen support strategy",
  "reveals_final_answer": false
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


def _fallback_hint(current_problem: str) -> str:
    return (
        "Let's identify what the numbers mean first. "
        "For example, in a sharing or grouping problem, one number tells the total and another tells the group size or number of groups. "
        "Which number in your problem is the total?"
    )

def _parse_json_response(raw_content: str) -> dict[str, Any]:
    cleaned = str(raw_content or "").strip()

    if cleaned.startswith("```"):
        cleaned = re.sub(
            r"^```(?:json)?\s*",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(r"\s*```$",
                         "",
                         cleaned)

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




def generate_socratic_hint(
    current_problem: str = "",
    student_request: str | int = "",
    hint_level: int = 0,
    recent_chat: list[dict[str, Any]] | None = None,
    curriculum_context: str = "",
    contextualization_context: str = "",
    response_language: str | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    """
    LLM-powered Socratic hint agent.

    This version is intentionally compatible with older tutor_chain calls, such as:
      generate_socratic_hint(problem_text, hint_level, recent_chat=...)
      generate_socratic_hint(problem_text, student_request, hint_level=...)
    """

    # Compatibility: sometimes tutor_chain passes hint_level as the second positional arg.
    if isinstance(student_request, int):
        hint_level = student_request
        student_request = ""

    problem_text = str(
        current_problem
        or kwargs.get("problem_text", "")
        or kwargs.get("latest_user_text", "")
    ).strip()

    request_text = str(
        student_request
        or kwargs.get("student_request", "")
        or kwargs.get("user_text", "")
    ).strip()

    recent_chat = recent_chat or kwargs.get("history", []) or []
    contextualization_context = str(
        contextualization_context
        or kwargs.get("contextualization_context", "")
        or ""
    ).strip()

    skill_diagnosis = kwargs.get("skill_diagnosis") or {}
    if not isinstance(skill_diagnosis, dict):
        skill_diagnosis = {}

    diagnostic_question = str(
        skill_diagnosis.get("next_diagnostic_question") or ""
    ).strip()

    language_mode = normalize_language_preference(
        response_language or kwargs.get("response_language") or "English"
    )

    fallback_question = (
        diagnostic_question
        or "What does the unknown in this problem stand for?"
    )
    fallback = {
        "hint": (
            "A useful first step is to connect each number or variable to what it represents "
            "before choosing a procedure. That helps you choose a relationship for the math. "
            + fallback_question
        ),
        "strategy": "knowledge-plus-next-step fallback",
        "reveals_final_answer": False,
    }

    if not os.getenv("OPENAI_API_KEY"):
        fallback["hint"] = enforce_response_language(
            fallback["hint"],
            language_mode,
            context_note="hint fallback",
        )
        return fallback

    payload = {
        "current_problem": problem_text,
        "student_request": request_text,
        "hint_level": hint_level,
        "recent_chat": recent_chat[-6:] if isinstance(recent_chat, list) else [],
        "curriculum_context": str(curriculum_context or "")[:2000],
        "contextualization_context": contextualization_context[:2500],
        "response_language": language_mode,
        "language_instruction": build_language_instruction(language_mode),
        "skill_diagnosis": skill_diagnosis,
        "instruction": (
            "Generate the next useful Socratic micro-teaching hint. "
            "Do not make the hint question-only. Teach one small relevant idea, relationship, "
            "meaning, formula, or strategy first; optionally give one short parallel example; "
            "then end with exactly one question or concrete next action for the student. "
            "Use the actual problem and recent reasoning. "
            "Preserve curriculum-grounded facts when curriculum context is present. "
            "Do not solve the exact problem too early or invent curriculum facts. "
            "Adapt the amount of support to hint_level."
        ),
    }

    try:
        llm = ChatOpenAI(
            model=LLM_MODEL,
            temperature=LLM_TEMPERATURE,
            api_key=os.getenv("OPENAI_API_KEY"),
        )

        response = llm.invoke(
            [
                SystemMessage(content=_PROMPT),
                HumanMessage(
                    content=json.dumps(
                        payload,
                        ensure_ascii=False,
                        indent=2,
                    )
                ),
            ]
        )

        parsed = _parse_json_response(str(response.content))

        hint = str(parsed.get("hint", "")).strip()

        if not hint:
            fallback["hint"] = enforce_response_language(
                fallback["hint"],
                language_mode,
                context_note="hint fallback",
            )
            return fallback

        hint = enforce_response_language(
            hint,
            language_mode,
            context_note="Socratic hint",
        )

        return {
            "hint": hint,
            "strategy": str(parsed.get("strategy", "LLM Socratic scaffold")).strip(),
            "reveals_final_answer": bool(parsed.get("reveals_final_answer", False)),
        }

    except Exception as exc:
        print("HINT AGENT ERROR:", repr(exc))
        fallback["hint"] = enforce_response_language(
            fallback["hint"],
            language_mode,
            context_note="hint error fallback",
        )
        return fallback