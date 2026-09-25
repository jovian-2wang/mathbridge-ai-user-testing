import json
import os
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from config import LLM_MODEL
from ai.contextualization import build_language_instruction, enforce_response_language, get_context_profile, normalize_language_preference


_TEACHER_PROMPT = """\
You are the MathBridge Teacher Insight Agent.

Use the student's recent tutoring signals, mastery history, and session data to
generate concise teacher-facing instructional insights.

Rules:
Skill diagnosis rules:
- If current_signals.skill_diagnosis is available, use it as the main evidence for skill mastery, prerequisite gaps, misconceptions, and next instructional moves.
- Distinguish the current target skill from possible prerequisite skills.
- Do not overstate certainty; report the diagnosis confidence.

- Be specific to the student's latest concept and mastery evidence.
- Do not overstate certainty. These are tutoring signals, not formal assessment.
- Do not copy old static insights if they no longer match the current topic.
- Keep language professional and concise.

Teacher recommendation semantics:
- When teacher_plan_context is supplied, it is the authoritative snapshot for
  THIS displayed Teacher Plan. Use its learning_focus, selected_micro_skill_id,
  status/reason, evidence_summary, diagnosis, source_signals, and recent_skill_records.
- In course mode, base all three cards on that selected skill. If historical_selection
  is true, do not replace it with an unrelated latest topic from current_signals.
- Use the recorded amounts of independent/supported work and the student's actual
  responses to decide what support to suggest. Do not invent student performance.
- In general mode, discuss only the saved tutoring topic and responses. Do not
  assign a course/micro-skill, mastery, prerequisite deficit, or STAAR alignment.
  Broad stored mastery values are not evidence of a confirmed gap in this mode.
- Keep action_plan titles EXACTLY Teach Next, Ask Next, and Mini Practice.
  Titles are structural lookup keys. All card bodies are English teacher prose.
- The three action_plan cards are an INSTRUCTIONAL PLAN, not copies of diagnosis
  fields and not generic support reminders.
- ``Teach Next`` must state the specific mathematical course content the teacher
  should teach next. Use the current curriculum/target skill, prerequisite
  evidence, misconception evidence, and learning progression to decide the
  content. Name the actual idea to teach and the key relationship/representation
  to emphasize. Do NOT say "use the tutor's latest question", "provide more
  practice", "review the topic", or merely "ask another question".
- ``Ask Next`` must be one concrete teacher question used AFTER or DURING that
  instruction to check whether the student understands the content named in
  ``Teach Next``. The question must make the student's mathematical reasoning
  visible and must be understandable without seeing the Tutor chat.
- ``Mini Practice`` must describe exactly what the student should practice next:
  give a small practice sequence (normally 2-3 short items/problem types), state
  the mathematical focus of each, and include a progression such as
  guided/represented -> parallel -> independent when appropriate. Do not merely
  say "one parallel problem".
- Keep all three recommendations mutually consistent: Teach Next establishes the
  content, Ask Next checks that content, and Mini Practice rehearses/transfers
  that same content.
- Prefer readable curriculum/topic names over internal IDs alone.
- Recommendations must be grounded in the supplied student/curriculum evidence;
  do not invent an unsupported prerequisite or move to unrelated content.
- Return ONLY valid JSON.

Teacher report language and display rules:
- Write ALL Teacher report text in English, even when the student uses a bilingual
  language mode. The student's language preference is learner context, not the
  display language of this Teacher report. Do not modify that preference.
- Do not add English:, Spanish:, Español:, or Chinese-language sections/prefixes.
- Use plain prose with ordinary spaces and line breaks. Do not use Markdown code
  spans/backticks, code fences, color directives, or LaTeX formatting in report text.
- Write amounts with literal currency signs and keep their units. Use readable
  plain-text mathematics (such as ×, ÷, =, and a/b), not dollar-delimited formulas.
- Preserve every mathematical value, quantity label, and relationship.

Return this exact shape:
{
  "summary": "one sentence summary of the current learning pattern",
  "priority": "one short priority area",
  "action_plan": [
    {"title": "Teach Next", "body": "specific mathematical course content to teach next, including the key idea/relationship/representation to emphasize"},
    {"title": "Ask Next", "body": "one concrete comprehension-check question aligned to Teach Next and understandable without the Tutor chat"},
    {"title": "Mini Practice", "body": "a specific 2-3 item/problem-type practice sequence aligned to Teach Next, with what the student should practice"}
  ],
  "contextualized_teaching_insight": {
    "summary": "one sentence explaining how the learner context should shape instruction",
    "recommended_contexts": ["real-life context 1", "real-life context 2"],
    "support_style": "how the teacher should frame the next explanation",
    "next_teacher_move": "one specific classroom or tutoring move"
  },
  "small_grouping": "suggestion for grouping or differentiation",
  "watch_for": "what the teacher should monitor next"
}

Contextualization rules:
- Use the student's context_profile when available.
- Connect instructional recommendations to learner style, interests, real-world contexts, and learning needs.
- Do not force a hobby/context when it would distract from the math.
- Keep recommendations teacher-actionable, not generic personalization language.
- Tie each recommendation to the diagnosed skill gap, not only to the broad topic.
"""


_PARENT_PROMPT = """\
You are the MathBridge Parent Summary Agent.

Use the student's full supplied ``learning_history_summary`` together with
recent tutoring signals to write a parent-friendly learning-period summary.

The learning_history_summary contains the persisted time range, captured student
questions, and topic coverage for the period. Treat that period-wide history as
the primary evidence. The final/current question is useful context, but it must
not overwrite the broader learning pattern.

The audience is a parent or caregiver, not a math teacher.

Skill diagnosis rules:
- If current_signals.skill_diagnosis is available, translate it into parent-friendly language.
- Do not use harsh diagnostic wording with parents.
- Explain what the child is practicing and what kind of thinking the parent should listen for.

Important rules:
- Keep the headline, focus, what_went_well, and needs_support consistent with
  the WHOLE supplied learning period.
- Summarize the major kinds of questions the student asked across the time
  range; do not reduce the report to the final problem.
- If exact older student questions were not persisted, use only the supplied
  topic-level legacy signals and do not invent wording for those old questions.
- If the recent problem asks how many groups can be made, describe it as
  "figuring out how many groups can be made when each group has the same size,"
  not as "sharing things into equal groups."
- Use the most recent signal only to clarify the latest state within the broader period.
- Translate math concepts into plain language.
  Example:
  "division with whole numbers" -> "figuring out how many equal groups can be made"
  or "sharing a total into equal groups."
- Do not overstate certainty. These are tutoring signals, not a formal assessment.
- Keep the tone warm, calm, and encouraging.
- Avoid sounding like a diagnosis.
- Avoid teacher jargon such as "measurement division", "mastery", "intervention",
  or "misconception" unless explained in simple words.
- The "try_at_home" field must include ONE concrete everyday math question the parent can directly ask.
- The home question must use specific numbers and objects.
- Do not say only "try a similar problem" or "explain one problem"; give the actual problem.
- Do not provide the final answer.
- After the question, add one short parent instruction such as "Ask Alex to explain what each number means before solving."
- The activity should feel like a short everyday conversation, not a worksheet.
- Return ONLY valid JSON.

Contextualized home-practice rules:
- Use context_profile when available, but keep the activity natural for the current math topic.
- Prefer family-friendly everyday contexts: food, shopping, sports, travel, classroom supplies, or the problem's own scenario.
- Do not force a hobby if it distracts from the math.
- The home practice must be short enough for a parent to ask during a normal conversation.
- The suggested_parent_question must include numbers and a question mark.
- The question should NOT include the answer.
- what_to_listen_for should describe the reasoning parents should hear, not just the final answer.

Language mode rules:
- Read context_profile.learner.language_preference from the student record.
- English means all parent-facing text is in English only.
- English/Chinese means every parent-facing text field includes English and Chinese using English: and 中文: sections.
- English/Spanish means every parent-facing text field includes English and Spanish using English: and Español: sections.
- Keep math terms, numbers, units, and skill names clear across languages.

Return this exact shape:
{
  "headline": "one warm sentence about the child's recent learning",
  "learning_period_summary": "2-4 concise sentences summarizing the major questions/topics across the supplied time range",
  "focus_plain_language": "one sentence explaining the main learning themes in parent-friendly language",
  "what_went_well": "specific parent-friendly description of what the child did well",
  "needs_support": "gentle description of what the child is still practicing",
  "try_at_home": "one concrete question a parent can ask the child at home",
  "contextualized_home_practice": {
    "home_context": "short context label, such as shopping, snacks, sports, travel, or classroom supplies",
    "suggested_parent_question": "one concrete parent question with numbers and objects",
    "what_to_listen_for": "what reasoning the parent should listen for",
    "encouragement_prompt": "one sentence parent can say to encourage reasoning",
    "why_this_context": "why this context fits the learner and recent math focus"
  },
  "encouragement": "warm encouragement note",
  "basis": "brief explanation of what recent tutoring data this summary used"
}
"""


def _parse_json(raw_content: str) -> dict[str, Any]:
    cleaned = str(raw_content or "").strip()

    if cleaned.startswith("```"):
        cleaned = re.sub(
            r"^```(?:json)?\s*",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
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


def _compact_student_context(student: dict) -> dict:
    sessions = student.get("sessions") or []
    signals_history = student.get("signals_history") or []
    mastery_history = student.get("mastery_history") or []

    compact_sessions = []
    for session in sessions[-3:]:
        compact_sessions.append(
            {
                "date": session.get("date"),
                "topic": session.get("topic"),
                "engagement": session.get("engagement"),
                "signals": session.get("signals"),
                "mastery_update": session.get("mastery_update"),
            }
        )

    context = {
        "student_id": student.get("student_id"),
        "name": student.get("name"),
        "current_topic": student.get("current_topic"),
        "current_signals": student.get("current_signals") or {},
        "skill_diagnosis": (student.get("current_signals") or {}).get("skill_diagnosis") or {},
        "recent_signals_history": signals_history[-5:],
        "learning_history_summary": student.get("learning_history_summary") or {},
        "mastery": student.get("mastery") or {},
        "recent_mastery_history": mastery_history[-5:],
        "recent_sessions": compact_sessions,
        "weekly_summary": student.get("weekly_summary") or {},
        "context_profile": get_context_profile(student),
    }

    # Teacher-only optional context; Parent callers keep their previous payload.
    if isinstance(student.get("teacher_plan_context"), dict):
        context["teacher_plan_context"] = student["teacher_plan_context"]
    return context


def _student_language_mode(student: dict) -> str:
    profile = get_context_profile(student)
    learner = profile.get("learner", {}) if isinstance(profile, dict) else {}
    return normalize_language_preference(
        learner.get("language_preference", "English")
    )


def _llm_json(
    prompt: str, student: dict, *, report_language: str | None = None,
) -> dict[str, Any]:
    if not os.getenv("OPENAI_API_KEY"):
        return {}

    # Parent keeps the learner's existing language behavior. Teacher explicitly
    # requests English without changing the learner profile or stored preferences.
    language_mode = (
        normalize_language_preference(report_language)
        if report_language is not None else _student_language_mode(student)
    )

    llm = ChatOpenAI(
        model=LLM_MODEL,
        temperature=0.2,
        api_key=os.getenv("OPENAI_API_KEY"),
    )

    context = _compact_student_context(student)

    response = llm.invoke(
        [
            SystemMessage(
                content=(
                    prompt
                    + "\n\nStrict language instruction for this report:\n"
                    + build_language_instruction(language_mode)
                )
            ),
            HumanMessage(
                content=json.dumps(
                    context,
                    ensure_ascii=False,
                    indent=2,
                )
            ),
        ]
    )

    return _parse_json(str(response.content))




def _enforce_strings_in_payload(value: Any, language_mode: str, context_note: str) -> Any:
    """Repair visible report text without translating structural schema labels.

    ``action_plan[*].title`` is an internal routing key used by the Teacher UI
    to locate the fixed Teach Next / Ask Next / Mini Practice cards. Translating
    those titles in bilingual mode breaks the lookup and makes the UI fall back
    to "No ... has been generated yet." Only the student-facing/action body text
    should be localized.
    """
    if language_mode == "English":
        return value

    # Keep Teacher action-plan titles stable for downstream exact matching.
    # Examples: "Teach Next", "Ask Next", "Mini Practice".
    if (
        isinstance(value, str)
        and value.strip()
        and context_note.endswith(".action_plan.title")
    ):
        return value

    if isinstance(value, dict):
        return {
            key: _enforce_strings_in_payload(
                item,
                language_mode,
                f"{context_note}.{key}",
            )
            for key, item in value.items()
        }

    if isinstance(value, list):
        return [
            _enforce_strings_in_payload(
                item,
                language_mode,
                context_note,
            )
            for item in value
        ]

    if isinstance(value, str) and value.strip():
        return enforce_response_language(
            value,
            language_mode,
            context_note=context_note,
        )

    return value

def teacher_report_plain_text(value: Any) -> str:
    """Return Teacher prose, keeping literal money and mathematical characters.

    This is a presentation-only operation: no translation call, mathematical
    rewriting, or modification of learner data. Explicit bilingual sections use
    their English text; unlabelled text is not guessed to be another language.
    """
    text = str(value or "").strip().replace("\r\n", "\n").replace("\r", "\n")
    if not text:
        return ""
    # Unwrap formatting, not the enclosed mathematics or prose.
    text = re.sub(
        r"(?ms)^[ \t]*```(?:[A-Za-z0-9_+.-]+)?[ \t]*\n(.*?)^[ \t]*```[ \t]*(?:\n|$)",
        lambda match: match.group(1), text,
    )
    text = re.sub(r"(`+)(.+?)\1", lambda match: match.group(2), text, flags=re.DOTALL)
    markers = list(re.finditer(
        r"(?<!\w)(?:\*\*)?(English|Español|Espanol|Spanish|中文|Chinese)\s*[:：](?:\*\*)?[ \t]*",
        text, flags=re.IGNORECASE,
    ))
    if markers:
        # Keep any unlabelled leading teacher prose and all English sections.
        parts = [text[:markers[0].start()].strip()]
        for index, marker in enumerate(markers):
            if marker.group(1).casefold() != "english":
                continue
            end = markers[index + 1].start() if index + 1 < len(markers) else len(text)
            parts.append(text[marker.end():end].strip())
        text = "\n\n".join(part for part in parts if part)
        if not text:
            return "An English version of this saved report item is not available."
    # Plain-text rendering must show an actual dollar sign, not a Markdown escape.
    return re.sub(r"\\+\$", "$", text).strip()


def _teacher_report_english_payload(value: Any) -> Any:
    """Clean Teacher report prose only; Parent's recursive localization is unchanged."""
    if isinstance(value, dict):
        return {
            key: item if key in {"title", "generated_by"} else _teacher_report_english_payload(item)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_teacher_report_english_payload(item) for item in value]
    if isinstance(value, str):
        return teacher_report_plain_text(value)
    return value


def generate_teacher_insights(student: dict) -> dict[str, Any]:
    """Generate one insight report for the supplied selected-skill snapshot."""
    stage = "generate"
    try:
        payload = _llm_json(_TEACHER_PROMPT, student, report_language="English")
        stage = "normalize"
        normalized = _normalize_teacher_payload(payload)
        if normalized:
            if not normalized.get("contextualized_teaching_insight"):
                normalized["contextualized_teaching_insight"] = _fallback_contextualized_teacher_insight(student)
            stage = "format_english"
            result = _teacher_report_english_payload(normalized)
            # Source metadata is not prose and must not trigger translation calls.
            result["generated_by"] = "Teacher Insight Agent"
            return result
        print("TEACHER INSIGHT FALLBACK: empty_or_invalid_action_plan", flush=True)
    except Exception as exc:
        # Do not log secrets, prompts, or student responses.
        print(f"TEACHER INSIGHT ERROR: stage={stage} type={type(exc).__name__}", flush=True)

    fallback = _fallback_teacher_insights(student)
    try:
        result = _teacher_report_english_payload(fallback)
    except Exception as exc:
        print(f"TEACHER INSIGHT ERROR: stage=fallback_format type={type(exc).__name__}", flush=True)
        # Preserve the existing usable fallback if report formatting fails.
        result = fallback
    result["generated_by"] = "Fallback teacher summary"
    return result


def generate_parent_summary(student: dict, student_id: str | None = None) -> dict[str, str]:
    """
    Generate a parent-friendly learning summary.

    The agent uses LLM reasoning over recent signals and mastery history. If the
    LLM is unavailable, the function falls back to a deterministic summary.
    """

    try:
        payload = _llm_json(_PARENT_PROMPT, student)
        normalized = _normalize_parent_payload(payload)

        if normalized:
            if not normalized.get("contextualized_home_practice"):
                normalized["contextualized_home_practice"] = (
                    _fallback_contextualized_home_practice(student)
                )
            normalized["generated_by"] = "Parent Summary Agent"
            return _enforce_strings_in_payload(
                normalized,
                _student_language_mode(student),
                "parent summary",
            )

    except Exception:
        pass

    fallback = _fallback_parent_summary(student, student_id=student_id)
    fallback["generated_by"] = "Fallback parent summary"
    return _enforce_strings_in_payload(
        fallback,
        _student_language_mode(student),
        "parent fallback",
    )


def _normalize_teacher_payload(payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        return {}
    action_plan = payload.get("action_plan", [])
    if not isinstance(action_plan, list):
        return {}
    titles = {title.casefold(): title for title in ("Teach Next", "Ask Next", "Mini Practice")}
    actions = {}
    for item in action_plan:
        if not isinstance(item, dict):
            continue
        title_text = str(item.get("title") or "").strip()
        # Recover the exact English heading from a bilingual header, never guess
        # action semantics from list position or an unrelated translated title.
        match = re.search(
            r"(?im)^\s*(?:English:\s*)?(Teach Next|Ask Next|Mini Practice)\s*[:：]?\s*$",
            title_text,
        )
        key = match.group(1).casefold() if match else ""
        body = str(item.get("body") or "").strip()
        if key in titles and body:
            actions.setdefault(key, {"title": titles[key], "body": body})
    if len(actions) != len(titles):
        return {}
    return {
        "summary": str(payload.get("summary") or "").strip(),
        "priority": str(payload.get("priority") or "").strip(),
        "action_plan": [actions[key] for key in titles],
        "contextualized_teaching_insight": _normalize_contextualized_teacher_insight(
            payload.get("contextualized_teaching_insight")
        ),
        "small_grouping": str(payload.get("small_grouping") or "").strip(),
        "watch_for": str(payload.get("watch_for") or "").strip(),
    }


def _normalize_contextualized_teacher_insight(value: Any) -> dict[str, Any]:
    if not isinstance(value, dict):
        return {}

    recommended_contexts = value.get("recommended_contexts", [])
    if isinstance(recommended_contexts, str):
        recommended_contexts = [
            item.strip()
            for item in recommended_contexts.split(",")
            if item.strip()
        ]
    elif not isinstance(recommended_contexts, list):
        recommended_contexts = []

    cleaned_contexts = [
        str(item).strip()
        for item in recommended_contexts[:4]
        if str(item).strip()
    ]

    result = {
        "summary": str(value.get("summary") or "").strip(),
        "recommended_contexts": cleaned_contexts,
        "support_style": str(value.get("support_style") or "").strip(),
        "next_teacher_move": str(value.get("next_teacher_move") or "").strip(),
    }

    if not any(result.values()):
        return {}

    return result


def _fallback_contextualized_teacher_insight(student: dict) -> dict[str, Any]:
    profile = get_context_profile(student)
    learner = profile.get("learner", {})
    contexts = profile.get("real_world_contexts", []) or []
    needs = profile.get("learning_needs", []) or []
    strategy = profile.get("contextualization_strategy", {})

    learning_style = learner.get("learning_style") or []
    if isinstance(learning_style, list):
        learning_style_text = ", ".join(str(item) for item in learning_style if str(item).strip())
    else:
        learning_style_text = str(learning_style)

    context_text = ", ".join(contexts[:3]) or "familiar real-life examples"
    needs_text = ", ".join(needs[:3]) or "the current math topic"
    visual_style = strategy.get("visual_style") or "use diagrams before abstract equations"
    example_style = strategy.get("example_style") or "connect math to real-life scenarios"

    return {
        "summary": (
            f"Use {context_text} to make the next explanation feel relevant while targeting {needs_text}."
        ),
        "recommended_contexts": contexts[:4],
        "support_style": (
            f"Use a {learning_style_text or 'step-by-step'} approach; {visual_style}."
        ),
        "next_teacher_move": (
            f"Frame the next problem with one familiar context, then ask the student to explain the math relationship before computing. {example_style}"
        ),
    }



def _normalize_contextualized_home_practice(value: Any) -> dict[str, str]:
    if not isinstance(value, dict):
        return {}

    result = {
        "home_context": str(value.get("home_context") or "").strip(),
        "suggested_parent_question": str(
            value.get("suggested_parent_question") or ""
        ).strip(),
        "what_to_listen_for": str(
            value.get("what_to_listen_for") or ""
        ).strip(),
        "encouragement_prompt": str(
            value.get("encouragement_prompt") or ""
        ).strip(),
        "why_this_context": str(value.get("why_this_context") or "").strip(),
    }

    # The parent question should be concrete enough for a family to use.
    question = result["suggested_parent_question"]
    if _try_at_home_is_too_vague(question):
        return {}

    if not result["home_context"]:
        result["home_context"] = "everyday math"

    if not result["what_to_listen_for"]:
        result["what_to_listen_for"] = (
            "Listen for whether the child explains what each number means before calculating."
        )

    if not result["encouragement_prompt"]:
        result["encouragement_prompt"] = (
            "Praise the explanation process, not just the final answer."
        )

    if not result["why_this_context"]:
        result["why_this_context"] = (
            "This home practice uses recent tutoring signals and the learner context profile."
        )

    return result

def _try_at_home_is_too_vague(text: str) -> bool:
    lowered = str(text or "").lower()

    vague_phrases = (
        "one similar problem",
        "a similar problem",
        "explain one problem",
        "practice a problem",
        "try a problem",
    )

    has_question = "?" in lowered
    has_number = bool(re.search(r"\d+", lowered))

    return (
        any(phrase in lowered for phrase in vague_phrases)
        or not has_question
        or not has_number
    )




def _normalize_parent_payload(payload: dict[str, Any]) -> dict[str, str]:
    required = [
        "headline",
        "what_went_well",
        "needs_support",
        "try_at_home",
        "encouragement",
        "basis",
    ]

    if not isinstance(payload, dict):
        return {}

    result = {}

    for key in required:
        value = str(payload.get(key) or "").strip()
        if not value:
            return {}
        if key == "try_at_home" and _try_at_home_is_too_vague(value):
            return {}
        
        result[key] = value
    period_summary = str(
        payload.get("learning_period_summary") or ""
    ).strip()
    if period_summary:
        result["learning_period_summary"] = period_summary

    focus = str(payload.get("focus_plain_language") or "").strip()
    if focus:
        result["focus_plain_language"] = focus

    home_practice = _normalize_contextualized_home_practice(
        payload.get("contextualized_home_practice")
    )
    if home_practice:
        result["contextualized_home_practice"] = home_practice

    return result


def _fallback_teacher_insights(student: dict) -> dict[str, Any]:
    """Use the displayed skill/evidence; do not invent a mathematical diagnosis."""
    context = student.get("teacher_plan_context")
    if not isinstance(context, dict):
        return _legacy_fallback_teacher_insights(student)

    course = context.get("mode") == "course"
    name = str(student.get("name") or "The student")
    target = str(context.get("learning_focus") or "the recorded tutoring topic").strip()
    target = target.rstrip(". ")
    evidence = context.get("evidence_summary") or {}
    diagnosis = context.get("diagnosis") or {} if course else {}
    source = context.get("source_signals") or {}
    status = str(context.get("status") or "").strip()
    reason = str(context.get("status_reason") or "").strip()

    if course:
        snapshot = (
            f"Recorded for this skill: {evidence.get('attempts', 0)} explicit attempts, "
            f"{evidence.get('correct', 0)} correct, {evidence.get('incorrect', 0)} incorrect; "
            f"{evidence.get('independent_correct', 0)} independent correct and "
            f"{evidence.get('supported', 0)} supported interactions."
        )
        if not evidence.get("attempts"):
            snapshot += " No explicit scored attempt is available; support use alone is not a diagnosis."
    else:
        snapshot = (
            f"{context.get('history_count', 0)} saved tutoring records are available. "
            "They are not linked here to a reviewed course skill."
        )

    next_move = str(diagnosis.get("specific_teacher_action") or "").strip()
    question = str(diagnosis.get("next_diagnostic_question") or "").strip()
    practice = str(diagnosis.get("practice_task") or "").strip()
    if not next_move:
        next_move = (
            "Begin with the student's saved explanation and model one step before "
            "asking the student to continue independently."
        )
    if not question:
        question = (
            f"For {target}, what do the quantities mean, and why does your first step work?"
        )
    if not practice:
        if evidence.get("independent_correct", 0):
            practice = (
                "Use one independent problem on the same learning focus, then one "
                "application in a different context. Review a represented example only if needed."
            )
        else:
            practice = (
                "Use one guided example, a similar item for the student to finish, and "
                "one independent item on the same learning focus."
            )
    uncertainty = reason or (status if course else "No course-level diagnosis is assigned.")
    watch = (
        f"For {target}, check whether the next response explains the method without "
        "additional support. Compare it with this record: " + snapshot
    )
    last_message = str(source.get("student_message") or "").strip()
    if last_message:
        watch += f" The latest relevant saved response was: {last_message[:400]}"

    profile = get_context_profile(student)
    contexts = profile.get("interests") or profile.get("real_world_contexts") or []
    if isinstance(contexts, str):
        contexts = [contexts]
    contexts = [str(value).strip() for value in contexts if str(value).strip()][:3]
    contextualized = {
        "summary": f"Keep any context adaptation focused on {target}.",
        "recommended_contexts": contexts,
        "support_style": "Use the support preferences in the supplied learner profile.",
        "next_teacher_move": f"Teach {target}. {next_move}",
    }
    return {
        "summary": f"{name}: {target}. {uncertainty} {snapshot}",
        "priority": f"{target}. {uncertainty}",
        "action_plan": [
            {"title": "Teach Next", "body": f"Teach {target}. {next_move} {snapshot}"},
            {"title": "Ask Next", "body": question},
            {"title": "Mini Practice", "body": f"Practice {target}. {practice}"},
        ],
        "contextualized_teaching_insight": contextualized,
        "small_grouping": (
            f"Consider a short group focused on {target} for {name}; "
            "verify other students' records before choosing peers."
        ),
        "watch_for": watch,
    }


def _legacy_fallback_teacher_insights(student: dict) -> dict[str, Any]:
    name = student.get("name", "The student")
    signals = student.get("current_signals") or {}
    topic = (
        signals.get("concept")
        or student.get("current_topic")
        or "the current topic"
    )
    diagnosis = signals.get("skill_diagnosis") or {}
    target_skill = diagnosis.get("target_skill") or topic
    mastery_judgment = diagnosis.get("mastery_judgment") or "not yet determined"
    diagnostic_question = diagnosis.get("next_diagnostic_question") or (
        "Ask the student to explain what each number in the problem means before solving."
    )
    teacher_action = diagnosis.get("specific_teacher_action") or (
        "Have the student label the quantities in the problem before choosing a procedure."
    )
    practice_task = diagnosis.get("practice_task") or (
        "Give one parallel problem and ask the student to explain the quantities before calculating."
    )
    missing_prereqs = diagnosis.get("missing_prerequisite_skills") or []
    misconceptions = diagnosis.get("possible_misconceptions") or []
    grade_gap = diagnosis.get("grade_level_of_gap") or "needs more evidence"
    confidence = diagnosis.get("confidence") or "low"

    if isinstance(missing_prereqs, list) and missing_prereqs:
        prereq_text = "; ".join(str(item) for item in missing_prereqs[:3])
    else:
        prereq_text = "No prerequisite gap has enough evidence yet."

    if isinstance(misconceptions, list) and misconceptions:
        watch_text = "; ".join(str(item) for item in misconceptions[:3])
    else:
        watch_text = "Watch whether the student can explain the relationship before computing."

    return {
        "summary": (
            f"{name}'s latest target skill is {target_skill}; current diagnostic judgment: "
            f"{mastery_judgment} with {confidence} confidence."
        ),
        "priority": (
            f"Focus on {target_skill}. Possible gap level: {grade_gap}. "
            f"Prerequisite to check: {prereq_text}"
        ),
        "action_plan": [
            {
                "title": "Teach Next",
                "body": (
                    f"Teach {target_skill}. "
                    + (
                        f"Address the supported prerequisite content first: {prereq_text}. "
                        "Then reconnect that foundation to the current target skill."
                        if isinstance(missing_prereqs, list) and missing_prereqs
                        else
                        "Emphasize the mathematical meaning and representation before moving to a procedure."
                    )
                ),
            },
            {
                "title": "Ask Next",
                "body": (
                    f"After teaching {target_skill}, ask the student to explain or "
                    "demonstrate the key relationship independently and justify why it works."
                ),
            },
            {
                "title": "Mini Practice",
                "body": (
                    f"Practice {target_skill} with 3 short tasks: "
                    "1) one guided/represented example, "
                    "2) one parallel problem with different numbers or context, and "
                    "3) one independent transfer problem."
                ),
            },
        ],
        "contextualized_teaching_insight": _fallback_contextualized_teacher_insight(student),
        "small_grouping": (
            f"Group {name} with students who need to verbalize the same underlying skill before calculation: {target_skill}."
        ),
        "watch_for": watch_text,
    }



def _fallback_contextualized_home_practice(student: dict) -> dict[str, str]:
    profile = get_context_profile(student)
    name = student.get("name", "your child")
    signals = student.get("current_signals") or {}
    topic = str(
        signals.get("concept")
        or student.get("current_topic")
        or "the current math topic"
    ).lower()

    contexts = profile.get("real_world_contexts") or []
    context = contexts[0] if contexts else "everyday math"

    if "unit rate" in topic or "rate" in topic:
        question = "If 4 packs of snacks cost $12, how much does one pack cost?"
        listen = (
            "Listen for dividing the total cost by the number of packs and naming the unit, such as dollars per pack."
        )
        home_context = "shopping / snacks"
    elif "ratio" in topic:
        question = "If there are 2 red game pieces for every 3 blue game pieces, what does 2 to 3 compare?"
        listen = (
            "Listen for explaining the two quantities being compared, not just reading the numbers."
        )
        home_context = "games / objects"
    elif "fraction" in topic:
        question = "If a recipe uses 3/4 cup of flour and you make half the recipe, what amount of flour would you think about?"
        listen = (
            "Listen for using the fraction meaning and explaining the parts before calculating."
        )
        home_context = "food / recipe"
    elif "division" in topic:
        question = "If 24 stickers are shared equally into 6 groups, how many stickers go in each group?"
        listen = (
            "Listen for explaining the total, the number of groups, and what one group means."
        )
        home_context = "stickers / sharing"
    else:
        question = "If 5 notebooks cost $15, how much does one notebook cost?"
        listen = (
            "Listen for identifying what each number means and choosing an operation before calculating."
        )
        home_context = context

    return {
        "home_context": home_context,
        "suggested_parent_question": question,
        "what_to_listen_for": listen,
        "encouragement_prompt": (
            f"Tell {name}: I like how you explained your thinking before focusing on the answer."
        ),
        "why_this_context": (
            "This activity connects the latest learning focus with a familiar everyday situation from the learner context profile."
        ),
    }

def _fallback_parent_summary(
    student: dict,
    student_id: str | None = None,
) -> dict[str, str]:
    name = student.get("name", (student_id or "student").capitalize())
    signals = student.get("current_signals") or {}

    topic = (
        signals.get("concept")
        or student.get("current_topic")
        or "the current math topic"
    )

    history = student.get("learning_history_summary") or {}
    coverage = history.get("coverage") if isinstance(history, dict) else []
    coverage = coverage if isinstance(coverage, list) else []

    period_topics = [
        str(item.get("topic") or "").strip()
        for item in coverage[:5]
        if isinstance(item, dict)
        and str(item.get("topic") or "").strip()
    ]

    home_practice = _fallback_contextualized_home_practice(student)

    return {
        "headline": (
            f"{name} recently worked across "
            f"{', '.join(period_topics) if period_topics else topic}."
        ),
        "learning_period_summary": (
            "Recent learning covered "
            + (
                ", ".join(period_topics)
                if period_topics
                else topic
            )
            + "."
        ),
        "focus_plain_language": (
            "The recent focus includes "
            + (
                ", ".join(period_topics)
                if period_topics
                else topic
            )
            + " in parent-friendly, step-by-step practice."
        ),
        "what_went_well": (
            f"{name} participated in a tutoring session and practiced explaining math steps."
        ),
        "needs_support": (
            "The AI parent summary is currently unavailable, so this is a brief fallback "
            "based only on saved tutoring signals."
        ),
        "try_at_home": (
            f"{home_practice['suggested_parent_question']} "
            f"Ask {name} to explain what each number means before solving."
        ),
        "contextualized_home_practice": home_practice,
        "encouragement": (
            f"Keep encouraging {name} to explain their thinking step by step."
        ),
        "basis": (
            "This fallback summary used the latest saved topic, tutoring signals, "
            "and learner context profile. It is not a full AI-generated parent report."
        ),
    }

