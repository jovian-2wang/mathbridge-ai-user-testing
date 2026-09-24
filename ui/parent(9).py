import html
import json
import os
import re
from datetime import datetime
from typing import Any

import streamlit as st
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from ai.contextualization import build_language_instruction, normalize_language_preference
from ai.insights import generate_parent_summary
from config import LLM_MODEL
from memory.student_memory import load_student
from ui.voice_support import render_listen_control

try:
    from ai.llm_runtime import install_global_llm_queue
    install_global_llm_queue()
except Exception:
    pass


_BOX = '''
<div style="background:{bg};border-radius:16px;padding:20px;min-height:170px;">
  <h4 style="margin:0 0 8px">{header}</h4>
  <p style="color:#374151;margin:0;line-height:1.55;white-space:pre-line;">{body}</p>
</div>
'''


_PARENT_DISPLAY_LANGUAGE_KEY = "parent_display_language"

_PARENT_UI_TEXT = {
    "English": {
        "switch_zh": "English ↔ 中文",
        "switch_es": "English ↔ Español",
        "current_language": "Page language: English",
        "select_child": "Select a child",
        "viewing_report": "Viewing report from",
        "parent_view": "Parent View",
        "family_caption": "A family-friendly view of recent learning, what to do at home, and a short practice set with answers for the parent.",
        "voice_caption": "Use the small 🔊 button beside a section to hear that section.",
        "parent_summary": "Parent Summary",
        "recent_summary": "Recent Learning Summary",
        "time_range": "Time range",
        "not_recorded": "Not recorded",
        "no_history": "No saved learning-period questions are available yet.",
        "how_doing": "How {name} Is Doing",
        "going_well": "✅ Going well",
        "still_practicing": "🎯 Still practicing",
        "recent_focus": "🧭 Recent focus",
        "how_help": "How You Can Help {name} Today",
        "what_to_ask": "What to ask",
        "what_to_listen": "What to listen for",
        "stuck_tip": "If your child gets stuck, ask what each number means or invite them to draw a quick picture before you give an operation.",
        "home_practice": "10-Question Home Practice",
        "practice_focus": "Practice focus",
        "estimated_time": "Estimated time",
        "minutes": "minutes",
        "practice_listen": "👂 What to listen for",
        "you_can_say": "💛 You can say",
        "answer_key": "🔒 Show Parent Answer Key",
        "keep_closed": "Keep this section closed while your child is working.",
        "answer_unavailable": "Answer not available",
        "encouragement_note": "💛 Encouragement Note",
        "basis": "What this family summary is based on",
    },
    "Chinese": {
        "switch_zh": "English ↔ 中文",
        "switch_es": "English ↔ Español",
        "current_language": "页面语言：中文",
        "select_child": "选择孩子",
        "viewing_report": "当前报告来源",
        "parent_view": "家长视图",
        "family_caption": "用更适合家庭阅读的方式查看近期学习情况、在家可以怎么帮助，以及附答案的简短练习。",
        "voice_caption": "点击每一块旁边的小 🔊 按钮即可朗读这一块内容。",
        "parent_summary": "家长总结",
        "recent_summary": "近期学习总结",
        "time_range": "时间范围",
        "not_recorded": "未记录",
        "no_history": "目前还没有保存的学习阶段记录。",
        "how_doing": "{name} 最近的学习情况",
        "going_well": "✅ 做得好的地方",
        "still_practicing": "🎯 还在练习的内容",
        "recent_focus": "🧭 最近学习重点",
        "how_help": "今天你可以怎样帮助 {name}",
        "what_to_ask": "可以问什么",
        "what_to_listen": "可以留意什么",
        "stuck_tip": "如果孩子卡住了，可以先问每个数字代表什么，或者请孩子先画一个简单的图，再决定用什么运算。",
        "home_practice": "10 题家庭练习",
        "practice_focus": "练习重点",
        "estimated_time": "预计时间",
        "minutes": "分钟",
        "practice_listen": "👂 可以留意什么",
        "you_can_say": "💛 你可以这样鼓励",
        "answer_key": "🔒 显示家长答案",
        "keep_closed": "孩子做题时建议先保持这一栏收起。",
        "answer_unavailable": "暂无答案",
        "encouragement_note": "💛 鼓励语",
        "basis": "这份家庭总结依据什么生成",
    },
    "Spanish": {
        "switch_zh": "English ↔ 中文",
        "switch_es": "English ↔ Español",
        "current_language": "Idioma de la página: Español",
        "select_child": "Seleccionar un niño",
        "viewing_report": "Informe mostrado desde",
        "parent_view": "Vista para padres",
        "family_caption": "Una vista sencilla para la familia sobre el aprendizaje reciente, cómo ayudar en casa y una práctica breve con respuestas para el adulto.",
        "voice_caption": "Usa el pequeño botón 🔊 junto a cada sección para escuchar esa sección.",
        "parent_summary": "Resumen para padres",
        "recent_summary": "Resumen del aprendizaje reciente",
        "time_range": "Período",
        "not_recorded": "No registrado",
        "no_history": "Todavía no hay un período de aprendizaje guardado.",
        "how_doing": "Cómo le va a {name}",
        "going_well": "✅ Lo que va bien",
        "still_practicing": "🎯 Lo que todavía está practicando",
        "recent_focus": "🧭 Enfoque reciente",
        "how_help": "Cómo puedes ayudar a {name} hoy",
        "what_to_ask": "Qué preguntar",
        "what_to_listen": "Qué escuchar",
        "stuck_tip": "Si tu hijo se atasca, pregunta qué significa cada número o invítalo a hacer un dibujo rápido antes de elegir una operación.",
        "home_practice": "Práctica en casa de 10 preguntas",
        "practice_focus": "Enfoque de la práctica",
        "estimated_time": "Tiempo estimado",
        "minutes": "minutos",
        "practice_listen": "👂 Qué escuchar",
        "you_can_say": "💛 Puedes decir",
        "answer_key": "🔒 Mostrar respuestas para padres",
        "keep_closed": "Mantén esta sección cerrada mientras tu hijo trabaja.",
        "answer_unavailable": "Respuesta no disponible",
        "encouragement_note": "💛 Nota de ánimo",
        "basis": "En qué se basa este resumen familiar",
    },
}


def _parent_display_language() -> str:
    value = str(st.session_state.get(_PARENT_DISPLAY_LANGUAGE_KEY) or "English")
    return value if value in {"English", "Chinese", "Spanish"} else "English"


def _ui_text(key: str, language: str | None = None) -> str:
    lang = language or _parent_display_language()
    return _PARENT_UI_TEXT.get(lang, _PARENT_UI_TEXT["English"]).get(
        key,
        _PARENT_UI_TEXT["English"].get(key, key),
    )


def _set_parent_display_language(language: str) -> None:
    if language not in {"English", "Chinese", "Spanish"}:
        language = "English"
    st.session_state[_PARENT_DISPLAY_LANGUAGE_KEY] = language


def _render_parent_language_switcher() -> str:
    """Two page-level language buttons. Clicking the active language returns to English."""
    current = _parent_display_language()
    zh_col, es_col = st.columns(2)

    with zh_col:
        if st.button(
            _ui_text("switch_zh", current),
            use_container_width=True,
            key="parent_language_toggle_zh",
        ):
            _set_parent_display_language("English" if current == "Chinese" else "Chinese")
            st.rerun()

    with es_col:
        if st.button(
            _ui_text("switch_es", current),
            use_container_width=True,
            key="parent_language_toggle_es",
        ):
            _set_parent_display_language("English" if current == "Spanish" else "Spanish")
            st.rerun()

    current = _parent_display_language()
    st.caption(_ui_text("current_language", current))
    return current


def _render_parent_text_with_voice(
    text: Any,
    *,
    student_id: str,
    target_id: str,
    display_language: str,
) -> None:
    """Render normal Parent text plus one small manual voice button for the block."""
    visible = _clean_text(text)
    if not visible:
        return

    text_col, voice_col = st.columns([14, 1])
    with text_col:
        st.markdown(visible)
    with voice_col:
        render_listen_control(
            visible,
            key=f"parent_block::{student_id}::{target_id}::{display_language}",
            kind="instruction",
            language_preference=display_language,
            auto_read_enabled=False,
            student_id=student_id,
            label="🔊",
        )


def _english_learning_period_text(history: dict) -> str:
    """Build the recent-learning text in English before Parent localization."""
    topics = [
        str(item.get("topic") or "").strip()
        for item in (history.get("coverage") or [])[:4]
        if isinstance(item, dict) and str(item.get("topic") or "").strip()
    ]

    if not topics:
        return ""

    return "\n".join(
        f"{index}. Practiced {topic}."
        for index, topic in enumerate(topics, start=1)
    )


def _has_required_language_sections(text: str, language_mode: str) -> bool:
    value = str(text or "")
    lowered = value.casefold()

    if language_mode == "English/Spanish":
        return (
            "english:" in lowered
            and (
                "español:" in lowered
                or "espanol:" in lowered
                or "spanish:" in lowered
            )
        )

    if language_mode == "English/Chinese":
        return (
            "english:" in lowered
            and ("中文:" in value or "中文：" in value or "chinese:" in lowered)
        )

    return True


def _math_tokens(text: str) -> list[str]:
    """Tokens whose mathematical identity must survive localization."""
    value = str(text or "")
    patterns = [
        r"[$€£¥]\s*\d+(?:\.\d+)?",
        r"\b\d+\s*/\s*\d+\b",
        r"\b\d+(?:\.\d+)?\b",
        r"\b[A-Za-z]\s*=\s*[^,.;\n]+",
    ]

    tokens: list[str] = []
    for pattern in patterns:
        for match in re.findall(pattern, value):
            token = re.sub(r"\s+", "", str(match))
            if token and token not in tokens:
                tokens.append(token)
    return tokens


def _preserves_math_tokens(source: str, localized: str) -> bool:
    normalized = re.sub(r"\s+", "", str(localized or ""))
    return all(token in normalized for token in _math_tokens(source))


@st.cache_data(show_spinner=False, ttl=600)
def _localized_parent_bundle(
    bundle_json: str,
    display_language: str,
) -> dict:
    """Translate Parent summary values into the currently selected page language."""
    try:
        source = json.loads(bundle_json)
    except Exception:
        source = {}

    if not isinstance(source, dict):
        source = {}

    clean_source = {
        str(key): _clean_text(value)
        for key, value in source.items()
        if _clean_text(value)
    }

    if display_language == "English" or not clean_source:
        return clean_source

    if not os.getenv("OPENAI_API_KEY"):
        return clean_source

    target = "Simplified Chinese" if display_language == "Chinese" else "Spanish"

    try:
        llm = ChatOpenAI(
            model=LLM_MODEL,
            temperature=0,
            api_key=os.getenv("OPENAI_API_KEY"),
            timeout=12,
            max_retries=0,
        )

        system_prompt = (
            "You are the Parent localization layer for a Grade 6 math tutoring app.\n"
            f"Translate every non-empty JSON VALUE fully into {target}.\n"
            "Return ONLY a valid JSON object with EXACTLY the same keys. "
            "Do not rename, add, or remove keys. Do not return bilingual text. "
            "The output must contain only the selected target language except for names, "
            "numbers, currency symbols, equations, fractions, variables, mathematical symbols, "
            "and units that should remain mathematically equivalent. Do not add or remove math, "
            "change mastery claims, or solve anything."
        )

        response = llm.invoke([
            SystemMessage(content=system_prompt),
            HumanMessage(
                content=json.dumps(clean_source, ensure_ascii=False, indent=2)
            ),
        ])

        localized = _parse_json_object(response.content)
        if not isinstance(localized, dict):
            return clean_source

        result: dict[str, str] = {}
        for key, original in clean_source.items():
            candidate = _clean_text(localized.get(key))
            if candidate and _preserves_math_tokens(original, candidate):
                result[key] = candidate
            else:
                result[key] = original
        return result

    except Exception as exc:
        print("PARENT LOCALIZATION ERROR:", repr(exc), flush=True)
        return clean_source


def _child_to_student_id(child) -> str | None:
    '''Convert a linked child record into a student memory id.

    Supported formats:
    - {"name": "Alex", "memory_file": "alex.json"}
    - {"student_id": "alex"}
    - "alex"
    - "alex.json"
    '''
    if isinstance(child, dict):
        if child.get("student_id"):
            return str(child["student_id"]).strip()

        memory_file = str(child.get("memory_file", "")).strip()
        if memory_file.endswith(".json"):
            return memory_file[:-5]

        if child.get("name"):
            return str(child["name"]).strip().lower()

    if isinstance(child, str):
        value = child.strip()
        if value.endswith(".json"):
            return value[:-5]
        return value.lower()

    return None


def _get_linked_child_ids() -> list[str]:
    children = st.session_state.get("children") or []

    child_ids = []
    for child in children:
        student_id = _child_to_student_id(child)

        if student_id and student_id != "demo_users":
            child_ids.append(student_id)

    return list(dict.fromkeys(child_ids))


@st.cache_data(show_spinner=False, ttl=600)
def _cached_parent_summary(student_json: str, student_id: str) -> dict:
    return generate_parent_summary(
        json.loads(student_json),
        student_id=student_id,
    )



def _parse_history_timestamp(value) -> datetime | None:
    text = str(value or "").strip()
    if not text:
        return None

    try:
        # Signals history currently uses ISO timestamps without a timezone.
        # Preserve that stored wall-clock time for the parent-facing range.
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except Exception:
        return None


def _format_history_timestamp(value) -> str:
    parsed = _parse_history_timestamp(value)
    if parsed is None:
        return str(value or "").strip()

    # Avoid platform-specific %-I. Strip the leading zero manually.
    hour = parsed.strftime("%I").lstrip("0") or "0"
    return (
        f"{parsed.strftime('%b')} {parsed.day}, {parsed.year} "
        f"{hour}:{parsed.strftime('%M %p')}"
    )



_PARENT_TOPIC_NAMES = {
    "G6.M2.R1": "Compare the intended quantities and express a ratio",
    "G6.M2.R2": "Generate and justify equivalent ratios multiplicatively",
    "G6.M2.R3": "Determine and interpret a unit rate",
    "G6.M2.R4": "Compare rates using an approved representation",
}


def _expand_parent_topic_name(value: Any) -> str:
    text = _clean_text(value)
    if not text:
        return ""

    pattern = re.compile(r"\bG6\.M2\.R[1-4]\b", re.IGNORECASE)

    def repl(match: re.Match) -> str:
        code = match.group(0).upper()
        name = _PARENT_TOPIC_NAMES.get(code, "")
        # Parent-facing UI shows only the readable curriculum topic.
        # Internal IDs such as G6.M2.R1 stay hidden from parents.
        return name if name else code

    return pattern.sub(repl, text)


def _parent_safe_signal(value: Any) -> Any:
    """Remove exact learner wording from anything sent to Parent agents."""
    if isinstance(value, dict):
        blocked = {
            "student_message",
            "latest_student_message",
            "user_message",
            "student_question",
            "exact_student_question",
            "problem_text",
            "current_problem_text",
            "chat_history",
            "messages",
            "content",
            "prompt",
            "question",
        }
        return {
            key: _parent_safe_signal(item)
            for key, item in value.items()
            if str(key).strip().casefold() not in blocked
        }

    if isinstance(value, list):
        return [_parent_safe_signal(item) for item in value]

    return value



def _history_topic(record: dict) -> str:
    diagnosis = record.get("skill_diagnosis")
    diagnosis = diagnosis if isinstance(diagnosis, dict) else {}

    raw_topic = (
        diagnosis.get("target_skill")
        or diagnosis.get("micro_skill_id")
        or record.get("micro_skill_id")
        or record.get("concept")
        or "Recent math practice"
    )
    return _expand_parent_topic_name(raw_topic)


def _build_learning_history_summary(student: dict) -> dict:
    """Build a Parent summary from topic-level evidence only."""
    raw_history = student.get("signals_history") or []
    history = [
        dict(item)
        for item in raw_history
        if isinstance(item, dict)
    ]

    if not history:
        current = student.get("current_signals")
        if isinstance(current, dict) and current:
            history = [dict(current)]

    first_timestamp = ""
    last_timestamp = ""
    topic_counts: dict[str, int] = {}

    for record in history:
        timestamp = str(record.get("timestamp") or "").strip()
        if timestamp:
            if not first_timestamp:
                first_timestamp = timestamp
            last_timestamp = timestamp

        topic = _history_topic(record)
        if topic:
            topic_counts[topic] = topic_counts.get(topic, 0) + 1

    ranked_topics = sorted(
        topic_counts,
        key=lambda item: (-topic_counts[item], item.casefold()),
    )

    coverage = [
        {
            "topic": topic,
            "turn_count": topic_counts[topic],
        }
        for topic in ranked_topics
    ]

    if first_timestamp and last_timestamp:
        if first_timestamp == last_timestamp:
            time_range = _format_history_timestamp(first_timestamp)
        else:
            time_range = (
                f"{_format_history_timestamp(first_timestamp)} – "
                f"{_format_history_timestamp(last_timestamp)}"
            )
    else:
        time_range = "Time range not recorded"

    return {
        "time_range": time_range,
        "start_timestamp": first_timestamp,
        "end_timestamp": last_timestamp,
        "coverage": coverage,
    }



def _student_json_for_agent(student: dict) -> str:
    compact = {
        "student_id": student.get("student_id"),
        "name": student.get("name"),
        "current_topic": _expand_parent_topic_name(student.get("current_topic")),
        "current_signals": _parent_safe_signal(
            student.get("current_signals") or {}
        ),
        "learning_history_summary": _build_learning_history_summary(student),
        "mastery": student.get("mastery") or {},
        "mastery_history": (student.get("mastery_history") or [])[-5:],
        "weekly_summary": _parent_safe_signal(student.get("weekly_summary") or {}),
        "context_profile": student.get("context_profile") or student.get("learner_profile") or {},
    }

    return json.dumps(
        compact,
        ensure_ascii=False,
        sort_keys=True,
    )



_PARENT_PRACTICE_PROMPT = """\
You are the MathBridge Home Practice Agent.

Create one short parent-guided math practice set for the child using the FULL
learning period supplied in ``learning_history_summary``.

Audience and purpose:
- The audience is a parent/caregiver, not a math teacher.
- The parent wants a 10-question practice set that reflects the range of math
  topics the child practiced during the summarized time period.
- Do NOT build the set only from current_signals or the final question.
- Treat learning_history_summary.coverage as the primary source for deciding
  what the 10 questions should cover.
- Exact learner question wording is intentionally not supplied. Do not quote,
  reconstruct, or claim to reproduce what the child specifically asked.
- Do NOT show TEKS codes, module numbers, micro-skill IDs, formal curriculum
  language, diagnostic labels, mastery scores, or prerequisite grade labels.
- If the latest learning evidence points to an underlying prerequisite, quietly
  target that underlying idea in plain family language.

Practice-set rules:
- Create EXACTLY 10 questions.
- Questions 1-2 are warm-up.
- Questions 3-8 are focused practice.
- Question 9 checks understanding.
- Question 10 is an independent check.
- Cover ALL major topics in learning_history_summary.coverage when possible.
- Allocate more questions to topics that appeared repeatedly or still showed
  support needs, but keep at least one question for every major topic represented
  in the summary when 10 questions are enough to do so.
- If multiple related questions belong to the same micro-skill, vary the
  representation/context rather than copying the student's original numbers.
- The ``focus`` field must summarize the WHOLE learning period, not only the
  latest topic.
- Keep each question short enough that the full set is still roughly a
  10-15 minute family practice activity.
- Use simple, child-friendly numbers and everyday contexts.
- Every question must have a mathematically correct, exact answer.
- Keep the answer key separate from the child questions.
- Give a one-sentence explanation for every answer so the parent can check the
  child's reasoning.
- Include one parent cue explaining what reasoning to listen for.
- Do not claim that these questions are STAAR or teacher-approved unless the
  supplied record explicitly says so.
- Do not copy a saved validator/answer from an unrelated problem.
- Return ONLY valid JSON.

Return exactly this shape:
{
  "focus": "plain-language focus for the family",
  "estimated_minutes": 10,
  "parent_intro": "one short instruction to the parent",
  "questions": [
    {"number": 1, "label": "Warm-up", "focus_area": "summary topic", "question": "question only"},
    {"number": 2, "label": "Warm-up", "focus_area": "summary topic", "question": "question only"},
    {"number": 3, "label": "Practice", "focus_area": "summary topic", "question": "question only"},
    {"number": 4, "label": "Practice", "focus_area": "summary topic", "question": "question only"},
    {"number": 5, "label": "Practice", "focus_area": "summary topic", "question": "question only"},
    {"number": 6, "label": "Practice", "focus_area": "summary topic", "question": "question only"},
    {"number": 7, "label": "Practice", "focus_area": "summary topic", "question": "question only"},
    {"number": 8, "label": "Practice", "focus_area": "summary topic", "question": "question only"},
    {"number": 9, "label": "Check understanding", "focus_area": "summary topic", "question": "question only"},
    {"number": 10, "label": "Independent check", "focus_area": "summary topic", "question": "question only"}
  ],
  "answer_key": [
    {"number": 1, "answer": "exact answer", "explanation": "short explanation"},
    {"number": 2, "answer": "exact answer", "explanation": "short explanation"},
    {"number": 3, "answer": "exact answer", "explanation": "short explanation"},
    {"number": 4, "answer": "exact answer", "explanation": "short explanation"},
    {"number": 5, "answer": "exact answer", "explanation": "short explanation"},
    {"number": 6, "answer": "exact answer", "explanation": "short explanation"},
    {"number": 7, "answer": "exact answer", "explanation": "short explanation"},
    {"number": 8, "answer": "exact answer", "explanation": "short explanation"},
    {"number": 9, "answer": "exact answer", "explanation": "short explanation"},
    {"number": 10, "answer": "exact answer", "explanation": "short explanation"}
  ],
  "what_to_listen_for": "reasoning the parent should listen for",
  "encouragement": "one short sentence the parent can say"
}
"""


def _parse_json_object(raw_content: Any) -> dict:
    raw = str(raw_content or "").strip()
    cleaned = re.sub(
        r"^```(?:json)?\\s*|\\s*```$",
        "",
        raw,
        flags=re.IGNORECASE,
    )
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        first = cleaned.find("{")
        last = cleaned.rfind("}")
        if first >= 0 and last > first:
            try:
                payload = json.loads(cleaned[first:last + 1])
            except json.JSONDecodeError:
                payload = {}
        else:
            payload = {}
    return payload if isinstance(payload, dict) else {}


def _normalize_practice_set(payload: dict) -> dict:
    if not isinstance(payload, dict):
        return {}

    raw_questions = payload.get("questions")
    raw_answers = payload.get("answer_key")
    if not isinstance(raw_questions, list) or not isinstance(raw_answers, list):
        return {}

    questions = []
    for index, item in enumerate(raw_questions[:10], start=1):
        if not isinstance(item, dict):
            continue
        question = _clean_text(item.get("question"))
        if not question:
            continue
        try:
            number = int(item.get("number") or index)
        except (TypeError, ValueError):
            number = index
        questions.append({
            "number": number,
            "label": _clean_text(item.get("label")) or "Practice",
            "focus_area": _clean_text(item.get("focus_area")),
            "question": question,
        })

    answers = []
    for index, item in enumerate(raw_answers[:10], start=1):
        if not isinstance(item, dict):
            continue
        answer = _clean_text(item.get("answer"))
        if not answer:
            continue
        try:
            number = int(item.get("number") or index)
        except (TypeError, ValueError):
            number = index
        answers.append({
            "number": number,
            "answer": answer,
            "explanation": _clean_text(item.get("explanation")),
        })

    if len(questions) != 10:
        return {}

    answer_numbers = {item["number"] for item in answers}
    if len(answers) < 10 or any(item["number"] not in answer_numbers for item in questions):
        return {}

    try:
        minutes = int(payload.get("estimated_minutes") or 10)
    except (TypeError, ValueError):
        minutes = 10

    return {
        "focus": _clean_text(payload.get("focus")) or "Today's math practice",
        "estimated_minutes": max(5, min(15, minutes)),
        "parent_intro": _clean_text(payload.get("parent_intro")) or (
            "Let your child try each question first, then ask them to explain their thinking."
        ),
        "questions": questions,
        "answer_key": answers,
        "what_to_listen_for": _clean_text(payload.get("what_to_listen_for")) or (
            "Listen for whether your child explains what the numbers mean before calculating."
        ),
        "encouragement": _clean_text(payload.get("encouragement")) or (
            "Show me how you were thinking, even if you are not sure yet."
        ),
    }


def _fallback_practice_set(student: dict) -> dict:
    """Deterministic emergency fallback only if the practice agent is unavailable."""
    signals = student.get("current_signals") or {}
    diagnosis = signals.get("skill_diagnosis") or {}
    missing = diagnosis.get("missing_prerequisite_skills") or []
    if not isinstance(missing, list):
        missing = [missing]

    focus_text = " ".join([
        str(diagnosis.get("target_skill") or ""),
        str(signals.get("concept") or ""),
        str(student.get("current_topic") or ""),
        " ".join(str(item) for item in missing),
    ]).casefold()

    if "ratio" in focus_text or "rate" in focus_text:
        return {
            "focus": "Ratios and finding an amount for one unit",
            "estimated_minutes": 10,
            "parent_intro": "Let your child answer first, then ask what each number represents before checking.",
            "questions": [
                {"number": 1, "label": "Warm-up", "question": "There are 2 red markers and 6 blue markers. What is the ratio of red markers to blue markers?"},
                {"number": 2, "label": "Warm-up", "question": "A box has 3 apples and 9 oranges. What is the ratio of apples to oranges?"},
                {"number": 3, "label": "Practice", "question": "4 juice boxes cost $8. How much does 1 juice box cost?"},
                {"number": 4, "label": "Practice", "question": "A car travels 150 miles in 3 hours. How many miles does it travel in 1 hour?"},
                {"number": 5, "label": "Practice", "question": "18 notebooks cost $36. What is the cost of 1 notebook?"},
                {"number": 6, "label": "Practice", "question": "A machine makes 28 parts in 7 minutes. How many parts does it make per minute?"},
                {"number": 7, "label": "Practice", "question": "5 bags contain 40 tennis balls in all. How many tennis balls are in 1 bag?"},
                {"number": 8, "label": "Practice", "question": "A runner travels 24 miles in 4 hours. What is the unit rate in miles per hour?"},
                {"number": 9, "label": "Check understanding", "question": "A recipe uses 6 cups of water for 3 batches. How many cups of water are used for 1 batch?"},
                {"number": 10, "label": "Independent check", "question": "Tickets cost $45 for 9 people. What is the cost per person? Explain which quantity you divided by which."}
            ],
            "answer_key": [
                {"number": 1, "answer": "2:6, or 1:3", "explanation": "Compare 2 red markers with 6 blue markers; dividing both parts by 2 gives 1:3."},
                {"number": 2, "answer": "3:9, or 1:3", "explanation": "Compare 3 apples with 9 oranges; both parts can be divided by 3."},
                {"number": 3, "answer": "$2 per juice box", "explanation": "8 ÷ 4 = 2."},
                {"number": 4, "answer": "50 miles per hour", "explanation": "150 ÷ 3 = 50."},
                {"number": 5, "answer": "$2 per notebook", "explanation": "36 ÷ 18 = 2."},
                {"number": 6, "answer": "4 parts per minute", "explanation": "28 ÷ 7 = 4."},
                {"number": 7, "answer": "8 tennis balls per bag", "explanation": "40 ÷ 5 = 8."},
                {"number": 8, "answer": "6 miles per hour", "explanation": "24 ÷ 4 = 6."},
                {"number": 9, "answer": "2 cups per batch", "explanation": "6 ÷ 3 = 2."},
                {"number": 10, "answer": "$5 per person", "explanation": "45 ÷ 9 = 5."}
            ],
            "what_to_listen_for": "Listen for whether your child can say what is being compared and can explain which quantity should become 1.",
            "encouragement": "Show me how you decided which numbers to compare or divide."
        }

    if "fraction" in focus_text:
        return {
            "focus": "Understanding and working with fractions",
            "estimated_minutes": 10,
            "parent_intro": "Ask your child to picture or draw the fractions when helpful before checking the answer.",
            "questions": [
                {"number": 1, "label": "Warm-up", "question": "Which is larger: 1/2 or 1/4?"},
                {"number": 2, "label": "Warm-up", "question": "What fraction of 8 equal slices is 3 slices?"},
                {"number": 3, "label": "Practice", "question": "What is 1/4 + 2/4?"},
                {"number": 4, "label": "Practice", "question": "What is 5/8 - 2/8?"},
                {"number": 5, "label": "Practice", "question": "Write an equivalent fraction for 1/2 with denominator 8."},
                {"number": 6, "label": "Practice", "question": "Which is larger: 3/4 or 2/3?"},
                {"number": 7, "label": "Practice", "question": "A pizza has 12 equal slices. You eat 5. What fraction is left?"},
                {"number": 8, "label": "Practice", "question": "What is 2/3 + 1/3?"},
                {"number": 9, "label": "Check understanding", "question": "Which is larger: 3/4 or 5/8? Explain how you know."},
                {"number": 10, "label": "Independent check", "question": "A ribbon is divided into 10 equal pieces. 7 pieces are used. What fraction remains?"}
            ],
            "answer_key": [
                {"number": 1, "answer": "1/2", "explanation": "For the same whole, halves are larger pieces than fourths."},
                {"number": 2, "answer": "3/8", "explanation": "Three of the eight equal slices are selected."},
                {"number": 3, "answer": "3/4", "explanation": "1/4 + 2/4 = 3/4."},
                {"number": 4, "answer": "3/8", "explanation": "5/8 - 2/8 = 3/8."},
                {"number": 5, "answer": "4/8", "explanation": "Multiply numerator and denominator of 1/2 by 4."},
                {"number": 6, "answer": "3/4", "explanation": "3/4 = 9/12 and 2/3 = 8/12."},
                {"number": 7, "answer": "7/12", "explanation": "12 slices minus 5 eaten leaves 7."},
                {"number": 8, "answer": "1", "explanation": "2/3 + 1/3 = 3/3 = 1."},
                {"number": 9, "answer": "3/4", "explanation": "3/4 = 6/8, which is greater than 5/8."},
                {"number": 10, "answer": "3/10", "explanation": "10 pieces minus 7 used leaves 3."}
            ],
            "what_to_listen_for": "Listen for whether your child talks about equal-size parts and can explain numerator and denominator.",
            "encouragement": "Draw it if that helps you show why your answer makes sense."
        }

    if "division" in focus_text:
        return {
            "focus": "Making and interpreting equal groups",
            "estimated_minutes": 10,
            "parent_intro": "Have your child explain whether the problem asks for the size of each group or the number of groups.",
            "questions": [
                {"number": 1, "label": "Warm-up", "question": "12 stickers are shared equally among 3 children. How many stickers does each child get?"},
                {"number": 2, "label": "Warm-up", "question": "20 markers are placed equally into 5 boxes. How many markers go in each box?"},
                {"number": 3, "label": "Practice", "question": "24 cookies are packed with 6 cookies in each bag. How many bags are needed?"},
                {"number": 4, "label": "Practice", "question": "35 cards are put into groups of 5. How many groups are made?"},
                {"number": 5, "label": "Practice", "question": "42 pencils are shared among 6 students. How many pencils does each student get?"},
                {"number": 6, "label": "Practice", "question": "32 books are placed with 4 books on each shelf. How many shelves are needed?"},
                {"number": 7, "label": "Practice", "question": "54 beads are divided equally into 9 bags. How many beads are in each bag?"},
                {"number": 8, "label": "Practice", "question": "63 oranges are packed 7 per box. How many boxes are needed?"},
                {"number": 9, "label": "Check understanding", "question": "48 toy cars are shared equally among 8 children. How many cars does each child get?"},
                {"number": 10, "label": "Independent check", "question": "72 photos are placed 9 on each page. How many pages are needed? Explain what the quotient represents."}
            ],
            "answer_key": [
                {"number": 1, "answer": "4 stickers", "explanation": "12 ÷ 3 = 4."},
                {"number": 2, "answer": "4 markers", "explanation": "20 ÷ 5 = 4."},
                {"number": 3, "answer": "4 bags", "explanation": "24 ÷ 6 = 4."},
                {"number": 4, "answer": "7 groups", "explanation": "35 ÷ 5 = 7."},
                {"number": 5, "answer": "7 pencils", "explanation": "42 ÷ 6 = 7."},
                {"number": 6, "answer": "8 shelves", "explanation": "32 ÷ 4 = 8."},
                {"number": 7, "answer": "6 beads", "explanation": "54 ÷ 9 = 6."},
                {"number": 8, "answer": "9 boxes", "explanation": "63 ÷ 7 = 9."},
                {"number": 9, "answer": "6 toy cars", "explanation": "48 ÷ 8 = 6."},
                {"number": 10, "answer": "8 pages", "explanation": "72 ÷ 9 = 8."}
            ],
            "what_to_listen_for": "Listen for whether your child knows whether the quotient is group size or number of groups.",
            "encouragement": "Tell me what the groups mean before you calculate."
        }

    return {
        "focus": "Explaining math thinking with short mixed practice",
        "estimated_minutes": 10,
        "parent_intro": "Let your child work independently first, then ask for one sentence explaining each answer.",
        "questions": [
            {"number": 1, "label": "Warm-up", "question": "18 ÷ 6 = ?"},
            {"number": 2, "label": "Warm-up", "question": "Which is larger: 1/2 or 1/3?"},
            {"number": 3, "label": "Practice", "question": "5 notebooks cost $15. How much does 1 notebook cost?"},
            {"number": 4, "label": "Practice", "question": "A box has 3 red balls and 6 blue balls. What is the ratio of red balls to blue balls?"},
            {"number": 5, "label": "Practice", "question": "What is 2/5 + 1/5?"},
            {"number": 6, "label": "Practice", "question": "24 stickers are placed into groups of 4. How many groups are made?"},
            {"number": 7, "label": "Practice", "question": "A runner travels 20 miles in 4 hours. What is the rate per hour?"},
            {"number": 8, "label": "Practice", "question": "Write an equivalent fraction for 1/2 with denominator 6."},
            {"number": 9, "label": "Check understanding", "question": "30 apples are packed equally into 5 baskets. How many apples are in each basket?"},
            {"number": 10, "label": "Independent check", "question": "Four movie tickets cost $48. What is the cost per ticket? Explain your operation."}
        ],
        "answer_key": [
            {"number": 1, "answer": "3", "explanation": "18 ÷ 6 = 3."},
            {"number": 2, "answer": "1/2", "explanation": "Halves are larger than thirds for the same whole."},
            {"number": 3, "answer": "$3 per notebook", "explanation": "15 ÷ 5 = 3."},
            {"number": 4, "answer": "3:6, or 1:2", "explanation": "Compare 3 red balls with 6 blue balls."},
            {"number": 5, "answer": "3/5", "explanation": "2/5 + 1/5 = 3/5."},
            {"number": 6, "answer": "6 groups", "explanation": "24 ÷ 4 = 6."},
            {"number": 7, "answer": "5 miles per hour", "explanation": "20 ÷ 4 = 5."},
            {"number": 8, "answer": "3/6", "explanation": "Multiply numerator and denominator of 1/2 by 3."},
            {"number": 9, "answer": "6 apples", "explanation": "30 ÷ 5 = 6."},
            {"number": 10, "answer": "$12 per ticket", "explanation": "48 ÷ 4 = 12."}
        ],
        "what_to_listen_for": "Listen for whether your child can explain what the numbers mean and why the chosen operation fits.",
        "encouragement": "Explain your thinking to me before we check the answer."
    }


def _generate_practice_set(student: dict) -> dict:
    """Generate one canonical English practice set; page translation is a separate cached layer."""
    if not os.getenv("OPENAI_API_KEY"):
        return _fallback_practice_set(student)

    try:
        compact_student = json.loads(_student_json_for_agent(student))
        llm = ChatOpenAI(
            model=LLM_MODEL,
            temperature=0.2,
            api_key=os.getenv("OPENAI_API_KEY"),
        )
        response = llm.invoke([
            SystemMessage(
                content=(
                    _PARENT_PRACTICE_PROMPT
                    + "\n\nReturn all parent-facing string values in English. "
                      "Page-level Chinese/Spanish localization happens after the practice set is validated."
                )
            ),
            HumanMessage(content=json.dumps(compact_student, ensure_ascii=False, indent=2)),
        ])
        normalized = _normalize_practice_set(_parse_json_object(response.content))
        if normalized:
            return normalized
    except Exception as exc:
        print("PARENT PRACTICE ERROR:", repr(exc), flush=True)

    return _fallback_practice_set(student)


@st.cache_data(show_spinner=False, ttl=600)
def _localized_practice_set(practice_json: str, display_language: str) -> dict:
    """Translate the complete validated practice set in one cached call."""
    try:
        source = json.loads(practice_json)
    except Exception:
        return {}

    if not isinstance(source, dict):
        return {}
    if display_language == "English":
        return source
    if not os.getenv("OPENAI_API_KEY"):
        return source

    target = "Simplified Chinese" if display_language == "Chinese" else "Spanish"
    try:
        llm = ChatOpenAI(
            model=LLM_MODEL,
            temperature=0,
            api_key=os.getenv("OPENAI_API_KEY"),
            timeout=12,
            max_retries=0,
        )
        prompt = (
            f"Translate every human-facing STRING VALUE in this Parent practice JSON into {target}. "
            "Keep every JSON key, question number, list length, mathematical value, currency amount, "
            "fraction, equation, symbol, variable, and unit mathematically equivalent. "
            "Return ONLY valid JSON with the same structure. Do not add explanations or bilingual labels."
        )
        response = llm.invoke([
            SystemMessage(content=prompt),
            HumanMessage(content=json.dumps(source, ensure_ascii=False, indent=2)),
        ])
        translated = _normalize_practice_set(_parse_json_object(response.content))
        if not translated:
            return source

        source_questions = source.get("questions") or []
        translated_questions = translated.get("questions") or []
        source_answers = source.get("answer_key") or []
        translated_answers = translated.get("answer_key") or []
        if len(source_questions) != len(translated_questions) or len(source_answers) != len(translated_answers):
            return source

        for original, candidate in zip(source_questions, translated_questions):
            if not _preserves_math_tokens(original.get("question", ""), candidate.get("question", "")):
                return source
        for original, candidate in zip(source_answers, translated_answers):
            if not _preserves_math_tokens(original.get("answer", ""), candidate.get("answer", "")):
                return source
        return translated
    except Exception as exc:
        print("PARENT PRACTICE LOCALIZATION ERROR:", repr(exc), flush=True)
        return source


@st.cache_data(show_spinner=False, ttl=600)
def _cached_practice_set(student_json: str) -> dict:
    return _generate_practice_set(json.loads(student_json))


def _localized_time_range(history: dict, display_language: str) -> str:
    start = _parse_history_timestamp(history.get("start_timestamp"))
    end = _parse_history_timestamp(history.get("end_timestamp"))

    if not start and not end:
        return _ui_text("not_recorded", display_language)

    def fmt(value: datetime) -> str:
        if display_language == "Chinese":
            return f"{value.year}年{value.month}月{value.day}日 {value.strftime('%H:%M')}"
        if display_language == "Spanish":
            months = ["ene", "feb", "mar", "abr", "may", "jun", "jul", "ago", "sep", "oct", "nov", "dic"]
            return f"{value.day} {months[value.month - 1]} {value.year}, {value.strftime('%H:%M')}"
        hour = value.strftime("%I").lstrip("0") or "0"
        return f"{value.strftime('%b')} {value.day}, {value.year} {hour}:{value.strftime('%M %p')}"

    if start and end and start != end:
        return f"{fmt(start)} – {fmt(end)}"
    return fmt(start or end)


def _parent_status(student: dict, report: dict) -> dict:
    signals = student.get("current_signals") or {}
    diagnosis = signals.get("skill_diagnosis") or {}
    home = report.get("contextualized_home_practice") or {}

    return {
        "doing_well": _clean_text(report.get("what_went_well")) or (
            "Your child has been participating in recent math practice."
        ),
        "still_practicing": _clean_text(report.get("needs_support")) or (
            "More practice will help the current math idea feel more comfortable."
        ),
        "recent_focus": _expand_parent_topic_name(
            report.get("focus_plain_language")
            or diagnosis.get("target_skill")
            or diagnosis.get("micro_skill_id")
            or signals.get("micro_skill_id")
            or signals.get("concept")
            or student.get("current_topic")
        ) or "Recent math practice",
        "parent_question": _clean_text(
            home.get("suggested_parent_question")
            or report.get("try_at_home")
            or diagnosis.get("next_diagnostic_question")
            or signals.get("next_support")
        ) or "Ask your child: What does each number in this problem mean?",
        "listen_for": _clean_text(home.get("what_to_listen_for")) or (
            "Listen for whether your child explains the reasoning, not only the final answer."
        ),
    }




def _recent_summary_numbered_points(
    period_summary: str,
    history: dict,
    *,
    limit: int = 4,
) -> list[str]:
    """Show only what the child practiced during the selected period."""
    points: list[str] = []

    for item in history.get("coverage") or []:
        if not isinstance(item, dict):
            continue

        # _history_topic() already expands micro-skill codes once.
        # Do not expand it again here, or the topic name is duplicated.
        topic = _clean_text(item.get("topic"))
        if not topic:
            continue

        candidate = f"Practiced {topic}."

        if candidate not in points:
            points.append(candidate)

        if len(points) >= limit:
            break

    return points[:limit]



def _render_learning_period_summary(
    student: dict,
    report: dict,
    *,
    student_id: str,
    display_language: str,
    summary_text: str = "",
) -> None:
    history = _build_learning_history_summary(student)

    st.markdown(
        f"<div style='font-size:2rem;font-weight:800;line-height:1.15;margin:0 0 8px 0;'>"
        f"{html.escape(_ui_text('recent_summary', display_language))}</div>",
        unsafe_allow_html=True,
    )

    time_range = html.escape(_localized_time_range(history, display_language))
    st.markdown(
        f"<div style='font-size:1.15rem;font-weight:700;color:#475569;margin:0 0 14px 0;'>"
        f"{html.escape(_ui_text('time_range', display_language))}: {time_range}</div>",
        unsafe_allow_html=True,
    )

    if not summary_text:
        summary_text = _english_learning_period_text(history)

    if summary_text:
        with st.container(border=True):
            _render_parent_text_with_voice(
                summary_text,
                student_id=student_id,
                target_id="recent_learning_summary",
                display_language=display_language,
            )
    else:
        st.info(_ui_text("no_history", display_language))


def _render_parent_overview(
    student: dict,
    report: dict,
    *,
    student_id: str,
    display_language: str,
    status: dict | None = None,
) -> None:
    name = _clean_text(student.get("name")) or "Your child"
    status = dict(status or _parent_status(student, report))

    st.subheader(_ui_text("how_doing", display_language).format(name=name))
    st.caption(_ui_text("voice_caption", display_language))

    sections = [
        ("going_well", _ui_text("going_well", display_language), status["doing_well"]),
        ("still_practicing", _ui_text("still_practicing", display_language), status["still_practicing"]),
        ("recent_focus", _ui_text("recent_focus", display_language), status["recent_focus"]),
    ]

    columns = st.columns(3)
    for column, (target_id, title, body) in zip(columns, sections):
        with column:
            with st.container(border=True):
                st.markdown(f"#### {title}")
                _render_parent_text_with_voice(
                    body,
                    student_id=student_id,
                    target_id=target_id,
                    display_language=display_language,
                )


def _render_parent_help(
    student: dict,
    report: dict,
    *,
    student_id: str,
    display_language: str,
    status: dict | None = None,
) -> None:
    name = _clean_text(student.get("name")) or "your child"
    status = dict(status or _parent_status(student, report))

    st.subheader(_ui_text("how_help", display_language).format(name=name))
    c1, c2 = st.columns(2)

    with c1:
        with st.container(border=True):
            st.markdown(f"#### {_ui_text('what_to_ask', display_language)}")
            _render_parent_text_with_voice(
                status["parent_question"],
                student_id=student_id,
                target_id="what_to_ask",
                display_language=display_language,
            )

    with c2:
        with st.container(border=True):
            st.markdown(f"#### {_ui_text('what_to_listen', display_language)}")
            _render_parent_text_with_voice(
                status["listen_for"],
                student_id=student_id,
                target_id="what_to_listen_for",
                display_language=display_language,
            )

    st.info(_ui_text("stuck_tip", display_language))


def _render_home_practice(
    student: dict,
    *,
    student_id: str,
    display_language: str,
) -> None:
    canonical_practice = _cached_practice_set(_student_json_for_agent(student))
    practice = _localized_practice_set(
        json.dumps(canonical_practice, ensure_ascii=False, sort_keys=True),
        display_language,
    ) or canonical_practice

    st.subheader(_ui_text("home_practice", display_language))
    st.caption(_ui_text("voice_caption", display_language))

    top1, top2 = st.columns([2, 1])
    with top1:
        focus = _clean_text(practice.get("focus") or "Today’s math practice")
        intro = _clean_text(practice.get("parent_intro") or "")

        st.markdown(f"### {_ui_text('practice_focus', display_language)}")
        _render_parent_text_with_voice(
            focus,
            student_id=student_id,
            target_id="practice_focus",
            display_language=display_language,
        )
        if intro:
            _render_parent_text_with_voice(
                intro,
                student_id=student_id,
                target_id="practice_intro",
                display_language=display_language,
            )

    with top2:
        with st.container(border=True):
            st.caption(_ui_text("estimated_time", display_language))
            st.markdown(
                f"### {practice.get('estimated_minutes', 10)} {_ui_text('minutes', display_language)}"
            )

    for item in practice.get("questions") or []:
        number = int(item.get("number") or 0)
        question_text = _clean_text(item.get("question"))
        with st.container(border=True):
            label = _clean_text(item.get("label")) or "Practice"
            focus_area = _clean_text(item.get("focus_area"))
            st.caption(f"{label} · {focus_area}" if focus_area else label)
            st.markdown(f"## {number}.")
            _render_parent_text_with_voice(
                question_text,
                student_id=student_id,
                target_id=f"practice_question_{number}",
                display_language=display_language,
            )

    listen = _clean_text(practice.get("what_to_listen_for"))
    if listen:
        st.markdown(f"#### {_ui_text('practice_listen', display_language)}")
        _render_parent_text_with_voice(
            listen,
            student_id=student_id,
            target_id="practice_listen_for",
            display_language=display_language,
        )

    encouragement = _clean_text(practice.get("encouragement"))
    if encouragement:
        st.markdown(f"#### {_ui_text('you_can_say', display_language)}")
        _render_parent_text_with_voice(
            encouragement,
            student_id=student_id,
            target_id="practice_encouragement",
            display_language=display_language,
        )

    with st.expander(_ui_text("answer_key", display_language), expanded=False):
        st.caption(_ui_text("keep_closed", display_language))
        answer_map = {
            int(item.get("number") or 0): item
            for item in (practice.get("answer_key") or [])
            if isinstance(item, dict)
        }
        for question in practice.get("questions") or []:
            number = int(question.get("number") or 0)
            answer = answer_map.get(number, {})
            answer_text = _clean_text(answer.get("answer")) or _ui_text(
                "answer_unavailable", display_language
            )
            explanation = _clean_text(answer.get("explanation"))
            with st.container(border=True):
                st.markdown(f"## {number}.")
                _render_parent_text_with_voice(
                    answer_text,
                    student_id=student_id,
                    target_id=f"answer_{number}",
                    display_language=display_language,
                )
                if explanation:
                    _render_parent_text_with_voice(
                        explanation,
                        student_id=student_id,
                        target_id=f"answer_explanation_{number}",
                        display_language=display_language,
                    )


def render():
    st.markdown(
        """
        <style>
        /* Parent page: keep reading controls visually small and supporting text readable. */
        div[data-testid="stCaptionContainer"] p {
            font-size: 1.06rem !important;
            line-height: 1.5 !important;
        }
        div[data-testid="stMarkdownContainer"] p {
            font-size: 1.12rem;
            line-height: 1.6;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    display_language = _render_parent_language_switcher()
    student_ids = _get_linked_child_ids()

    if not student_ids:
        st.warning(
            "No child is linked to this parent account. "
            "Add a children field for this account in data/memory/demo_users.json."
        )
        return

    student_records = {
        student_id: load_student(student_id)
        for student_id in student_ids
    }

    active_student_id = st.session_state.get(
        "active_student_id",
        st.session_state.get("student_id", student_ids[0]),
    )
    default_index = student_ids.index(active_student_id) if active_student_id in student_ids else 0

    selected_student_id = st.selectbox(
        _ui_text("select_child", display_language),
        options=student_ids,
        index=default_index,
        format_func=lambda student_id: student_records[student_id].get(
            "name", student_id.capitalize()
        ),
        key="parent_child_selector",
    )

    student_id = selected_student_id
    student = student_records[student_id]
    report = _cached_parent_summary(
        _student_json_for_agent(student),
        student_id,
    )

    st.caption(
        f"{_ui_text('viewing_report', display_language)}: data/memory/{student_id}.json"
    )

    name = student.get("name", student_id.capitalize())
    st.subheader(f"{_ui_text('parent_view', display_language)}: {name}")
    st.caption(_ui_text("family_caption", display_language))
    st.caption(_ui_text("voice_caption", display_language))

    raw_status = _parent_status(student, report)
    history = _build_learning_history_summary(student)
    raw_parent_bundle = {
        "headline": _clean_text(report.get("headline")),
        "recent_learning_summary": _english_learning_period_text(history),
        "doing_well": _clean_text(raw_status.get("doing_well")),
        "still_practicing": _clean_text(raw_status.get("still_practicing")),
        "recent_focus": _clean_text(raw_status.get("recent_focus")),
        "parent_question": _clean_text(raw_status.get("parent_question")),
        "listen_for": _clean_text(raw_status.get("listen_for")),
        "encouragement": _clean_text(report.get("encouragement")),
        "basis": _clean_text(report.get("basis")),
    }

    localized_parent_bundle = _localized_parent_bundle(
        json.dumps(raw_parent_bundle, ensure_ascii=False, sort_keys=True),
        display_language,
    )
    parent_bundle = {
        key: _clean_text(localized_parent_bundle.get(key) or original)
        for key, original in raw_parent_bundle.items()
    }
    localized_status = {
        key: parent_bundle.get(key, raw_status.get(key, ""))
        for key in (
            "doing_well",
            "still_practicing",
            "recent_focus",
            "parent_question",
            "listen_for",
        )
    }

    headline = parent_bundle.get("headline", "")
    if headline:
        st.markdown(f"### {_ui_text('parent_summary', display_language)}")
        with st.container(border=True):
            _render_parent_text_with_voice(
                headline,
                student_id=student_id,
                target_id="headline",
                display_language=display_language,
            )

    _render_learning_period_summary(
        student,
        report,
        student_id=student_id,
        display_language=display_language,
        summary_text=parent_bundle.get("recent_learning_summary", ""),
    )

    st.divider()
    _render_parent_overview(
        student,
        report,
        student_id=student_id,
        display_language=display_language,
        status=localized_status,
    )

    st.divider()
    _render_parent_help(
        student,
        report,
        student_id=student_id,
        display_language=display_language,
        status=localized_status,
    )

    st.divider()
    _render_home_practice(
        student,
        student_id=student_id,
        display_language=display_language,
    )

    st.divider()
    encouragement_text = _clean_text(
        parent_bundle.get("encouragement") or report.get("encouragement")
    )
    st.markdown(f"### {_ui_text('encouragement_note', display_language)}")
    with st.container(border=True):
        _render_parent_text_with_voice(
            encouragement_text,
            student_id=student_id,
            target_id="encouragement_note",
            display_language=display_language,
        )

    basis_text = parent_bundle.get("basis") or _clean_text(report.get("basis"))
    with st.expander(_ui_text("basis", display_language)):
        if basis_text:
            st.write(basis_text)


def _clean_text(value) -> str:
    text = str(value or "").strip()

    replacements = {
        "Â": "",
        "â€™": "'",
        "â€˜": "'",
        "â€œ": '"',
        "â€": '"',
        "â€“": "-",
        "â€”": "—",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    return " ".join(text.split())
