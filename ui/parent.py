import html
import json
import os
import re
from datetime import datetime
from typing import Any

import streamlit as st
from ai.curriculum_labels import readable_topic
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from ai.contextualization import build_language_instruction, normalize_language_preference
from ai.insights import generate_parent_summary
from config import LLM_MODEL
from memory.student_memory import load_student
from ui.voice_support import render_listen_control, speak_text_language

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


_PARENT_UI_COPY = {
    "English": {
        "select_child": "Select a child",
        "parent_view": "Parent View: {name}",
        "family_desc": (
            "A family-friendly view of recent learning, what to do at home, "
            "and a short practice set with answers for the parent."
        ),
        "audio_hint": "Use the small 🔊 button beside a section to hear that section.",
        "parent_summary": "Recent Learning Summary",
        "recent_learning_summary": "Recent Learning Summary",
        "learning_topics_intro": "{name}'s recent learning has focused on these math ideas:",
        "time_range": "Time range",
        "not_recorded": "Not recorded",
        "no_learning_summary": "No saved learning-period questions are available yet.",
        "how_doing": "How {name} Is Doing",
        "going_well": "✅ Going well",
        "still_practicing": "🎯 Still practicing",
        "recent_focus": "🧭 Recent focus",
        "how_help": "How You Can Help {name} Today",
        "what_to_ask": "What to ask",
        "what_to_listen_for": "What to listen for",
        "help_tip": (
            "If your child gets stuck, ask what each number means or invite them "
            "to draw a quick picture before you give an operation."
        ),
        "home_practice": "10-Question Home Practice",
        "practice_focus": "Practice focus",
        "estimated_time": "Estimated time",
        "minutes": "minutes",
        "practice": "Practice",
        "practice_listen": "👂 What to listen for",
        "you_can_say": "💛 You can say",
        "answer_key": "🔒 Show Parent Answer Key",
        "answer_key_tip": "Keep this section closed while your child is working.",
        "answer_unavailable": "Answer not available",
        "encouragement": "💛 Encouragement Note",
        "basis": "What this family summary is based on",
        "speaker_help": "Read this section aloud.",
    },
    "English/Chinese": {
        "select_child": "选择孩子",
        "parent_view": "家长视图：{name}",
        "family_desc": "查看孩子最近的学习情况、家庭辅导建议，以及带答案的简短练习。",
        "audio_hint": "点击每一块旁边的小 🔊 按钮即可朗读这一块。",
        "parent_summary": "近期学习总结",
        "recent_learning_summary": "近期学习总结",
        "learning_topics_intro": "{name} 最近主要学习了这些数学知识点：",
        "time_range": "时间范围",
        "not_recorded": "未记录",
        "no_learning_summary": "目前还没有可用的学习阶段总结。",
        "how_doing": "{name} 最近的学习情况",
        "going_well": "✅ 做得不错",
        "still_practicing": "🎯 仍需练习",
        "recent_focus": "🧭 最近学习重点",
        "how_help": "今天你可以怎样帮助 {name}",
        "what_to_ask": "可以问什么",
        "what_to_listen_for": "需要留意什么",
        "help_tip": "如果孩子卡住了，可以先问每个数字代表什么，或者让孩子先画一个简单的图，再决定用什么运算。",
        "home_practice": "10 题家庭练习",
        "practice_focus": "练习重点",
        "estimated_time": "预计时间",
        "minutes": "分钟",
        "practice": "练习",
        "practice_listen": "👂 需要留意什么",
        "you_can_say": "💛 你可以这样说",
        "answer_key": "🔒 查看家长答案",
        "answer_key_tip": "孩子做题时请先保持这一栏关闭。",
        "answer_unavailable": "暂无答案",
        "encouragement": "💛 鼓励的话",
        "basis": "这份家庭学习总结的依据",
        "speaker_help": "朗读这一块。",
    },
    "English/Spanish": {
        "select_child": "Seleccionar un niño",
        "parent_view": "Vista para familias: {name}",
        "family_desc": (
            "Una vista familiar del aprendizaje reciente, cómo ayudar en casa "
            "y una práctica corta con respuestas para la familia."
        ),
        "audio_hint": "Usa el pequeño botón 🔊 junto a cada sección para escucharla.",
        "parent_summary": "Resumen del aprendizaje reciente",
        "recent_learning_summary": "Resumen del aprendizaje reciente",
        "learning_topics_intro": "El aprendizaje reciente de {name} se ha centrado en estas ideas matemáticas:",
        "time_range": "Período",
        "not_recorded": "No registrado",
        "no_learning_summary": "Todavía no hay un resumen guardado de este período de aprendizaje.",
        "how_doing": "Cómo va {name}",
        "going_well": "✅ Va bien",
        "still_practicing": "🎯 Sigue practicando",
        "recent_focus": "🧭 Enfoque reciente",
        "how_help": "Cómo puedes ayudar a {name} hoy",
        "what_to_ask": "Qué preguntarle a tu hijo",
        "what_to_listen_for": "En qué fijarte cuando responda",
        "help_tip": (
            "Si tu hijo se atasca, pregunta qué significa cada número o invítalo "
            "a hacer un dibujo sencillo antes de elegir una operación."
        ),
        "home_practice": "Práctica en casa de 10 preguntas",
        "practice_focus": "Enfoque de la práctica",
        "estimated_time": "Tiempo estimado",
        "minutes": "minutos",
        "practice": "Práctica",
        "practice_listen": "👂 En qué fijarte cuando responda",
        "you_can_say": "💛 Puedes decir",
        "answer_key": "🔒 Ver respuestas para la familia",
        "answer_key_tip": "Mantén esta sección cerrada mientras tu hijo trabaja.",
        "answer_unavailable": "Respuesta no disponible",
        "encouragement": "💛 Nota de ánimo",
        "basis": "En qué se basa este resumen familiar",
        "speaker_help": "Leer esta sección en voz alta.",
    },
}


# Bump this value whenever the translation contract changes.  It is passed
# into the cached translator so a deploy never reuses output produced by an
# older validation policy.
_PARENT_TRANSLATION_VERSION = "family-audience-v21"


def _ui_text(key: str, language_mode: str, **values) -> str:
    mode = language_mode if language_mode in _PARENT_UI_COPY else "English"
    value = _PARENT_UI_COPY[mode].get(key) or _PARENT_UI_COPY["English"].get(key) or key
    return str(value).format(**values) if values else str(value)


def _parent_page_language_key(student_id: str) -> str:
    return f"parent_page_language::{student_id}"


def _render_parent_language_switch(student_id: str) -> str:
    """Parent chooses the whole-page display language independently of the child."""
    state_key = _parent_page_language_key(student_id)
    current = str(st.session_state.get(state_key) or "English")
    if current not in {"English", "English/Chinese", "English/Spanish"}:
        current = "English"
        st.session_state[state_key] = current

    labels = {"English": "English", "English/Chinese": "中文", "English/Spanish": "Español"}
    return st.selectbox(
        "Language / 语言 / Idioma",
        options=list(labels),
        index=list(labels).index(current),
        format_func=labels.get,
        key=state_key,
    )


def _voice_ready_parent_text(
    value: Any,
    language_mode: str,
) -> str:
    """Restore bilingual section boundaries after parent text normalization."""
    text = _clean_text(value)
    if not text:
        return ""

    if language_mode == "English/Spanish":
        text = re.sub(
            r"^English:\s*",
            "English:\n",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r"\s+(Español|Espanol|Spanish):\s*",
            "\n\nEspañol:\n",
            text,
            count=1,
            flags=re.IGNORECASE,
        )

    elif language_mode == "English/Chinese":
        text = re.sub(
            r"^English:\s*",
            "English:\n",
            text,
            flags=re.IGNORECASE,
        )
        text = re.sub(
            r"\s+(中文|Chinese):\s*",
            "\n\n中文:\n",
            text,
            count=1,
            flags=re.IGNORECASE,
        )

    return text


def _split_parent_display_text(
    text: Any,
    language_mode: str,
) -> tuple[str, str, str]:
    """Return English, second-language label, second-language text."""
    ready = _voice_ready_parent_text(text, language_mode)
    if not ready:
        return "", "", ""

    if language_mode == "English/Spanish":
        marker = re.search(r"(?im)^\s*Español:\s*", ready)
        if marker:
            english = re.sub(
                r"(?im)^\s*English:\s*",
                "",
                ready[:marker.start()],
                count=1,
            ).strip()
            spanish = ready[marker.end():].strip()
            return english, "Español", spanish

    if language_mode == "English/Chinese":
        marker = re.search(r"(?im)^\s*中文:\s*", ready)
        if marker:
            english = re.sub(
                r"(?im)^\s*English:\s*",
                "",
                ready[:marker.start()],
                count=1,
            ).strip()
            chinese = ready[marker.end():].strip()
            return english, "中文", chinese

    return ready, "", ""


def _english_only_parent_text(text: Any) -> str:
    """Return only the English part, including from stale bilingual cached text."""
    value = _clean_text(text)
    if not value:
        return ""

    value = re.sub(r"^\s*English:\s*", "", value, flags=re.IGNORECASE)
    marker = re.search(
        r"\s+(?:中文|Chinese|Español|Espanol|Spanish):\s*",
        value,
        flags=re.IGNORECASE,
    )
    if marker:
        value = value[:marker.start()].strip()
    return value


def _selected_parent_text(text: Any, language_mode: str) -> str:
    """Return only the language currently selected for the whole Parent page."""
    if language_mode == "English":
        return _english_only_parent_text(text)

    english_text, _second_label, second_text = _split_parent_display_text(
        text,
        language_mode,
    )
    if language_mode in {"English/Chinese", "English/Spanish"} and second_text:
        return second_text

    if language_mode == "English/Spanish" and str(text).lstrip().startswith("English:"):
        return "Original en inglés: " + _english_only_parent_text(english_text or text)
    return _english_only_parent_text(english_text or text)


def _render_clickable_parent_text(
    text: Any,
    *,
    student_id: str,
    target_id: str,
    label: str,
    language_mode: str,
) -> None:
    """Render normal text plus one tiny speaker button for the visible language."""
    voice_text = _voice_ready_parent_text(text, language_mode)
    if not voice_text:
        return

    display_text = _selected_parent_text(voice_text, language_mode)
    if not display_text:
        return

    _english, _second_label, second_text = _split_parent_display_text(
        voice_text,
        language_mode,
    )
    voice_slot = (
        "secondary"
        if language_mode in {"English/Chinese", "English/Spanish"} and second_text
        else "english"
    )

    safe_target = re.sub(r"[^0-9A-Za-z_]+", "_", str(target_id))
    text_col, speaker_col = st.columns([24, 1], vertical_alignment="center")

    with text_col:
        st.markdown(display_text)

    with speaker_col:
        if st.button(
            "🔊",
            key=f"parent_speaker_{student_id}_{safe_target}",
            help=_ui_text("speaker_help", language_mode),
        ):
            speak_text_language(
                voice_text,
                language_mode,
                voice_slot,
            )


def _sentence_paragraphs(value: Any) -> list[str]:
    """Split visible Parent prose into short sentence paragraphs."""
    text = _clean_text(value)
    if not text:
        return []
    parts = [
        item.strip()
        for item in re.split(r"(?<=[.!?])\s+", text)
        if item.strip()
    ]
    return parts or [text]


def _render_parent_sentence_paragraphs(
    text: Any,
    *,
    student_id: str,
    target_id: str,
    label: str,
    language_mode: str,
) -> None:
    """Render the selected language as separate sentence paragraphs + speaker."""
    voice_text = _voice_ready_parent_text(text, language_mode)
    if not voice_text:
        return

    display_text = _selected_parent_text(voice_text, language_mode)
    if not display_text:
        return

    _english, _second_label, second_text = _split_parent_display_text(
        voice_text,
        language_mode,
    )
    voice_slot = (
        "secondary"
        if language_mode in {"English/Chinese", "English/Spanish"} and second_text
        else "english"
    )

    safe_target = re.sub(r"[^0-9A-Za-z_]+", "_", str(target_id))
    text_col, speaker_col = st.columns([24, 1], vertical_alignment="center")

    with text_col:
        for paragraph in _sentence_paragraphs(display_text):
            st.markdown(
                '<p style="margin:0 0 0.8rem 0;line-height:1.6;">'
                + html.escape(paragraph)
                + '</p>',
                unsafe_allow_html=True,
            )

    with speaker_col:
        if st.button(
            "🔊",
            key=f"parent_speaker_{student_id}_{safe_target}",
            help=_ui_text("speaker_help", language_mode),
        ):
            speak_text_language(
                voice_text,
                language_mode,
                voice_slot,
            )


def _parent_encouragement_items(student: dict, report: dict) -> list[str]:
    """Return three short, family-friendly encouragement suggestions."""
    name = _clean_text(student.get("name")) or "your child"
    items: list[str] = []

    report_note = _clean_text(report.get("encouragement"))
    if report_note:
        items.append(report_note)

    defaults = [
        f"Praise {name} for explaining the thinking, not only for getting the final answer.",
        "If the work feels difficult, ask what each number means and invite a quick drawing or table before trying again.",
        "Keep practice short and positive; one clear explanation is more useful than rushing through several answers.",
    ]

    for item in defaults:
        if item.casefold() not in {value.casefold() for value in items}:
            items.append(item)
        if len(items) >= 3:
            break

    return items[:3]


def _render_numbered_learning_summary(
    student: dict,
    *,
    student_id: str,
    language_mode: str,
    headline: str,
    topics: list[str],
) -> None:
    """Render one summary paragraph followed by a true numbered topic list."""
    history = _build_learning_history_summary(student)
    name = _clean_text(student.get("name")) or "Your child"

    st.subheader(_ui_text("recent_learning_summary", language_mode))
    time_range = str(
        history.get("time_range")
        or _ui_text("not_recorded", language_mode)
    )
    st.caption(f"{_ui_text('time_range', language_mode)}: {time_range}")

    visible_headline = _selected_parent_text(headline, language_mode) if headline else ""
    visible_topics = []
    for item in topics:
        selected = _selected_parent_text(item, language_mode)
        if selected:
            visible_topics.append(selected)

    if not visible_headline and not visible_topics:
        st.info(_ui_text("no_learning_summary", language_mode))
        return

    intro = _ui_text("learning_topics_intro", language_mode, name=name)

    with st.container(border=True):
        text_col, speaker_col = st.columns([24, 1], vertical_alignment="center")

        with text_col:
            if visible_headline:
                st.markdown(
                    '<p style="margin:0 0 1rem 0;line-height:1.6;">'
                    + html.escape(visible_headline)
                    + '</p>',
                    unsafe_allow_html=True,
                )

            if visible_topics:
                st.markdown(
                    '<p style="margin:0 0 0.55rem 0;line-height:1.6;font-weight:600;">'
                    + html.escape(intro)
                    + '</p>',
                    unsafe_allow_html=True,
                )
                items_html = "".join(
                    '<li style="margin:0 0 0.55rem 0;line-height:1.55;">'
                    + html.escape(topic)
                    + '</li>'
                    for topic in visible_topics
                )
                st.markdown(
                    '<ol style="margin:0.25rem 0 0 1.35rem;padding-left:0.8rem;">'
                    + items_html
                    + '</ol>',
                    unsafe_allow_html=True,
                )

        with speaker_col:
            spoken = "\n".join(
                [visible_headline, intro]
                + [f"{idx}. {topic}" for idx, topic in enumerate(visible_topics, start=1)]
            ).strip()
            if spoken and st.button(
                "🔊",
                key=f"parent_speaker_{student_id}_recent_learning_summary",
                help=_ui_text("speaker_help", language_mode),
            ):
                voice_slot = (
                    "secondary"
                    if language_mode in {"English/Chinese", "English/Spanish"}
                    else "english"
                )
                speak_text_language(spoken, language_mode, voice_slot)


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


_MATH_NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_MATH_BLANK = r"(?:[$€£¥]\s*)?(?<!\w)_+(?!\w)"
# Latin letters and combining accents form words; Han text can touch an actual variable.
_LATIN_WORD_CHAR = r"[A-Za-zÀ-ÖØ-öø-ɏḀ-ỿ\u0300-\u036f]"
_MATH_ATOM = (
    rf"(?:[$€£¥]\s*)?[-+]?{_MATH_NUMBER}%?"
    rf"|{_MATH_BLANK}"
    rf"|(?<!{_LATIN_WORD_CHAR})[A-Za-z](?!{_LATIN_WORD_CHAR})"
)
_MATH_OPERATOR = r"(?:=|:|/|×|÷|\*|\+|−|-|\^|<|>|≤|≥|≠|≈)"
_MATH_EXPRESSION = (
    rf"(?:{_MATH_ATOM})(?:\s*{_MATH_OPERATOR}\s*(?:{_MATH_ATOM}))+"
)
_TRANSLATION_PROTECTED_RE = re.compile(
    rf"(?:\(\s*{_MATH_EXPRESSION}\s*\))|"
    rf"(?:\[\s*{_MATH_NUMBER}(?:\s*,\s*{_MATH_NUMBER})+\s*\])|"
    rf"(?:\{{\s*{_MATH_NUMBER}(?:\s*,\s*{_MATH_NUMBER})+\s*\}})|"
    rf"(?:{_MATH_EXPRESSION})|"
    rf"(?:{_MATH_BLANK})|"
    rf"(?:[$€£¥]\s*[-+]?{_MATH_NUMBER}%?)|"
    rf"(?:(?<![A-Za-z0-9_.])[-+]?{_MATH_NUMBER}%?(?![0-9]|\.\d))|"
    r"(?:=|×|÷|\+|−|\^|<|>|≤|≥|≠|≈)"
)


def _math_tokens(text: str) -> list[str]:
    """Return math-bearing substrings in source order."""
    return [
        re.sub(r"\s+", "", match.group(0))
        for match in _TRANSLATION_PROTECTED_RE.finditer(str(text or ""))
    ]


def _preserves_math_tokens(source: str, localized: str) -> bool:
    # Order matters: a translated explanation must not reverse a ratio or equation.
    return _math_tokens(source) == _math_tokens(localized)


def _protect_parent_math(value: str, student_name: str = "") -> tuple[str, dict[str, str]]:
    """Lock math and any explicit mention of the selected student before translation."""
    protected: dict[str, str] = {}

    def replace(match: re.Match) -> str:
        kind = "NAME" if match.lastgroup == "student" else "MATH"
        token = f"⟦MB{kind}{len(protected):04d}⟧"
        protected[token] = match.group(0)
        return token

    pattern = _TRANSLATION_PROTECTED_RE
    if student_name:
        pattern = re.compile(rf"(?P<student>(?<!\w){re.escape(student_name)}(?!\w))|(?:{pattern.pattern})")
    return pattern.sub(replace, value), protected


def _restore_parent_math(value: str, protected: dict[str, str]) -> str:
    """Restore protected math, rejecting a translation that damaged a token."""
    restored = str(value or "")
    for token, original in protected.items():
        if restored.count(token) != 1:
            if token.startswith("⟦MBNAME"):
                raise ValueError("student_name_missing_or_duplicated")
            raise ValueError("protected_math_token_missing_or_duplicated")
        restored = restored.replace(token, original)
    return restored


def _translation_section(language_mode: str) -> str:
    return "Español" if language_mode == "English/Spanish" else "中文"


def _bilingual_parent_value(
    original: str,
    visible_value: str,
    language_mode: str,
) -> str:
    if language_mode == "English":
        return original
    return (
        f"English:\n{original}\n\n"
        f"{_translation_section(language_mode)}:\n{visible_value}"
    )


def _parent_translation_fallback(original: str, language_mode: str) -> str:
    if language_mode == "English/Spanish":
        return f"English:\n{original}"
    return _bilingual_parent_value(original, original, language_mode)


def _parent_translation_validation_error(
    original: str,
    candidate: Any,
    language_mode: str,
    protected: dict[str, str],
) -> tuple[str, str]:
    """Return (restored value, error code); validate one field independently."""
    clean_candidate = _clean_text(candidate)
    if not clean_candidate:
        return "", "empty_translation"

    try:
        restored = _restore_parent_math(clean_candidate, protected)
    except ValueError as exc:
        return "", str(exc)

    if not _preserves_math_tokens(original, restored):
        return "", "math_content_mismatch"

    # Names and abbreviations may remain unchanged. A complete English sentence may not.
    has_prose = len(re.findall(r"[A-Za-z]{2,}", original)) >= 2
    if has_prose and restored.casefold() == original.casefold():
        return "", "source_copied_without_translation"

    if (
        language_mode == "English/Chinese"
        and has_prose
        and not re.search(r"[\u3400-\u9fff]", restored)
    ):
        return "", "target_language_missing"

    return restored, ""


def _log_parent_translation_failure(field: str, rule: str, attempt: int) -> None:
    # Log the stable field path and rule only; never write report text to logs.
    print(
        "PARENT LOCALIZATION FIELD ERROR: "
        f"field={field!r} rule={rule} attempt={attempt}",
        flush=True,
    )


def _invoke_parent_translation(
    source: dict[str, str],
    language_mode: str,
    student_name: str = "",
    retry_context: dict | None = None,
) -> tuple[dict[str, Any], dict[str, dict[str, str]], str]:
    """Translate complete fields while math remains locked behind placeholders."""
    target_section = _translation_section(language_mode)
    model_source: dict[str, str] = {}
    token_maps: dict[str, dict[str, str]] = {}
    passthrough: dict[str, str] = {}
    retry_errors = (retry_context or {}).get("field_errors", {})
    for key, value in source.items():
        protected_text, protected = _protect_parent_math(value, student_name if language_mode == "English/Spanish" else "")
        token_maps[key] = protected
        prose_only = protected_text
        for token in protected:
            prose_only = prose_only.replace(token, "")
        if re.search(r"[A-Za-z]", prose_only):
            if language_mode == "English/Spanish":
                for token, literal in list(protected.items()):
                    if token.startswith("⟦MBMATH") and re.fullmatch(_MATH_NUMBER, literal):
                        del protected[token]
                        replacement = literal
                        if retry_errors.get(key) == "math_content_mismatch":
                            # Keep the value readable, but require the exact numeral on retry.
                            replacement = f"{token[:-1]}:{literal}⟧"
                            protected[replacement] = literal
                        protected_text = protected_text.replace(token, replacement)
            model_source[key] = protected_text
        else:
            passthrough[key] = protected_text

    if not model_source:
        return passthrough, token_maps, ""

    llm = ChatOpenAI(
        model=LLM_MODEL,
        temperature=0,
        api_key=os.getenv("OPENAI_API_KEY"),
        timeout=60,
        max_retries=0,
    )
    field_guidance = (
        "Preserve the meaning and logical sequence of ideas."
        if language_mode == "English/Spanish" else "Preserve the meaning and sentence order."
    )
    system_prompt = (
        "You are the Parent localization layer for a Grade 6 math tutoring app.\n"
        f"Translate every natural-language English value completely into {target_section}.\n"
        f"Each value is one complete field. {field_guidance}\n"
        "Tokens such as ⟦MBMATH0000⟧ stand for locked source math. Copy every such token "
        "exactly once, unchanged, attached to the same quantity and unit. Preserve the order of values in the math.\n"
        "Return ONLY one flat JSON object. Copy every supplied key exactly once and map "
        "it directly to one translated string. Do not return arrays or nested objects.\n"
        "Keep student names unchanged. Do not add, remove, solve, or reinterpret content. For Chinese grade phrases put the locked grade numeral before 年级; never duplicate it in words and digits."
    )
    if language_mode == "English/Spanish":
        system_prompt += (
            "\nWrite conversational Spanish that a family can read aloud. Keep the source facts, "
            "but phrase each idea as it would be spoken in Spanish. Use a consistent, familiar tú "
            "when speaking directly to the caregiver or child. "
            "In parent_question and practice questions, keep the story in its original person; "
            "address the child only where the English does. If a caregiver is told to ask a question, "
            "keep the surrounding instruction addressed to the caregiver and the question to the child. "
            "Construye cada pregunta a partir de la oración con la que se respondería en español. "
            "Sustituye el dato desconocido por el interrogativo conservando su función en esa oración. "
            "Conserva la preposición si la exige el verbo o la relación expresada; si la cantidad "
            "es un sujeto o un objeto directo de cosa sin preposición, tampoco la lleva al preguntar. "
            "Practice encouragement is something the caregiver says to the child. Summaries describe "
            "the child to the caregiver. Preserve intentional first-person speech and every ⟦MBNAME…⟧ "
            "in its original role. "
            "For listen_for and what_to_listen_for, write a short note a teacher would actually say "
            "to this parent. Treat the English lead-in as the purpose of the field, not as wording "
            "to translate. Ground the note in the moment the child explains or shows their work. "
            "Give each distinct observation its own short sentence. Use direct verbs and name "
            "the objects or numbers involved, so the parent knows what to notice. In parent_intro, "
            "use the same everyday register to tell the parent how to help. "
            "Keep numerals as digits and numbers written out as words in words. Do not introduce "
            "digits in place of words, including in unit-rate explanations. Keep each quantity "
            "attached to its original object. In prose, a number can also label a level or a "
            "position. Express it once, as an integral part of the Spanish phrase, with a "
            "Spanish numeric ordinal if appropriate. Do not spell it out and then append "
            "the digit as a second label. "
            "Translate each measure at the precision given in that English field. Ask whether "
            "your Spanish unit implies a particular utensil, size or conversion that the source "
            "never specifies. If so, use a neutral count of portions or measures instead. "
            "En una receta, «medidas de» puede expresar una cantidad sin capacidad definida; "
            "términos de volumen convencional, como «cucharaditas» o «cucharadas», solo son "
            "adecuados cuando el original especifica esa unidad. Con una unidad explícita, "
            "consérvala, también cuando en la misma frase haya otra medida sin tamaño definido. "
            "Before translating the fields, put a brief terminology note in the first JSON key "
            "__measure_choices. In that string list the actual measurement terms in these exercises, "
            "whether each is a defined unit or an unspecified count, and the Spanish term you chose "
            "at that same precision. Leave it empty when there are no measurement terms. For an "
            "undefined portion of an ingredient, choose a neutral measuring word even if a more "
            "specific kitchen utensil would sound plausible. Use these choices in the translated "
            "questions and corresponding answer keys."
        )
    messages = [SystemMessage(content=system_prompt)]
    if retry_context and language_mode == "English/Spanish":
        messages.append(HumanMessage(content=(
            "These fields failed validation. Keep the measurement terms already chosen for the "
            "related questions. For math_content_mismatch, preserve the digits and math in their "
            "original order, including the distinction between number words and digits. A token "
            "ending in a colon and a number stands for that literal number. Keep the entire token "
            "where the numeral belongs in the translated sentence. For a "
            "missing or duplicated token, copy each supplied token once. Prior terminology and "
            "validation results: " + json.dumps(retry_context, ensure_ascii=False)
        )))
    messages.append(HumanMessage(content=json.dumps(model_source, ensure_ascii=False, indent=2)))
    response = llm.invoke(messages)
    localized = _parse_json_object(response.content)
    if not isinstance(localized, dict):
        raise ValueError("translation_response_not_object")

    translated: dict[str, Any] = dict(passthrough)
    for key in model_source:
        translated[key] = localized.get(key)
    note = localized.get("__measure_choices")
    return translated, token_maps, note if isinstance(note, str) else ""


@st.cache_data(show_spinner=False, ttl=600)
def _localized_parent_bundle(
    bundle_json: str,
    language_mode: str,
    translation_version: str = _PARENT_TRANSLATION_VERSION,
    student_name: str = "",
) -> dict:
    """Localize all main Parent summary strings in ONE cached LLM call.

    This is content-generic: no topic names, math chapters, object names,
    or special phrases are translated with a fixed lookup table.
    """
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

    if language_mode == "English" or not clean_source:
        return clean_source

    if not os.getenv("OPENAI_API_KEY"):
        # Do not fabricate a partial translation when localization is unavailable.
        raise RuntimeError("Parent translation is unavailable")

    try:
        # translation_version deliberately participates in the cache key.
        _ = translation_version
        localized, token_maps, terminology = _invoke_parent_translation(
            clean_source,
            language_mode,
            student_name,
        )
        result: dict[str, str] = {}
        failed: dict[str, str] = {}
        for key, original in clean_source.items():
            translated, error = _parent_translation_validation_error(
                original,
                localized.get(key),
                language_mode,
                token_maps.get(key, {}),
            )
            if error:
                failed[key] = error
                _log_parent_translation_failure(key, error, 1)
            else:
                result[key] = _bilingual_parent_value(
                    original,
                    translated,
                    language_mode,
                )

        # Retry only the rejected fields once.  Good fields from the first call
        # remain valid and are never discarded because of an unrelated field.
        if failed:
            retry_source = {key: clean_source[key] for key in failed}
            try:
                retry_values, retry_tokens, _ = _invoke_parent_translation(
                    retry_source,
                    language_mode,
                    student_name,
                    retry_context={"terminology": terminology, "field_errors": failed},
                )
            except Exception as exc:
                print(
                    "PARENT LOCALIZATION RETRY ERROR: "
                    f"type={type(exc).__name__}",
                    flush=True,
                )
                retry_values, retry_tokens = {}, {}

            for key in failed:
                original = clean_source[key]
                translated, retry_error = _parent_translation_validation_error(
                    original,
                    retry_values.get(key),
                    language_mode,
                    retry_tokens.get(key, {}),
                )
                if retry_error:
                    _log_parent_translation_failure(key, retry_error, 2)
                    # Keep the requested page language.  Only this field falls
                    # back to its safe English source.
                    result[key] = _parent_translation_fallback(original, language_mode)
                else:
                    result[key] = _bilingual_parent_value(
                        original,
                        translated,
                        language_mode,
                    )

        return result

    except Exception as exc:
        print("PARENT LOCALIZATION ERROR:", repr(exc), flush=True)
        raise RuntimeError("Parent translation failed") from exc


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
def _cached_parent_summary(
    student_json: str,
    student_id: str,
    parent_report_language: str = "English",
) -> dict:
    """Generate the Parent source report in English, independent of child preference."""
    student = json.loads(student_json)

    for profile_key in ("context_profile", "learner_profile"):
        profile = student.get(profile_key)
        if not isinstance(profile, dict):
            continue
        learner = profile.get("learner")
        if isinstance(learner, dict):
            learner = dict(learner)
            learner["language_preference"] = parent_report_language
            profile = dict(profile)
            profile["learner"] = learner
            student[profile_key] = profile

    return generate_parent_summary(
        student,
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

    return readable_topic(pattern.sub(repl, text))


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
    return readable_topic(_expand_parent_topic_name(raw_topic), micro_skill_id=diagnosis.get("micro_skill_id") or record.get("micro_skill_id") or "")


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
    last_seen: dict[str, int] = {}

    for index, record in enumerate(history):
        timestamp = str(record.get("timestamp") or "").strip()
        if timestamp:
            if not first_timestamp:
                first_timestamp = timestamp
            last_timestamp = timestamp

        topic = _history_topic(record)
        if topic:
            topic_counts[topic] = topic_counts.get(topic, 0) + 1
            last_seen[topic] = index

    ranked_topics = sorted(
        topic_counts,
        key=lambda item: (-last_seen[item], -topic_counts[item], item.casefold()),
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
        r"^```(?:json)?\s*|\s*```$",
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


def _generate_practice_set(student: dict, language_mode: str = "English") -> dict:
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
                    + "\n\nStrict language instruction for every parent-facing string value:\n"
                    + build_language_instruction(language_mode)
                    + "\nFor bilingual modes, EACH human-facing string field in the JSON "
                      "must contain both language sections so the Parent voice controls "
                      "can play the languages independently. Keep JSON keys unchanged."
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


@st.cache_data(show_spinner=False, max_entries=128)
def _cached_practice_set(student_json: str) -> dict:
    # Language changes reuse the same questions and answer key.
    return _generate_practice_set(json.loads(student_json), "English")


def _practice_translation_fields(value, path=()) -> dict:
    if isinstance(value, dict):
        return {key: text for name, child in value.items()
                for key, text in _practice_translation_fields(child, path + (name,)).items()}
    if isinstance(value, list):
        return {key: text for index, child in enumerate(value)
                for key, text in _practice_translation_fields(child, path + (index,)).items()}
    if isinstance(value, str) and value.strip():
        return {"practice:" + json.dumps(path): value}
    return {}


def _translated_practice(value, translations: dict, path=()):
    if isinstance(value, dict):
        return {name: _translated_practice(child, translations, path + (name,)) for name, child in value.items()}
    if isinstance(value, list):
        return [_translated_practice(child, translations, path + (index,)) for index, child in enumerate(value)]
    return translations.get("practice:" + json.dumps(path), value) if isinstance(value, str) else value


def _parent_language_snapshot(student_id: str, requested: str, bundle: dict, practice: dict, student_name: str = "") -> dict:
    source = {**bundle, **_practice_translation_fields(practice)}
    source_json = json.dumps(source, ensure_ascii=False, sort_keys=True)
    key = f"parent_language_snapshot::{student_id}"
    previous = st.session_state.get(key)
    try:
        localized = _localized_parent_bundle(
            source_json,
            requested,
            _PARENT_TRANSLATION_VERSION,
            student_name,
        )
    except RuntimeError:
        st.warning("Some translated content could not be loaded; safe source text is shown for those fields. / 部分翻译暂时无法加载，相应位置保留安全原文。 / Parte de la traducción no pudo cargarse; esos campos muestran el texto original.")
        if (
            previous
            and previous.get("source") == source_json
            and previous.get("language") == requested
            and previous.get("translation_version") == _PARENT_TRANSLATION_VERSION
        ):
            return previous
        # Keep the selector and the displayed page in the requested mode.  A
        # transport-level failure may fall back field-by-field to safe English,
        # but must never silently switch the whole page back to another mode.
        localized = {
            name: _parent_translation_fallback(text, requested)
            for name, text in source.items()
            if _clean_text(text)
        }
    result = {"source": source_json, "language": requested,
              "translation_version": _PARENT_TRANSLATION_VERSION,
              "bundle": {
                  name: localized.get(name, original)
                  for name, original in bundle.items()
              },
              "practice": _translated_practice(practice, localized)}
    st.session_state[key] = result
    return result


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
    language_mode: str,
    summary_text: str = "",
) -> None:
    history = _build_learning_history_summary(student)

    st.subheader(_ui_text("recent_learning_summary", language_mode))

    time_range = str(
        history.get("time_range")
        or _ui_text("not_recorded", language_mode)
    )
    st.caption(
        f"{_ui_text('time_range', language_mode)}: {time_range}"
    )

    if not summary_text:
        summary_text = _english_learning_period_text(history)

    if summary_text:
        with st.container(border=True):
            _render_clickable_parent_text(
                summary_text,
                student_id=student_id,
                target_id="recent_learning_summary",
                label=_ui_text("recent_learning_summary", language_mode),
                language_mode=language_mode,
            )
    else:
        st.info(_ui_text("no_learning_summary", language_mode))


def _render_parent_encouragement(encouragement_items: list[str], language_mode: str) -> None:
    visible_encouragement = []
    for item in (encouragement_items or []):
        selected = _selected_parent_text(item, language_mode)
        if selected:
            visible_encouragement.append(selected)

    if visible_encouragement:
        st.markdown(f"### {_ui_text('encouragement', language_mode)}")
        with st.container(border=True):
            items_html = "".join(
                '<li style="margin:0 0 0.55rem 0;line-height:1.55;">'
                + html.escape(item)
                + '</li>'
                for item in visible_encouragement
            )
            st.markdown(
                '<ul style="margin:0.15rem 0 0 1.15rem;padding-left:0.8rem;">'
                + items_html
                + '</ul>',
                unsafe_allow_html=True,
            )


def _render_parent_overview(
    student: dict,
    report: dict,
    *,
    student_id: str,
    language_mode: str,
    status: dict | None = None,
) -> None:
    name = _clean_text(student.get("name")) or "Your child"
    status = dict(status or _parent_status(student, report))

    st.subheader(_ui_text("how_doing", language_mode, name=name))
    st.caption(_ui_text("audio_hint", language_mode))

    sections = [
        (
            "going_well",
            _ui_text("going_well", language_mode),
            status["doing_well"],
        ),
        (
            "still_practicing",
            _ui_text("still_practicing", language_mode),
            status["still_practicing"],
        ),
        (
            "recent_focus",
            _ui_text("recent_focus", language_mode),
            status["recent_focus"],
        ),
    ]

    columns = st.columns(3)

    for column, (target_id, title, body) in zip(columns, sections):
        with column:
            with st.container(border=True):
                st.markdown(f"#### {title}")
                _render_parent_sentence_paragraphs(
                    body,
                    student_id=student_id,
                    target_id=target_id,
                    label=title,
                    language_mode=language_mode,
                )



def _render_parent_help(
    student: dict,
    report: dict,
    *,
    student_id: str,
    language_mode: str,
    status: dict | None = None,
) -> None:
    name = _clean_text(student.get("name")) or "your child"
    status = dict(status or _parent_status(student, report))

    st.subheader(_ui_text("how_help", language_mode, name=name))
    st.caption(_ui_text("audio_hint", language_mode))

    c1, c2 = st.columns(2)

    with c1:
        with st.container(border=True):
            st.markdown(f"#### {_ui_text('what_to_ask', language_mode)}")
            _render_clickable_parent_text(
                status["parent_question"],
                student_id=student_id,
                target_id="what_to_ask",
                label=_ui_text("what_to_ask", language_mode),
                language_mode=language_mode,
            )

    with c2:
        with st.container(border=True):
            st.markdown(f"#### {_ui_text('what_to_listen_for', language_mode)}")
            _render_clickable_parent_text(
                status["listen_for"],
                student_id=student_id,
                target_id="what_to_listen_for",
                label=_ui_text("what_to_listen_for", language_mode),
                language_mode=language_mode,
            )

    st.info(_ui_text("help_tip", language_mode))


def _render_home_practice(
    student: dict,
    *,
    student_id: str,
    language_mode: str,
    practice: dict,
) -> None:
    st.subheader(_ui_text("home_practice", language_mode))
    st.caption(_ui_text("audio_hint", language_mode))

    top1, top2 = st.columns([2, 1])
    with top1:
        focus = _clean_text(
            practice.get("focus")
            or "Today’s math practice"
        )
        intro = _clean_text(
            practice.get("parent_intro") or ""
        )

        st.markdown(f"### {_ui_text('practice_focus', language_mode)}")
        _render_clickable_parent_text(
            focus,
            student_id=student_id,
            target_id="practice_focus",
            label=_ui_text("practice_focus", language_mode),
            language_mode=language_mode,
        )

        if intro:
            _render_clickable_parent_text(
                intro,
                student_id=student_id,
                target_id="practice_intro",
                label=_ui_text("practice_focus", language_mode),
                language_mode=language_mode,
            )

    with top2:
        with st.container(border=True):
            st.caption(_ui_text("estimated_time", language_mode))
            st.markdown(
                f"### {practice.get('estimated_minutes', 10)} "
                f"{_ui_text('minutes', language_mode)}"
            )

    for item in practice.get("questions") or []:
        number = int(item.get("number") or 0)
        question_text = _clean_text(item.get("question"))

        with st.container(border=True):
            label = _selected_parent_text(
                _clean_text(item.get("label")) or _ui_text("practice", language_mode),
                language_mode,
            )
            focus_area = _selected_parent_text(
                _clean_text(item.get("focus_area")),
                language_mode,
            )
            st.caption(
                f"{label} · {focus_area}"
                if focus_area
                else label
            )
            st.markdown(f"## {number}.")
            _render_clickable_parent_text(
                question_text,
                student_id=student_id,
                target_id=f"practice_question_{number}",
                label=f"{_ui_text('practice', language_mode)} {number}",
                language_mode=language_mode,
            )

    listen = _clean_text(practice.get("what_to_listen_for"))
    if listen:
        st.markdown(f"#### {_ui_text('practice_listen', language_mode)}")
        _render_clickable_parent_text(
            listen,
            student_id=student_id,
            target_id="practice_listen_for",
            label=_ui_text("what_to_listen_for", language_mode),
            language_mode=language_mode,
        )

    encouragement = _clean_text(practice.get("encouragement"))
    if encouragement:
        st.markdown(f"#### {_ui_text('you_can_say', language_mode)}")
        _render_clickable_parent_text(
            encouragement,
            student_id=student_id,
            target_id="practice_encouragement",
            label=_ui_text("you_can_say", language_mode),
            language_mode=language_mode,
        )

    with st.expander(
        _ui_text("answer_key", language_mode),
        expanded=False,
    ):
        st.caption(_ui_text("answer_key_tip", language_mode))
        answer_map = {
            int(item.get("number") or 0): item
            for item in (practice.get("answer_key") or [])
            if isinstance(item, dict)
        }

        for question in practice.get("questions") or []:
            number = int(question.get("number") or 0)
            answer = answer_map.get(number, {})
            answer_text = _clean_text(answer.get("answer")) or _ui_text(
                "answer_unavailable",
                language_mode,
            )
            explanation = _clean_text(answer.get("explanation"))

            with st.container(border=True):
                st.markdown(f"## {number}.")
                _render_clickable_parent_text(
                    answer_text,
                    student_id=student_id,
                    target_id=f"answer_{number}",
                    label=f"Answer {number}",
                    language_mode=language_mode,
                )
                if explanation:
                    _render_clickable_parent_text(
                        explanation,
                        student_id=student_id,
                        target_id=f"answer_explanation_{number}",
                        label=f"Answer explanation {number}",
                        language_mode=language_mode,
                    )


def render():
    st.markdown(
        """
        <style>
        /* Parent page: compact circular speaker buttons only. */
        div[class*="st-key-parent_speaker_"] button {
            width: 2rem !important;
            min-width: 2rem !important;
            height: 2rem !important;
            min-height: 2rem !important;
            padding: 0 !important;
            border-radius: 999px !important;
            line-height: 1 !important;
        }

        div[class*="st-key-parent_speaker_"] button p {
            font-size: 0.9rem !important;
            line-height: 1 !important;
            margin: 0 !important;
        }

        div[data-testid="stCaptionContainer"] p {
            font-size: 1.05rem !important;
            line-height: 1.45 !important;
        }

        div[data-testid="stMarkdownContainer"] p {
            font-size: 1.12rem;
            line-height: 1.55;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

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

    default_index = (
        student_ids.index(active_student_id)
        if active_student_id in student_ids
        else 0
    )

    selected_student_id = st.selectbox(
        "Select a child / 选择孩子 / Seleccionar un niño",
        options=student_ids,
        index=default_index,
        format_func=lambda student_id: (
            student_records[student_id].get(
                "name",
                student_id.capitalize(),
            )
        ),
        key="parent_child_selector",
    )

    student_id = selected_student_id
    student = student_records[student_id]

    # The selector changes the whole Parent page using the existing language modes.
    language_mode = _render_parent_language_switch(student_id)

    report = _cached_parent_summary(
        _student_json_for_agent(student),
        student_id,
        "English",
    )

    name = student.get("name", student_id.capitalize())

    raw_status = _parent_status(student, report)
    history = _build_learning_history_summary(student)

    learning_topics = [
        _clean_text(item.get("topic"))
        for item in (history.get("coverage") or [])[:6]
        if isinstance(item, dict) and _clean_text(item.get("topic"))
    ]
    encouragement_source = _parent_encouragement_items(student, report)

    raw_parent_bundle = {
        "headline": _clean_text(report.get("headline")),
        "doing_well": _clean_text(raw_status.get("doing_well")),
        "still_practicing": _clean_text(raw_status.get("still_practicing")),
        "recent_focus": _clean_text(raw_status.get("recent_focus")),
        "parent_question": _clean_text(raw_status.get("parent_question")),
        "listen_for": _clean_text(raw_status.get("listen_for")),
        "basis": _clean_text(report.get("basis")),
    }

    for index, topic in enumerate(learning_topics, start=1):
        raw_parent_bundle[f"learning_topic_{index}"] = topic

    for index, item in enumerate(encouragement_source, start=1):
        raw_parent_bundle[f"encouragement_{index}"] = item

    practice = _cached_practice_set(_student_json_for_agent(student))
    snapshot = _parent_language_snapshot(student_id, language_mode, raw_parent_bundle, practice, student_name=_clean_text(name))
    language_mode = snapshot["language"]
    localized_parent_bundle = snapshot["bundle"]
    st.subheader(_ui_text("parent_view", language_mode, name=name))
    st.caption(_ui_text("family_desc", language_mode))
    st.caption(_ui_text("audio_hint", language_mode))

    parent_bundle = {
        key: _clean_text(
            localized_parent_bundle.get(key)
            or original
        )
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

    localized_topics = [
        parent_bundle.get(f"learning_topic_{index}", "")
        for index in range(1, len(learning_topics) + 1)
    ]
    localized_encouragement = [
        parent_bundle.get(f"encouragement_{index}", "")
        for index in range(1, len(encouragement_source) + 1)
    ]

    _render_parent_encouragement(localized_encouragement, language_mode)

    _render_numbered_learning_summary(
        student,
        student_id=student_id,
        language_mode=language_mode,
        headline=parent_bundle.get("headline", ""),
        topics=localized_topics,
    )

    st.divider()

    _render_parent_overview(
        student,
        report,
        student_id=student_id,
        language_mode=language_mode,
        status=localized_status,
    )

    st.divider()

    _render_parent_help(
        student,
        report,
        student_id=student_id,
        language_mode=language_mode,
        status=localized_status,
    )

    st.divider()

    _render_home_practice(
        student,
        student_id=student_id,
        language_mode=language_mode,
        practice=snapshot["practice"],
    )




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
