"""Shared student voice / read-aloud support for MathBridge.

Design boundary
---------------
Voice is an accessibility / reading-support layer only.  It never changes
mathematical validation, hint level, prerequisite routing, or mastery state.

This module intentionally uses the browser's Web Speech API instead of an LLM
or server-side TTS call.  That keeps read-aloud lightweight for concurrent
students and avoids another model/API request on every click.
"""
from __future__ import annotations

import hashlib
import html
import json
import re
from datetime import datetime, timezone
from typing import Any

import streamlit as st
import streamlit.components.v1 as components


VOICE_MANUAL_KINDS = {
    "problem",
    "similar_problem",
    "vocabulary",
    "hint",
    "diagnostic",
    "prerequisite_probe",
    "remediation",
    "independent_check",
    "instruction",
}

# The Overview toggle says "Automatically read new questions aloud".  Hints
# and remediation explanations still receive a manual Listen button, but they
# are deliberately not auto-played.
VOICE_AUTOREAD_KINDS = {
    "problem",
    "similar_problem",
    "vocabulary",
    "diagnostic",
    "prerequisite_probe",
    "independent_check",
}


def _contains_cjk(text: str) -> bool:
    return bool(re.search(r"[\u3400-\u4dbf\u4e00-\u9fff]", str(text or "")))


def _looks_spanish(text: str) -> bool:
    value = f" {str(text or '').casefold()} "
    if re.search(r"[áéíóúñü¿¡]", value):
        return True
    markers = (
        " el ", " la ", " los ", " las ", " una ", " un ", " de ",
        " razón ", " fracción ", " divide ", " dividido ", " cuánto ",
        " cuántos ", " compara ", " encuentra ", " respuesta ",
    )
    return sum(marker in value for marker in markers) >= 2


def resolve_voice_locale(language_preference: str | None, text: str) -> str:
    """Resolve a browser TTS locale without changing the visible text."""
    pref = str(language_preference or "English").strip().casefold()

    if pref == "chinese":
        return "zh-CN"
    if pref == "spanish":
        return "es-US"
    if pref in {"english/chinese", "chinese/english"}:
        return "zh-CN" if _contains_cjk(text) else "en-US"
    if pref in {"english/spanish", "spanish/english"}:
        return "es-US" if _looks_spanish(text) else "en-US"
    return "en-US"


def _strip_markdown(text: str) -> str:
    value = str(text or "")
    value = re.sub(r"```(?:[a-zA-Z0-9_+-]+)?\s*", " ", value)
    value = value.replace("```", " ")
    value = re.sub(r"`([^`]*)`", r"\1", value)
    value = re.sub(r"!\[[^\]]*\]\([^)]*\)", " ", value)
    value = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", value)
    value = re.sub(r"^\s{0,3}#{1,6}\s*", "", value, flags=re.MULTILINE)
    value = re.sub(r"^\s*[-*+]\s+", "", value, flags=re.MULTILINE)
    value = re.sub(r"^\s*\d+[.)]\s+", "", value, flags=re.MULTILINE)
    value = value.replace("**", "").replace("__", "").replace("~~", "")
    return value


def _replace_latex_fractions(value: str, over_word: str) -> str:
    # Numeric/simple-symbol fractions only; deliberately deterministic.
    pattern = re.compile(r"\\frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}")
    for _ in range(4):
        new_value = pattern.sub(rf"\1 {over_word} \2", value)
        if new_value == value:
            break
        value = new_value
    return value


def prepare_speech_text(
    text: str,
    language_preference: str | None = "English",
) -> str:
    """Convert visible tutoring text into deterministic TTS-friendly text.

    This is intentionally not an LLM transformation.  It only normalizes
    markdown and common school-math notation so the browser reads symbols more
    naturally.
    """
    value = html.unescape(_strip_markdown(text))
    locale = resolve_voice_locale(language_preference, value)

    # Remove common LaTeX wrappers while preserving their contents.
    value = value.replace("\\(", " ").replace("\\)", " ")
    value = value.replace("\\[", " ").replace("\\]", " ")
    value = value.replace("$", " ")

    if locale.startswith("zh"):
        words = {
            "divide": " 除以 ",
            "times": " 乘以 ",
            "equals": " 等于 ",
            "ratio": " 比 ",
            "over": " 分之 ",  # reordered for numeric fractions below
            "plus": " 加 ",
            "minus": " 减 ",
            "lt": " 小于 ",
            "gt": " 大于 ",
            "le": " 小于等于 ",
            "ge": " 大于等于 ",
        }
    elif locale.startswith("es"):
        words = {
            "divide": " dividido por ",
            "times": " por ",
            "equals": " igual a ",
            "ratio": " a ",
            "over": " sobre ",
            "plus": " más ",
            "minus": " menos ",
            "lt": " menor que ",
            "gt": " mayor que ",
            "le": " menor o igual que ",
            "ge": " mayor o igual que ",
        }
    else:
        words = {
            "divide": " divided by ",
            "times": " times ",
            "equals": " equals ",
            "ratio": " to ",
            "over": " over ",
            "plus": " plus ",
            "minus": " minus ",
            "lt": " less than ",
            "gt": " greater than ",
            "le": " less than or equal to ",
            "ge": " greater than or equal to ",
        }

    value = _replace_latex_fractions(value, words["over"].strip())

    # Common TeX operator names that may survive visible markdown.
    value = re.sub(r"\\times\b", words["times"], value)
    value = re.sub(r"\\div\b", words["divide"], value)
    value = re.sub(r"\\cdot\b", words["times"], value)
    value = re.sub(r"\\leq?\b", words["le"], value)
    value = re.sub(r"\\geq?\b", words["ge"], value)

    # Fractions before slash cleanup.  For Chinese, denominator comes first in
    # spoken form (3/4 -> 4分之3).
    if locale.startswith("zh"):
        value = re.sub(
            r"(?<![\w.])(\d+)\s*/\s*(\d+)(?![\w.])",
            lambda m: f" {m.group(2)}分之{m.group(1)} ",
            value,
        )
    else:
        value = re.sub(
            r"(?<![\w.])(\d+)\s*/\s*(\d+)(?![\w.])",
            lambda m: f" {m.group(1)}{words['over']}{m.group(2)} ",
            value,
        )

    # Ratios.  This is a math-specific layer, so numeric colon notation is read
    # as a ratio rather than clock time.
    value = re.sub(
        r"(?<!\d)(-?\d+(?:\.\d+)?)\s*:\s*(-?\d+(?:\.\d+)?)(?!\d)",
        lambda m: f" {m.group(1)}{words['ratio']}{m.group(2)} ",
        value,
    )

    # Exponents commonly used in school math.
    if locale.startswith("zh"):
        value = re.sub(r"([A-Za-z0-9]+)\s*\^\s*2\b", r"\1 的平方", value)
        value = re.sub(r"([A-Za-z0-9]+)\s*\^\s*3\b", r"\1 的立方", value)
    elif locale.startswith("es"):
        value = re.sub(r"([A-Za-z0-9]+)\s*\^\s*2\b", r"\1 al cuadrado", value)
        value = re.sub(r"([A-Za-z0-9]+)\s*\^\s*3\b", r"\1 al cubo", value)
    else:
        value = re.sub(r"([A-Za-z0-9]+)\s*\^\s*2\b", r"\1 squared", value)
        value = re.sub(r"([A-Za-z0-9]+)\s*\^\s*3\b", r"\1 cubed", value)

    # Operator symbols.  Order matters for <= / >= before < / >.
    replacements = [
        ("≤", words["le"]), ("≥", words["ge"]),
        ("<=", words["le"]), (">=", words["ge"]),
        ("÷", words["divide"]), ("×", words["times"]),
        ("·", words["times"]), ("=", words["equals"]),
        ("<", words["lt"]), (">", words["gt"]),
        ("+", words["plus"]), ("−", words["minus"]),
    ]
    for old, new in replacements:
        value = value.replace(old, new)

    # A simple implicit multiplication case such as 6(x + 4).  Preserve the
    # grouping explicitly instead of letting TTS run the tokens together.
    if locale.startswith("zh"):
        value = re.sub(r"([A-Za-z0-9.]+)\s*\(", r"\1 乘以括号 ", value)
        value = value.replace(")", " 括号结束 ")
    elif locale.startswith("es"):
        value = re.sub(r"([A-Za-z0-9.]+)\s*\(", r"\1 por, abre paréntesis, ", value)
        value = value.replace(")", ", cierra paréntesis, ")
    else:
        value = re.sub(r"([A-Za-z0-9.]+)\s*\(", r"\1 times the quantity ", value)
        value = value.replace(")", ", end quantity, ")

    value = value.replace("%", " percent " if not locale.startswith("zh") else " 百分之 ")
    value = re.sub(r"\\[A-Za-z]+", " ", value)  # leftover TeX commands
    value = value.replace("{", " ").replace("}", " ")
    value = re.sub(r"[\t\r\n]+", ". ", value)
    value = re.sub(r"\s+", " ", value).strip()
    value = re.sub(r"(?:\.\s*){2,}", ". ", value)
    return value


def _browser_speech_script(
    *,
    text: str = "",
    locale: str = "en-US",
    rate: float = 0.90,
    cancel_only: bool = False,
) -> str:
    """Build one browser Web Speech command.

    The command prefers the parent page's SpeechSynthesis object when the
    Streamlit component sandbox allows it. That gives every message/language
    button one shared playback queue, so starting English can interrupt Chinese
    and vice versa. It falls back to the component-local object when parent
    access is unavailable.
    """
    safe_text = json.dumps(str(text or ""), ensure_ascii=False)
    safe_locale = json.dumps(str(locale or "en-US"), ensure_ascii=False)
    safe_rate = max(0.75, min(float(rate), 1.05))
    safe_cancel_only = "true" if cancel_only else "false"

    return f"""
    <html><body style="margin:0;padding:0;height:0;overflow:hidden;">
    <script>
    (() => {{
      const text = {safe_text};
      const locale = {safe_locale};
      const cancelOnly = {safe_cancel_only};

      const resolveSynth = () => {{
        try {{
          if (window.parent && window.parent.speechSynthesis) {{
            return window.parent.speechSynthesis;
          }}
        }} catch (e) {{}}

        try {{
          if (window.top && window.top.speechSynthesis) {{
            return window.top.speechSynthesis;
          }}
        }} catch (e) {{}}

        return window.speechSynthesis || null;
      }};

      const synth = resolveSynth();
      if (!synth) return;

      // Every play action interrupts the current utterance first.
      synth.cancel();

      if (cancelOnly || !text) return;

      const normalize = (value) => (value || '').toLowerCase().trim();
      const base = normalize(locale).split('-')[0];

      const blockedTokens = [
        'albert', 'bad news', 'bahh', 'bells', 'boing', 'bubbles', 'cellos',
        'deranged', 'fred', 'good news', 'hysterical', 'jester', 'organ',
        'pipe organ', 'princess', 'ralph', 'superstar', 'trinoids',
        'whisper', 'wobble', 'zarvox'
      ];

      const preferredByLanguage = {{
        'en': [
          'ava (premium)', 'ava premium', 'ava (enhanced)', 'ava enhanced',
          'samantha (premium)', 'samantha premium',
          'samantha (enhanced)', 'samantha enhanced',
          'allison (premium)', 'allison premium',
          'zoe (premium)', 'zoe premium',
          'microsoft aria online', 'microsoft jenny online',
          'microsoft aria', 'microsoft jenny',
          'google us english', 'samantha', 'ava', 'allison', 'zoe',
          'susan', 'karen', 'moira', 'tessa', 'victoria'
        ],
        'es': [
          'microsoft elvira online', 'microsoft dalia online',
          'google español', 'google espanol', 'mónica', 'monica',
          'paulina', 'luciana', 'soledad'
        ],
        'zh': [
          'microsoft xiaoxiao online', 'microsoft yunxi online',
          'google 普通话', 'tingting', 'meijia', 'sin-ji', 'li-mu'
        ]
      }};

      const isBlocked = (voice) => {{
        const name = normalize(voice && voice.name);
        return blockedTokens.some(token => name.includes(token));
      }};

      const scoreVoice = (voice) => {{
        if (!voice || isBlocked(voice)) return -100000;

        const name = normalize(voice.name);
        const lang = normalize(voice.lang);
        let score = 0;

        if (lang === normalize(locale)) score += 500;
        else if (lang.startsWith(base)) score += 300;
        else return -100000;

        if (name.includes('premium')) score += 900;
        if (name.includes('enhanced')) score += 800;
        if (name.includes('natural')) score += 800;
        if (name.includes('online')) score += 180;

        const preferred = preferredByLanguage[base] || [];
        preferred.forEach((token, index) => {{
          if (name.includes(token)) score += 700 - Math.min(index * 12, 500);
        }});

        if (voice.default) score += 30;
        if (voice.localService) score += 10;

        return score;
      }};

      const chooseBestVoice = () => {{
        const voices = synth.getVoices() || [];
        const candidates = voices
          .map(v => ({{ voice: v, score: scoreVoice(v) }}))
          .filter(item => item.score > -100000)
          .sort((a, b) => b.score - a.score);
        return candidates.length ? candidates[0].voice : null;
      }};

      let alreadySpoken = false;
      const speak = () => {{
        if (alreadySpoken) return;
        alreadySpoken = true;

        // Cancel again immediately before enqueueing, in case another control
        // started speech while voices were loading.
        synth.cancel();

        const utterance = new SpeechSynthesisUtterance(text);
        utterance.lang = locale;
        utterance.rate = {safe_rate:.2f};
        utterance.pitch = 1.0;
        utterance.volume = 1.0;

        const bestVoice = chooseBestVoice();
        if (bestVoice) {{
          utterance.voice = bestVoice;
          if (bestVoice.lang) utterance.lang = bestVoice.lang;
        }}

        synth.speak(utterance);
      }};

      if ((synth.getVoices() || []).length) {{
        speak();
      }} else {{
        const handler = () => {{
          synth.removeEventListener('voiceschanged', handler);
          speak();
        }};
        synth.addEventListener('voiceschanged', handler);
        setTimeout(() => {{
          synth.removeEventListener('voiceschanged', handler);
          speak();
        }}, 500);
      }}
    }})();
    </script></body></html>
    """


def _speak_once(text: str, locale: str, *, rate: float = 0.90) -> None:
    """Speak one utterance, interrupting any voice already playing."""
    if not str(text or "").strip():
        return
    components.html(
        _browser_speech_script(
            text=text,
            locale=locale,
            rate=rate,
            cancel_only=False,
        ),
        height=1,
        scrolling=False,
    )


def _stop_speech() -> None:
    """Immediately cancel the browser speech queue."""
    components.html(
        _browser_speech_script(cancel_only=True),
        height=1,
        scrolling=False,
    )


def _language_mode(language_preference: str | None) -> str:
    """Match the three language modes exposed by the current Student Profile."""
    value = (
        str(language_preference or "English")
        .strip()
        .casefold()
        .replace(" ", "")
    )

    if value in {
        "english/chinese",
        "english-chinese",
        "chinese/english",
        "chinese-english",
    }:
        return "english/chinese"

    if value in {
        "english/spanish",
        "english-spanish",
        "spanish/english",
        "spanish-english",
    }:
        return "english/spanish"

    return "english"


def _find_section_marker(text: str, labels: tuple[str, ...]) -> re.Match | None:
    """Find a language heading at the start of any line."""
    label_pattern = "|".join(re.escape(label) for label in labels)
    return re.search(
        rf"(?im)^\s*(?:\*\*)?(?:{label_pattern})(?:\*\*)?\s*:\s*",
        str(text or ""),
    )


def _split_bilingual_sections(
    text: str,
    language_preference: str | None,
) -> tuple[tuple[str, str, str], tuple[str, str, str]] | None:
    """Split visible bilingual content into independently playable sections.

    Detect the language pair from the actual rendered text first. This avoids a
    stale profile/session value hiding a valid second-language button.
    """
    raw = str(text or "").strip()
    if not raw:
        return None

    english_marker = _find_section_marker(raw, ("English",))
    spanish_marker = _find_section_marker(
        raw,
        ("Español", "Espanol", "Spanish"),
    )
    chinese_marker = _find_section_marker(
        raw,
        ("中文", "Chinese"),
    )

    def _split(
        second_marker: re.Match,
        *,
        second_button: str,
        second_locale: str,
    ):
        if not english_marker or not second_marker:
            return None

        if english_marker.start() < second_marker.start():
            english_text = raw[
                english_marker.end():second_marker.start()
            ].strip()
            second_text = raw[second_marker.end():].strip()
        else:
            second_text = raw[
                second_marker.end():english_marker.start()
            ].strip()
            english_text = raw[english_marker.end():].strip()

        if not english_text or not second_text:
            return None

        return (
            ("🔊 English", "en-US", english_text),
            (second_button, second_locale, second_text),
        )

    # Content is authoritative for the voice buttons.
    if english_marker and spanish_marker:
        return _split(
            spanish_marker,
            second_button="🔊 Español",
            second_locale="es-US",
        )

    if english_marker and chinese_marker:
        return _split(
            chinese_marker,
            second_button="🔊 中文",
            second_locale="zh-CN",
        )

    # If the Tutor omitted headings in Chinese bilingual mode, keep the safe
    # CJK line fallback. Spanish is not guessed without explicit headings.
    if _language_mode(language_preference) == "english/chinese":
        lines = [
            line.strip()
            for line in raw.splitlines()
            if line.strip()
        ]
        chinese_lines = [
            line for line in lines
            if _contains_cjk(line)
        ]
        english_lines = [
            line for line in lines
            if not _contains_cjk(line)
        ]
        if english_lines and chinese_lines:
            return (
                ("🔊 English", "en-US", "\n".join(english_lines)),
                ("🔊 中文", "zh-CN", "\n".join(chinese_lines)),
            )

    return None



def speak_text_language(
    text: str,
    language_preference: str | None,
    language_slot: str = "english",
) -> bool:
    """Immediately play one language from a visible Parent text block.

    language_slot:
      - "english"
      - "secondary"

    Starting playback always cancels the currently speaking utterance first.
    """
    visible_text = str(text or "").strip()
    if not visible_text:
        return False

    bilingual = _split_bilingual_sections(
        visible_text,
        language_preference,
    )

    if bilingual:
        selected = (
            bilingual[1]
            if str(language_slot).strip().casefold() == "secondary"
            else bilingual[0]
        )
        _, locale, section_text = selected

        selected_preference = (
            "Chinese"
            if locale.startswith("zh")
            else "Spanish"
            if locale.startswith("es")
            else "English"
        )

        speech_text = prepare_speech_text(
            section_text,
            selected_preference,
        )
        if speech_text:
            _speak_once(speech_text, locale)
            return True
        return False

    # Current single-language Parent mode is English.
    speech_text = prepare_speech_text(
        visible_text,
        "English",
    )
    if not speech_text:
        return False

    _speak_once(speech_text, "en-US")
    return True


def _stable_content_id(kind: str, text: str, key: str) -> str:
    digest = hashlib.sha1(
        f"{kind}|{key}|{text}".encode("utf-8", errors="ignore")
    ).hexdigest()[:16]
    return f"{kind}:{digest}"


def _record_voice_accessibility_event(
    *,
    content_id: str,
    kind: str,
    student_id: str | None,
    automatic: bool,
) -> None:
    """Record accessibility telemetry without touching math-support counters."""
    st.session_state.voice_used = True
    st.session_state.voice_use_count = int(
        st.session_state.get("voice_use_count", 0)
    ) + 1
    events = list(st.session_state.get("voice_accessibility_events", []))
    events.append({
        "content_id": content_id,
        "kind": kind,
        "student_id": str(student_id or ""),
        "automatic": bool(automatic),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "evidence_dimension": "reading_accessibility",
        "counts_as_hint": False,
        "counts_as_math_support": False,
        "changes_mastery": False,
    })
    # Bound session memory; this is telemetry, not the learning evidence ledger.
    st.session_state.voice_accessibility_events = events[-100:]


def render_listen_control(
    text: str,
    *,
    key: str,
    kind: str,
    language_preference: str | None = "English",
    auto_read_enabled: bool = False,
    student_id: str | None = None,
    label: str = "🔊 Listen",
    compact: bool = False,
) -> bool:
    """Render per-message read-aloud controls.

    Current Student Profile modes:

    English:
        English Play + Stop

    English/Chinese:
        English Play + Chinese Play + Stop

    English/Spanish:
        English Play + Spanish Play + Stop

    Starting any language cancels the currently playing utterance first.
    Voice controls remain accessibility-only and never alter tutoring,
    hint progression, diagnosis, prerequisite routing, or mastery.
    """
    kind = str(kind or "instruction").strip().lower()
    if kind not in VOICE_MANUAL_KINDS:
        return False

    visible_text = str(text or "").strip()
    if not visible_text:
        return False

    content_id = _stable_content_id(kind, visible_text, key)
    bilingual = _split_bilingual_sections(
        visible_text,
        language_preference,
    )

    auto_seen = st.session_state.setdefault("voice_auto_read_seen", {})
    should_auto = bool(
        auto_read_enabled
        and kind in VOICE_AUTOREAD_KINDS
        and not auto_seen.get(content_id)
    )

    # In bilingual mode, auto-read only the English section. The learner can
    # immediately switch to Chinese/Spanish with the second button; doing so
    # interrupts English first. This avoids forcing two full readings in a row.
    if should_auto:
        auto_seen[content_id] = True
        st.session_state.voice_auto_read_seen = auto_seen

        if bilingual:
            _, auto_locale, auto_visible_text = bilingual[0]
            auto_speech_text = prepare_speech_text(
                auto_visible_text,
                "English",
            )
        else:
            auto_locale = resolve_voice_locale(
                language_preference,
                visible_text,
            )
            auto_speech_text = prepare_speech_text(
                visible_text,
                language_preference,
            )

        if auto_speech_text:
            _record_voice_accessibility_event(
                content_id=content_id,
                kind=kind,
                student_id=student_id,
                automatic=True,
            )
            _speak_once(auto_speech_text, auto_locale)

    manually_played = False

    if bilingual:
        first, second = bilingual
        first_label, first_locale, first_visible = first
        second_label, second_locale, second_visible = second

        if compact:
            # Parent view: keep voice controls visually secondary and close to
            # the text instead of stretching them across the whole page.
            first_label = first_label.replace("🔊 ", "")
            second_label = second_label.replace("🔊 ", "")
            col_first, col_second, col_stop, _voice_spacer = st.columns(
                [0.75, 0.75, 0.45, 5.0]
            )
        else:
            col_first, col_second, col_stop = st.columns([1, 1, 0.8])

        with col_first:
            first_clicked = st.button(
                first_label,
                key=f"listen_en_{key}_{content_id}",
                use_container_width=not compact,
                help=(
                    "Read only the English part aloud. Starting it interrupts "
                    "any voice that is currently playing."
                ),
            )

        with col_second:
            second_clicked = st.button(
                second_label,
                key=f"listen_second_{key}_{content_id}",
                use_container_width=not compact,
                help=(
                    "Read only this language aloud. Starting it interrupts "
                    "any voice that is currently playing."
                ),
            )

        with col_stop:
            stop_clicked = st.button(
                "⏹" if compact else "⏹ Stop",
                key=f"stop_{key}_{content_id}",
                use_container_width=not compact,
                help="Stop the current reading immediately.",
            )

        if stop_clicked:
            _stop_speech()

        if first_clicked:
            speech_text = prepare_speech_text(first_visible, "English")
            if speech_text:
                _record_voice_accessibility_event(
                    content_id=f"{content_id}:en",
                    kind=kind,
                    student_id=student_id,
                    automatic=False,
                )
                _speak_once(speech_text, first_locale)
                manually_played = True

        if second_clicked:
            second_pref = (
                "Chinese"
                if second_locale.startswith("zh")
                else "Spanish"
            )
            speech_text = prepare_speech_text(
                second_visible,
                second_pref,
            )
            if speech_text:
                _record_voice_accessibility_event(
                    content_id=f"{content_id}:{second_locale}",
                    kind=kind,
                    student_id=student_id,
                    automatic=False,
                )
                _speak_once(speech_text, second_locale)
                manually_played = True

        return manually_played

    # Single-language mode.
    speech_text = prepare_speech_text(
        visible_text,
        language_preference,
    )
    if not speech_text:
        return False

    locale = "en-US"

    # The current profile exposes only standalone English plus the two
    # bilingual modes. Therefore the single-language control is always English.
    play_label = "🔊 English"

    if compact:
        play_label = play_label.replace("🔊 ", "")
        col_play, col_stop, _voice_spacer = st.columns([0.75, 0.45, 5.75])
    else:
        col_play, col_stop = st.columns([1, 0.8])

    with col_play:
        clicked = st.button(
            play_label,
            key=f"listen_{key}_{content_id}",
            use_container_width=not compact,
            help=(
                "Read this learning content aloud. Starting it interrupts "
                "any voice that is currently playing."
            ),
        )

    with col_stop:
        stop_clicked = st.button(
            "⏹" if compact else "⏹ Stop",
            key=f"stop_{key}_{content_id}",
            use_container_width=not compact,
            help="Stop the current reading immediately.",
        )

    if stop_clicked:
        _stop_speech()

    if clicked:
        _record_voice_accessibility_event(
            content_id=content_id,
            kind=kind,
            student_id=student_id,
            automatic=False,
        )
        _speak_once(speech_text, locale)
        manually_played = True

    return manually_played

