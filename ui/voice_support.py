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


def _speak_once(text: str, locale: str, *, rate: float = 0.90) -> None:
    """Render one browser TTS utterance using the most natural available voice.

    The previous implementation selected the first voice whose locale matched.
    Browser voice ordering is not a quality ranking and can surface novelty or
    synthetic-sounding system voices.  This version explicitly rejects novelty
    voices and ranks premium/enhanced/natural voices first, with sensible
    platform-specific fallbacks.
    """
    if not str(text or "").strip():
        return

    safe_text = json.dumps(str(text), ensure_ascii=False)
    safe_locale = json.dumps(str(locale), ensure_ascii=False)
    safe_rate = max(0.75, min(float(rate), 1.05))

    script = f"""
    <html><body style="margin:0;padding:0;height:0;overflow:hidden;">
    <script>
    (() => {{
      const text = {safe_text};
      const locale = {safe_locale};
      const synth = window.speechSynthesis;
      if (!synth || !text) return;

      // Never allow a previous utterance to overlap the new one.
      synth.cancel();

      const normalize = (value) => (value || '').toLowerCase().trim();
      const base = normalize(locale).split('-')[0];

      // macOS/iOS ship several novelty voices (Albert, Whisper, Zarvox, etc.).
      // The old "first en-US voice" strategy could accidentally choose one of
      // them.  Treat all novelty/character voices as ineligible.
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

        // Locale match matters, but quality matters more than list order.
        if (lang === normalize(locale)) score += 500;
        else if (lang.startsWith(base)) score += 300;
        else return -100000;

        // Explicit quality markers used by Apple/Microsoft voice packages.
        if (name.includes('premium')) score += 900;
        if (name.includes('enhanced')) score += 800;
        if (name.includes('natural')) score += 800;
        if (name.includes('online')) score += 180;

        const preferred = preferredByLanguage[base] || [];
        preferred.forEach((token, index) => {{
          if (name.includes(token)) score += 700 - Math.min(index * 12, 500);
        }});

        // Default/local voices are a reasonable final tiebreaker only.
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

        const u = new SpeechSynthesisUtterance(text);
        u.lang = locale;
        u.rate = {safe_rate:.2f};
        u.pitch = 1.0;
        u.volume = 1.0;

        const bestVoice = chooseBestVoice();
        if (bestVoice) {{
          u.voice = bestVoice;
          // Use the chosen voice's own locale where available.
          if (bestVoice.lang) u.lang = bestVoice.lang;
        }}

        synth.speak(u);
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
    components.html(script, height=1, scrolling=False)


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
) -> bool:
    """Render the one shared read-aloud control used across Student content.

    Returns True only when the student manually pressed Listen in this rerun.
    The function never calls the tutor, changes hint_level, increments
    support_request_count, or changes mastery/diagnosis state.
    """
    kind = str(kind or "instruction").strip().lower()
    if kind not in VOICE_MANUAL_KINDS:
        return False

    visible_text = str(text or "").strip()
    if not visible_text:
        return False

    speech_text = prepare_speech_text(visible_text, language_preference)
    if not speech_text:
        return False

    locale = resolve_voice_locale(language_preference, visible_text)
    content_id = _stable_content_id(kind, visible_text, key)

    auto_seen = st.session_state.setdefault("voice_auto_read_seen", {})
    should_auto = bool(
        auto_read_enabled
        and kind in VOICE_AUTOREAD_KINDS
        and not auto_seen.get(content_id)
    )

    if should_auto:
        auto_seen[content_id] = True
        st.session_state.voice_auto_read_seen = auto_seen
        _record_voice_accessibility_event(
            content_id=content_id,
            kind=kind,
            student_id=student_id,
            automatic=True,
        )
        _speak_once(speech_text, locale)

    clicked = st.button(
        label,
        key=f"listen_{key}_{content_id}",
        help="Read this learning content aloud. Voice is reading support and does not count as a hint.",
    )

    if clicked:
        _record_voice_accessibility_event(
            content_id=content_id,
            kind=kind,
            student_id=student_id,
            automatic=False,
        )
        _speak_once(speech_text, locale)

    return bool(clicked)
