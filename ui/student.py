import inspect
import re
import os
import time
import json
import uuid
import traceback
from fractions import Fraction
from datetime import datetime, timezone
from ai.grounding_agent import generate_grounding_panel
import streamlit as st
import streamlit.components.v1 as components
from ai.signals import extract_signals
from ai.evidence_contract import free_attempt_feedback
from ai.hints.tutor_chain import get_tutor_response_payload_with_context
from ai.hints.clarification import pending_clarification, valid_choice
from ai.prerequisite_routing_runtime_v1_1 import (
    route_after_prerequisite_probe,
    route_after_remediation_independent_check,
)
from ai.prerequisite_remediation_runtime_v1_2 import (
    evaluate_remediation_anchor,
    evaluate_independent_check,
    independent_check_from_bundle,
)
from ai.hints.prerequisite_support_adapter_v1_3 import remediation_support_payload
from ai.problem_relationship import classify_problem_relationship
from ai.visuals.visual_planner import plan_visual
from ai.visuals.visual_planner import validate_visual_candidate
from ai.visuals.tutor_visual_review import review_tutor_visual_candidate
from ai.visuals.course_reference_flow import course_reference_flow_enabled
from ai.visuals.course_reference_flow import course_original_reference
from ai.visuals.course_reference_flow import original_was_shown
from ai.visuals.course_reference_flow import course_reference_plan
from ai.visuals.visual_renderer import create_visual
from ai.visuals.student_visual_bridge_v1_1 import build_visual_runtime_state
from ai.visuals.student_visual_bridge_v1_1 import course_tutor_svg_allowed
from ai.visuals.student_visual_bridge_v1_1 import reusable_course_visual
from ai.visuals.student_visual_bridge_v1_1 import resolve_student_visual
from ai.visuals.approved_visual_runtime_v1_1 import execute_task_asset_only_v1_1
from ai.visuals.visual_disclosure_gate_v1 import enforce_free_mode_disclosure
from ai.visuals.visual_representation_selector import _load_policy as _load_visual_representation_policy
from ai.visuals.deterministic_visuals import plan_deterministic_visual
from ai.visuals.visual_followup_routing import is_visual_only_followup_request
from ai.free_mode_curriculum_bridge_v1 import (
    match_free_mode_problem_to_curriculum,
)
from ai.visuals.free_fraction_bar_runtime_v1 import plan_structured_fraction_bar
from memory.student_memory import (
    get_context_profile,
    list_student_ids,
    load_student as load_saved_student,
    save_session,
    update_context_profile,
    update_mastery,
    update_signals,
    update_weekly_summary,
)
from ai.problem_personalization_adapter import personalize_problem_context
from ai.grade_scope_guard import check_grade_scope
from ai.practice_template_runtime import (
    get_runtime_practice_task_graph,
    is_practice_template_task,
    evaluate_practice_template_answer,
    record_practice_template_attempt,
)

from ai.source_task_validator import (
    evaluate_source_task_answer,
)
from ai.course_action_evidence import contract_for, prepare_evidence, derived_validation
from ai.diagnostic_agent import generate_skill_diagnosis
from ai.contextualization import (
    LANGUAGE_MODE_OPTIONS,
    build_contextualization_context,
    enforce_response_language,
    normalize_language_preference,
    summarize_context_used,
)
from ai.source_task_repository import (
    get_runtime_source_task_catalog,
    get_runtime_source_task_graph,
    get_runtime_course_types,
    record_source_task_answer_evidence,
)
from ui.voice_support import (
    VOICE_AUTOREAD_KINDS,
    VOICE_MANUAL_KINDS,
    render_listen_control,
)


# Language options are owned by ai.contextualization so the profile UI and
# Tutor language contract cannot silently disagree about supported modes.

# If the learner enables reading support, keep it active for every
# MathBridge-generated spoken response kind for the whole session/profile.
# Student-authored chat messages are never rendered through the voice control.
VOICE_AUTOREAD_KINDS.update(VOICE_MANUAL_KINDS)



INTEREST_OPTIONS = [
    "Basketball",
    "Soccer",
    "Games",
    "Baking",
    "Food / Cooking",
    "Music",
    "Animals",
    "Technology",
    "Shopping",
    "Travel",
    "Art / Design",
    "Building Things",
]


def _proposal_guest_record(student_id):
    record = st.session_state.get("_proposal_guest")
    if isinstance(record, dict) and record.get("student_id") == student_id:
        return record
    return None


def load_student(student_id):
    guest = _proposal_guest_record(student_id)
    return guest if guest is not None else load_saved_student(student_id)


def _course_text_submission_note(task: dict | None, language: str) -> str:
    """Explain the text-only submission option for structured model tasks."""
    spec = (task or {}).get("task_spec") or {}
    requires_model = "student_drawn_model" in (spec.get("response_mode") or []) or any(
        action.get("kind") == "representation"
        for action in contract_for(task).get("actions", [])
    )
    if not requires_model:
        return ""
    note = (
        "This platform does not currently support image uploads. "
        "You can describe your drawing or model in the answer box, "
        "including the quantities, labels, units, and their relationship."
    )
    mode = normalize_language_preference(language)
    if mode == "English/Chinese":
        note += " / 当前平台暂不支持上传图片。你可以在输入框中用文字描述图示或模型，包括数量、标签、单位以及它们之间的关系。"
    elif mode == "English/Spanish":
        note += (
            " / Esta plataforma todavía no permite subir imágenes. "
            "Puedes describir tu dibujo o modelo en el cuadro de respuesta, "
            "incluyendo las cantidades, las etiquetas, las unidades y su relación."
        )
    return note


def _voice_kind_for_tutor_response(
    response_payload: dict,
    *,
    student_intent: str,
    active_source_task: dict | None,
    runtime_directive: dict,
    answer_is_correct: bool,
    answer_text: str,
) -> str:
    """Classify one tutor response for the shared read-aloud control.

    This is presentation metadata only. It never changes validation, diagnosis,
    hint progression, prerequisite routing, or mastery.
    """
    event_type = str(
        response_payload.get("learning_event_type") or ""
    ).strip().casefold()
    outcome = str(
        response_payload.get("learning_outcome") or ""
    ).strip().casefold()
    status = str(
        response_payload.get("answer_status") or ""
    ).strip().casefold()
    intent = str(student_intent or "").strip().casefold()
    action = str(
        runtime_directive.get("action")
        if isinstance(runtime_directive, dict)
        else ""
    ).strip().casefold()

    joined = " ".join((event_type, outcome, status))

    if response_payload.get("fallback_vocabulary_gate_used") or "vocabulary" in joined:
        return "vocabulary"

    if "misconception" in joined:
        return "diagnostic"

    if "prerequisite" in joined:
        return "prerequisite_probe"

    if action == "activate_prerequisite_remediation":
        return "remediation"

    if isinstance(active_source_task, dict) and active_source_task.get(
        "_is_prerequisite_remediation"
    ):
        phase = str(
            st.session_state.get("prerequisite_remediation_phase") or "support"
        ).strip().casefold()
        if phase == "lower_probe":
            return "prerequisite_probe"
        if phase == "independent_check":
            return "independent_check"
        return "remediation"

    if intent == "request_hint" or "scaffold" in joined:
        return "hint"

    # General tutoring explanations can be read aloud, but a short
    # Correct/Incorrect acknowledgement does not get a separate voice button.
    if (
        not answer_is_correct
        and intent in {"concept_question", "language_support", "visual_support"}
        and len(str(answer_text or "").strip()) >= 40
    ):
        return "instruction"

    return ""


def _voice_kind_for_prerequisite_runtime_response(result: dict) -> str:
    """Classify deterministic G5/G4 remediation responses for Voice."""
    directive = (
        result.get("directive")
        if isinstance(result.get("directive"), dict)
        else {}
    )
    action = str(directive.get("action") or "").strip().casefold()
    phase = str(
        st.session_state.get("prerequisite_remediation_phase") or ""
    ).strip().casefold()

    if action == "present_lower_prerequisite_probe" or phase == "lower_probe":
        return "prerequisite_probe"
    if phase == "independent_check":
        return "independent_check"
    return "remediation"


def _student_auto_read_new_questions(student: dict) -> bool:
    profile = get_context_profile(student) if isinstance(student, dict) else {}
    learner = profile.get("learner") if isinstance(profile, dict) else {}
    learner = learner if isinstance(learner, dict) else {}
    return bool(learner.get("auto_read_new_questions", False))




def _cancel_browser_speech() -> None:
    """Best-effort stop for browser Web Speech playback.

    This is presentation-only and never touches tutoring/support counters.
    The Streamlit rerun also tears down the currently rendered speech component,
    while this script asks the available browser speech controller to cancel.
    """
    components.html(
        """
        <script>
        (() => {
          const cancel = (target) => {
            try {
              if (target && target.speechSynthesis) {
                target.speechSynthesis.cancel();
              }
            } catch (e) {}
          };
          cancel(window);
          try { cancel(window.parent); } catch (e) {}
          try { cancel(window.top); } catch (e) {}
        })();
        </script>
        """,
        height=0,
        scrolling=False,
    )


def _request_voice_stop(student_id: str) -> None:
    """Widget callback: update voice state before Streamlit recreates widgets."""
    st.session_state[f"voice_auto_read_runtime::{student_id}"] = False
    st.session_state[f"voice_cancel_requested::{student_id}"] = True


def _render_chat_voice_controls(student_id: str, student: dict) -> bool:
    """Session-level voice control available directly beside Student Chat."""
    profile_default = _student_auto_read_new_questions(student)
    toggle_key = f"voice_auto_read_runtime::{student_id}"
    cancel_key = f"voice_cancel_requested::{student_id}"

    if toggle_key not in st.session_state:
        st.session_state[toggle_key] = bool(profile_default)

    control_col, stop_col = st.columns([3, 1])

    with control_col:
        st.toggle(
            "🔊 Read MathBridge responses aloud",
            key=toggle_key,
            help=(
                "Turn automatic reading on or off at any time. "
                "This is reading support and does not count as a hint."
            ),
        )

    with stop_col:
        st.write("")
        st.button(
            "🔇 Stop",
            key=f"voice_stop::{student_id}",
            use_container_width=True,
            help="Stop the current reading and turn automatic reading off.",
            on_click=_request_voice_stop,
            args=(student_id,),
        )

    if st.session_state.pop(cancel_key, False):
        _cancel_browser_speech()

    enabled = bool(st.session_state.get(toggle_key, False))

    if enabled:
        st.caption(
            "Voice is on for this chat. You can turn it off at any time; "
            "each MathBridge message also keeps its Listen control."
        )
    else:
        _cancel_browser_speech()
        st.caption(
            "Voice is off. You can still press Listen on any MathBridge message."
        )

    return enabled


def _show_center_processing_overlay():
    """UI-only center-screen processing indicator for one tutor turn."""
    placeholder = st.empty()
    placeholder.markdown(
        """
        <style>
        @keyframes mathbridge_processing_spin {
            0% { transform: rotate(0deg); }
            100% { transform: rotate(360deg); }
        }

        .mathbridge-processing-backdrop {
            position: fixed;
            inset: 0;
            background: rgba(255, 255, 255, 0.40);
            z-index: 9998;
            pointer-events: none;
        }

        .mathbridge-processing-card {
            position: fixed;
            top: 50%;
            left: 50%;
            transform: translate(-50%, -50%);
            z-index: 9999;
            min-width: 300px;
            max-width: 420px;
            padding: 26px 34px;
            border-radius: 18px;
            background: rgba(255, 255, 255, 0.98);
            border: 1px solid rgba(15, 23, 42, 0.10);
            box-shadow: 0 18px 50px rgba(15, 23, 42, 0.18);
            text-align: center;
            pointer-events: none;
        }

        .mathbridge-processing-spinner {
            width: 42px;
            height: 42px;
            margin: 0 auto 14px auto;
            border: 4px solid #e5e7eb;
            border-top-color: #ff4b4b;
            border-radius: 50%;
            animation: mathbridge_processing_spin 0.8s linear infinite;
        }

        .mathbridge-processing-title {
            font-size: 1.08rem;
            font-weight: 700;
            color: #111827;
            margin-bottom: 5px;
        }

        .mathbridge-processing-subtitle {
            font-size: 0.92rem;
            color: #6b7280;
        }
        </style>

        <div class="mathbridge-processing-backdrop"></div>
        <div class="mathbridge-processing-card" role="status" aria-live="polite">
            <div class="mathbridge-processing-spinner"></div>
            <div class="mathbridge-processing-title">MathBridge is thinking…</div>
            <div class="mathbridge-processing-subtitle">Preparing your next step</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    return placeholder



def _split_instruction_for_visual(text: str) -> tuple[str, str, str]:
    """Insert the visual before the English question, then finish with translation."""
    value = str(text or "")
    question_marker = "<!-- mathbridge:question -->"
    translation_marker = "<!-- mathbridge:translation -->"
    if value.count(question_marker) > 1 or value.count(translation_marker) > 1:
        return value.replace(question_marker, "\n\n").replace(translation_marker, "\n\n"), "", ""
    before, _, translation = value.partition(translation_marker)
    english, _, question = before.partition(question_marker)
    return english.strip(), translation.strip(), question.strip()


def _student_chat_markdown(text: str) -> str:
    """Render chat text without treating currency dollar signs as LaTeX."""
    value = str(text or "").replace("<!-- mathbridge:question -->", "\n\n").replace("<!-- mathbridge:translation -->", "\n\n")
    return re.sub(r"(?<!\\)\$(?=\d)", r"\\$", value)


def _split_visual_caption(value: str, language: str) -> tuple[str, str]:
    """Place a caption with its language; never translate or call a model here."""
    text = str(value or '').strip()
    mode = normalize_language_preference(language)
    selected = 'zh' if mode == 'English/Chinese' else 'es' if mode == 'English/Spanish' else None
    pattern = r'(?<!\w)(English|中文|Español|Spanish)\s*[:：]\s*'
    matches = list(re.finditer(pattern, text, re.IGNORECASE))
    if matches:
        parts = {'en': [], 'zh': [], 'es': []}
        # Retain an unprefixed leading English portion in legacy captions.
        if text[:matches[0].start()].strip(' /\n'):
            parts['en'].append(text[:matches[0].start()].strip(' /\n'))
        for i,m in enumerate(matches):
            code = {'english':'en','中文':'zh','español':'es','spanish':'es'}[m[1].casefold()]
            end = matches[i+1].start() if i+1 < len(matches) else len(text)
            parts[code].append(text[m.end():end].strip(' /\n'))
        return '\n'.join(parts['en']), '\n'.join(parts[selected]) if selected else ''
    # Old English/Chinese captions sometimes have no language prefixes. Split
    # at a sentence/delimiter boundary, not at an arbitrary Chinese proper name.
    if selected == 'zh':
        boundary = re.search(r'(?:\s*/\s*|[.!?。]\s*|\n+)(?=[\u3400-\u9fff])', text)
        if boundary:
            cut = boundary.end()
            return text[:cut].rstrip(' /\n'), text[cut:].strip()
    # An unlabelled bilingual caption cannot be split reliably. Defer it until
    # English is finished rather than guessing its language or dropping words.
    return ('', text) if selected else (text, '')


def _is_explicit_visual_request(text: str) -> bool:
    """Detect a direct request to SEE a mathematical representation.

    This is interaction intent only. It does not choose a renderer,
    representation type, curriculum visual, or hint level.
    """
    value = " ".join(str(text or "").casefold().split())
    if not value:
        return False

    patterns = (
        r"\bplot\b",
        r"\bgraph\b",
        r"\bdiagram\b",
        r"\bdraw\b",
        r"\bvisual(?:ize|ization)?\b",
        r"\bpicture\b",
        r"\bnumber line\b",
        r"\bshow (?:me )?(?:a |the )?(?:plot|graph|diagram|visual|picture|model)\b",
        r"\bcan you (?:plot|graph|draw|show)\b",
        r"图",
        r"画",
        r"图形",
        r"数轴",
        r"表格",
        r"gráfica",
        r"grafica",
        r"diagrama",
        r"dibuj",
        r"mostrar",
        r"muestr",
    )
    return any(re.search(pattern, value, flags=re.IGNORECASE) for pattern in patterns)


def _is_change_visual_request(text: str) -> bool:
    """Detect a request to replace the current picture for this problem."""
    value = " ".join(str(text or "").casefold().split())
    if not value:
        return False
    patterns = (
        r"\b(?:change|replace|swap)\b.{0,35}\b(?:picture|diagram|drawing|graph|visual|model)\b",
        r"\b(?:another|different|new)\b.{0,20}\b(?:picture|diagram|drawing|graph|visual|model)\b",
        r"\b(?:picture|diagram|drawing|graph|visual|model)\b.{0,25}\b(?:change|different|another|new)\b",
        r"换(?:一张|张|个|一个|一种|种)?\s*(?:图|图片|图示|图形|画法|表示)",
        r"换(?:一种|种|个)?(?:图|图形|画法|表示方式)",
        r"再画(?:一张|一个)?(?:不同的)?(?:图|图形)",
        r"\b(?:cambia|cambie|cambiar|cambiame)\b.{0,30}\b(?:el |la )?(?:gr[aá]fic[oa]|diagrama|dibujo|imagen|representaci[oó]n)\b",
        r"\b(?:otro|otra|diferente|distinto|distinta|nuevo|nueva)\b.{0,20}\b(?:gr[aá]fic[oa]|diagrama|dibujo|imagen|representaci[oó]n)\b",
    )
    return any(re.search(pattern, value, flags=re.IGNORECASE) for pattern in patterns)


def _is_visual_only_followup_request(
    user_text: str,
    previous_problem_text: str,
) -> bool:
    return is_visual_only_followup_request(
        user_text,
        previous_problem_text,
        explicit_visual_request=_is_explicit_visual_request(user_text),
        change_visual_request=_is_change_visual_request(user_text),
    )


def _source_task_label(row: dict) -> str:
    title = str(row.get("canonical_title") or row.get("source_task_id") or "")
    primary = "Primary" if row.get("is_primary") else "Extension"
    return f"{primary}: {title}"


def _source_task_student_prompt(task: dict) -> str:
    """Render an approved source task in child-readable language.

    The approved task dictionary remains the mathematical authority. This
    function changes presentation only: it removes database-style field dumps
    such as "Points:", "X Axis:", "Forward Query:", and turns them into short
    sentences a Grade 6 student can actually read.
    """
    spec = task.get("task_spec") or {}
    spec = spec if isinstance(spec, dict) else {}

    # Reviewed student wording is authoritative; never reconstruct it from
    # internal IDs, answer contracts, or validator records.
    for owner in (task, spec):
        for key in ("canonical_student_prompt", "student_prompt"):
            wording = owner.get(key)
            if isinstance(wording, str) and wording.strip():
                return wording.strip()

    def _part_label(index: int) -> str:
        label = ""
        while index:
            index, remainder = divmod(index - 1, 26)
            label = chr(97 + remainder) + label
        return label + "."

    def _nonempty(value) -> bool:
        return value not in (None, "", [], {}, ())

    def _words(value) -> str:
        text = str(value or "").strip().replace("_", " ")
        text = re.sub(r"\s+", " ", text)
        return text

    def _display_number(value) -> str:
        if isinstance(value, float) and value.is_integer():
            return str(int(value))
        return str(value).strip()

    def _quantity_phrase(value) -> str:
        return _words(value)

    def _money_phrase(value) -> str:
        text = _display_number(value)
        return text if text.startswith(("$", "€", "£")) else f"${text}"

    def _cost_line(value: dict) -> str:
        price_key = next(
            (key for key in ("price_dollars", "cost_dollars", "price", "cost")
             if _nonempty(value.get(key))),
            "",
        )
        if not price_key:
            return ""

        quantity_text = ""
        for key, label in (
            ("fluid_ounces", "fl oz"),
            ("ounces", "oz"),
            ("pounds", "lb"),
            ("inches", "in"),
            ("feet", "ft"),
            ("gallons", "gal"),
            ("minutes", "min"),
            ("hours", "hr"),
        ):
            if _nonempty(value.get(key)):
                quantity_text = f"{_display_number(value[key])} {label}"
                break

        if not quantity_text and _nonempty(value.get("quantity")):
            item = value.get("item") or value.get("name") or value.get("label") or "items"
            quantity_text = f"{_display_number(value['quantity'])} {_words(item)}"

        if not quantity_text:
            named = _named_quantity(value)
            if named:
                quantity_text = " ".join(named)
        if quantity_text:
            return f"{quantity_text} costs {_money_phrase(value[price_key])}."
        return ""

    def _render_simple(value) -> str:
        if not _nonempty(value):
            return ""
        if isinstance(value, dict):
            cost_line = _cost_line(value)
            if cost_line:
                return cost_line
            named = _named_quantity(value)
            safe_keys = {
                str(key).casefold().replace("-", "_").replace(" ", "_")
                for key in value
            }
            if named and safe_keys <= {"name", "label", "quantity", "unit", "value", "amount"}:
                return " ".join(named)
            parts = []
            for key, item in value.items():
                if not _nonempty(item):
                    continue
                normalized_key = str(key).casefold().replace("-", "_").replace(" ", "_")
                if (
                    normalized_key in {
                        "source_task_id", "micro_skill_id", "validator", "validator_spec",
                        "answer_spec", "evidence", "expected_answer", "correct_answer",
                        "answer", "answer_key", "solution", "solutions", "correctness",
                        "validation_contract", "rubric_result",
                    }
                    or normalized_key.startswith("expected_")
                ):
                    continue
                rendered = _render_simple(item)
                if key in {"task_spec", "givens", "given", "base_pair", "graph_sets", "subtasks", "required_actions", "exact_options", "estimation_options", "estimate_options", "forward_query", "reverse_query", "text", "question", "prompt", "description"}:
                    parts.append(rendered)
                else:
                    parts.append(f"{_words(key)}: {rendered}")
            return "; ".join(parts)
        if isinstance(value, (list, tuple)):
            return ", ".join(
                _render_simple(item)
                for item in value
                if _nonempty(item)
            )
        return _display_number(value)

    def _named_quantity(item) -> tuple[str, str] | None:
        if not isinstance(item, dict):
            return None
        name = (
            item.get("name")
            or item.get("label")
            or item.get("quantity")
            or item.get("unit")
        )
        value = (
            item.get("value")
            if item.get("value") not in (None, "")
            else item.get("amount")
        )
        if name not in (None, "") and value not in (None, ""):
            unit = str(item.get("unit") or "").strip()
            label = _quantity_phrase(name)
            if unit and unit != str(name):
                label = f"{unit} {label}"
            return (_display_number(value), label)
        return None

    def _render_base_pair(value) -> list[str]:
        if not _nonempty(value):
            return []

        pairs = []
        if isinstance(value, dict):
            # Support either {"a": {...}, "b": {...}} or direct named fields.
            for item in value.values():
                parsed = _named_quantity(item)
                if parsed:
                    pairs.append(parsed)
            direct = _named_quantity(value)
            if direct:
                pairs.append(direct)
        elif isinstance(value, (list, tuple)):
            for item in value:
                parsed = _named_quantity(item)
                if parsed:
                    pairs.append(parsed)

        # Keep order and deduplicate.
        unique = []
        for pair in pairs:
            if pair not in unique:
                unique.append(pair)
        pairs = unique

        if len(pairs) >= 2:
            return [" goes with ".join(f"{number} {name}" for number, name in pairs) + "."]

        rendered = _render_simple(value)
        return [rendered] if rendered else []

    def _points_as_pairs(points) -> list[tuple[str, str]]:
        if not isinstance(points, (list, tuple)):
            return []

        pairs = []

        # [[1, 3], [2, 6]] or [(1, 3), ...]
        if points and all(
            isinstance(item, (list, tuple)) and len(item) >= 2
            for item in points
        ):
            for item in points:
                pairs.append(
                    (_display_number(item[0]), _display_number(item[1]))
                )
            return pairs

        # [{"x": 1, "y": 3}, ...]
        if points and all(isinstance(item, dict) for item in points):
            for item in points:
                x = (
                    item.get("x")
                    if item.get("x") not in (None, "")
                    else item.get("first")
                )
                y = (
                    item.get("y")
                    if item.get("y") not in (None, "")
                    else item.get("second")
                )
                if x not in (None, "") and y not in (None, ""):
                    pairs.append((_display_number(x), _display_number(y)))
            if pairs:
                return pairs

        # [1, 3, 2, 6, 3, 9, ...]
        if len(points) >= 2 and len(points) % 2 == 0:
            flat = all(
                not isinstance(item, (dict, list, tuple))
                for item in points
            )
            if flat:
                for index in range(0, len(points), 2):
                    pairs.append(
                        (
                            _display_number(points[index]),
                            _display_number(points[index + 1]),
                        )
                    )
        return pairs

    def _query_value(query):
        if isinstance(query, dict):
            for key, value in query.items():
                if _nonempty(value):
                    return _words(key), _display_number(value)
        if _nonempty(query):
            return "", _display_number(query)
        return "", ""

    def _render_graph_sets(graph_sets) -> list[str]:
        if not isinstance(graph_sets, list):
            return []

        lines = []
        for index, graph in enumerate(graph_sets, start=1):
            if not isinstance(graph, dict):
                continue

            x_label = _words(
                graph.get("x_axis")
                or graph.get("x_label")
                or graph.get("x_quantity")
                or "first quantity"
            )
            y_label = _words(
                graph.get("y_axis")
                or graph.get("y_label")
                or graph.get("y_quantity")
                or "second quantity"
            )
            context = _words(graph.get("context") or "")

            heading = f"Graph {index}"
            if context:
                heading += f" — {context}"
            lines.append(heading + ":")

            pairs = _points_as_pairs(graph.get("points") or [])
            if pairs:
                for x_value, y_value in pairs:
                    lines.append(
                        f"• {x_value} {x_label} goes with "
                        f"{y_value} {y_label}."
                    )

            forward_label, forward_value = _query_value(
                graph.get("forward_query")
            )
            if forward_value:
                known = forward_label or x_label
                unknown = y_label if known.casefold() != y_label.casefold() else x_label
                lines.append(
                    f"• If there are {forward_value} {known}, "
                    f"how many {unknown} are there?"
                )

            reverse_label, reverse_value = _query_value(
                graph.get("reverse_query")
            )
            if reverse_value:
                known = reverse_label or y_label
                unknown = x_label if known.casefold() != x_label.casefold() else y_label
                lines.append(
                    f"• If there are {reverse_value} {known}, "
                    f"how many {unknown} are there?"
                )

            lines.append("")

        return lines

    def _given_text(value) -> str:
        if not _nonempty(value):
            return ""
        if isinstance(value, dict):
            cost_line = _cost_line(value)
            if cost_line:
                return cost_line.rstrip(".")
            parts = []
            for key, item in value.items():
                if _nonempty(item):
                    parts.append(
                        f"{_render_simple(item)} {_quantity_phrase(key)}"
                    )
            return " and ".join(parts)

        if isinstance(value, (list, tuple)):
            parts = [_given_text(item) for item in value if _nonempty(item)]
            return " and ".join(part for part in parts if part)

        return _render_simple(value)

    def _render_subtasks(subtasks) -> list[str]:
        if not isinstance(subtasks, list):
            return []

        lines = []
        for index, subtask in enumerate(subtasks, start=1):
            if isinstance(subtask, str):
                lines.append(f"{_part_label(index)} {subtask.strip()}")
                continue

            if not isinstance(subtask, dict):
                continue

            given = _given_text(subtask.get("given"))
            question = str(subtask.get("question") or subtask.get("student_prompt") or "").strip()
            find = _quantity_phrase(subtask.get("find") or subtask.get("target") or "")
            representation = _quantity_phrase(
                subtask.get("representation") or ""
            )

            if question:
                sentence = f"{_part_label(index)} {question}"
                if given:
                    sentence = f"{_part_label(index)} With {given}, {question[0].lower() + question[1:]}"
            elif given and find:
                sentence = f"{_part_label(index)} If you know {given}, find {find}."
            elif find:
                sentence = f"{_part_label(index)} Find {find}."
            else:
                sentence = f"{_part_label(index)} {_render_simple(subtask)}"

            if representation:
                instruction = representation if representation.startswith(("draw ", "use ", "make ")) else f"Use a {representation}"
                sentence += " " + instruction[0].upper() + instruction[1:].rstrip(".") + "."

            lines.append(sentence)
        return lines

    def _render_givens(givens) -> list[str]:
        if isinstance(givens, dict):
            return [
                f"• {_render_simple(value)} {_quantity_phrase(key)}"
                for key, value in givens.items()
                if _nonempty(value)
            ]
        if isinstance(givens, list):
            lines = []
            for item in givens:
                if isinstance(item, str):
                    lines.append(f"• {item.strip()}")
                else:
                    rendered = _given_text(item)
                    if rendered:
                        lines.append(f"• {rendered}")
            return lines
        if _nonempty(givens):
            return [f"• {_render_simple(givens)}"]
        return []

    def _render_actions(actions) -> list[str]:
        if not _nonempty(actions):
            return []

        if not isinstance(actions, (list, tuple)):
            actions = [actions]

        lines = []
        for index, action in enumerate(actions, start=1):
            text = _render_simple(action)
            if not text:
                continue
            if text[-1] not in ".?!":
                text += "."
            lines.append(f"{_part_label(index)} {text[0].upper() + text[1:]}")
        return lines

    lines = []
    context = str(spec.get("context") or "").strip()
    if context:
        lines.extend([context, ""])

    for values in (
        _render_base_pair(spec.get("base_pair")),
        _render_givens(spec.get("givens")),
        _render_givens(spec.get("given_statements")),
    ):
        if values:
            lines.extend(values)
            lines.append("")

    # Quantities and alternatives come before the questions that use them.
    for key in ("sizes", "prices", "quantities", "rates", "exact_options", "options",
                "estimation_options", "estimate_options", "estimates", "source_estimation_models", "models", "contexts"):
        value = spec.get(key)
        if not _nonempty(value):
            continue
        if key in {"estimation_options", "estimate_options", "estimates"}:
            lines.append("For an estimate, use:")
        elif key == "models":
            lines.append("Use the following models:")
        for item in value if isinstance(value, (list, tuple)) else [value]:
            rendered = _render_simple(item)
            if rendered:
                lines.append(f"• {rendered}")
        lines.append("")

    lines.extend(_render_graph_sets(spec.get("graph_sets")))
    question = str(spec.get("question") or "").strip()
    if question:
        lines.extend([question, ""])
    lines.extend(_render_subtasks(spec.get("subtasks")))
    actions = _render_actions(spec.get("required_actions"))
    if actions:
        lines.append("")
        # These are approved instructions, not another numbered task list.
        lines.extend(re.sub(r"^[a-z]+\.\s*", "", action) for action in actions)
    elif not question and not spec.get("subtasks") and not spec.get("graph_sets"):
        summary = str(task.get("task_summary") or "").strip()
        if summary and summary != context:
            lines.extend(["", summary])
    if not any(str(line).strip() for line in lines):
        lines.append(str(task.get("task_summary") or "Read the problem carefully and explain your thinking.").strip())

    # Remove repeated blank lines while keeping section spacing readable.
    cleaned = []
    previous_blank = False
    for line in lines:
        line = str(line).rstrip()
        is_blank = not line.strip()
        if is_blank and previous_blank:
            continue
        cleaned.append(line)
        previous_blank = is_blank

    return "\n".join(cleaned).strip()



def _source_task_display_prompt(task: dict | None) -> str:
    """Return the current student-facing wording for a reviewed task.

    A personalized prompt is presentation-only; the underlying task dictionary
    remains unchanged and continues to own validation and instructional rules.
    """
    if not isinstance(task, dict):
        return ""

    task_id = str(task.get("source_task_id") or "").strip()
    if (
        st.session_state.get("personalized_problem_active", False)
        and task_id
        and task_id
        == str(
            st.session_state.get(
                "personalized_problem_source_task_id",
                "",
            )
        ).strip()
    ):
        personalized = str(
            st.session_state.get("personalized_problem_text") or ""
        ).strip()
        if personalized:
            return personalized

    return _source_task_student_prompt(task)


def _clear_personalized_problem_state() -> None:
    st.session_state.personalized_problem_active = False
    st.session_state.personalized_problem_text = ""
    st.session_state.personalized_problem_source_task_id = ""
    st.session_state.personalized_problem_context = ""


def _build_prerequisite_remediation_task(bundle: dict) -> dict:
    """Adapt one reviewed remediation bundle to the existing task-shaped context.

    This adapter does not invent curriculum content.  It only repackages the
    approved node/support records returned by the prerequisite repository so
    the existing tutor context can use them while the original G6 task remains
    saved as a return anchor.
    """
    if not isinstance(bundle, dict) or not bundle.get("found"):
        return {}

    micro_skill_id = str(bundle.get("micro_skill_id") or "").strip()
    node = bundle.get("node") if isinstance(bundle.get("node"), dict) else {}
    node_payload = node.get("payload") if isinstance(node.get("payload"), dict) else {}

    source_records = [
        item for item in (bundle.get("source_tasks") or [])
        if isinstance(item, dict)
    ]
    source = source_records[0] if source_records else {}
    source_task_id = str(
        source.get("source_task_id")
        or source.get("record_id")
        or f"{micro_skill_id}.REMEDIATION"
    ).strip()

    student_prompt = str(
        source.get("student_prompt")
        or source.get("prompt")
        or node_payload.get("learning_target")
        or node_payload.get("label")
        or ""
    ).strip()

    task_spec = {
        "context": student_prompt,
        "answer_spec": source.get("answer_spec") or {},
        "instructional_role": "prerequisite_remediation",
    }

    support = remediation_support_payload(bundle)

    return {
        "source_task_id": source_task_id,
        "micro_skill_id": micro_skill_id,
        "canonical_title": str(
            node_payload.get("label")
            or node.get("instructional_role")
            or "Prerequisite support"
        ),
        "task_summary": str(
            node_payload.get("learning_target")
            or student_prompt
            or "Reviewed prerequisite remediation."
        ),
        "task_spec": task_spec,
        "prerequisites": bundle.get("routes") or [],
        "vocabulary": bundle.get("vocabulary") or [],
        "misconceptions": bundle.get("misconceptions") or [],
        "hints": support["hints"],
        "visuals": support["visuals"],
        "evidence_rules": bundle.get("evidence_rules") or [],
        "prerequisite_diagnostics": bundle.get("diagnostics") or [],
        "_prerequisite_remediation_bundle": dict(bundle),
        "_is_prerequisite_remediation": True,
    }


def _activate_prerequisite_remediation(directive: dict) -> bool:
    """Switch to reviewed prerequisite support while preserving the G6 anchor."""
    if not isinstance(directive, dict):
        return False
    if str(directive.get("action") or "") != "activate_prerequisite_remediation":
        return False

    bundle = (
        directive.get("remediation_bundle")
        if isinstance(directive.get("remediation_bundle"), dict)
        else {}
    )
    remediation_task = _build_prerequisite_remediation_task(bundle)
    if not remediation_task:
        return False

    # Preserve the original course task only once.  A later G5 -> G4 descent
    # keeps the same top-level anchor instead of overwriting it.
    if not bool(st.session_state.get("prerequisite_remediation_active", False)):
        st.session_state.prerequisite_return_anchor = {
            "active_source_task_id": str(
                st.session_state.get("active_source_task_id") or ""
            ),
            "active_source_task_micro_skill_id": str(
                st.session_state.get("active_source_task_micro_skill_id") or ""
            ),
            "active_source_task_payload": dict(
                st.session_state.get("active_source_task_payload") or {}
            ),
            "current_problem_text": str(
                st.session_state.get("current_problem_text") or ""
            ),
            "course_mode": bool(st.session_state.get("course_mode", False)),
        }

    update = (
        directive.get("prerequisite_update")
        if isinstance(directive.get("prerequisite_update"), dict)
        else {}
    )

    st.session_state.prerequisite_remediation_active = True
    st.session_state.prerequisite_remediation_micro_skill_id = str(
        directive.get("target_micro_skill_id")
        or remediation_task.get("micro_skill_id")
        or ""
    )
    st.session_state.prerequisite_remediation_task_payload = remediation_task
    st.session_state.prerequisite_return_target_micro_skill_id = str(
        update.get("return_target_micro_skill_id")
        or directive.get("source_micro_skill_id")
        or ""
    )
    st.session_state.prerequisite_runtime_directive = dict(directive)
    st.session_state.prerequisite_remediation_phase = "support"

    stack = list(st.session_state.get("prerequisite_remediation_stack", []))
    current_mid = str(remediation_task.get("micro_skill_id") or "")
    if not stack or str(stack[-1].get("micro_skill_id") or "") != current_mid:
        stack.append({
            "micro_skill_id": current_mid,
            "task_payload": dict(remediation_task),
            "bundle": dict(bundle),
            "return_target_micro_skill_id": str(
                st.session_state.get(
                    "prerequisite_return_target_micro_skill_id", ""
                )
            ),
            "phase": "support",
        })
    st.session_state.prerequisite_remediation_stack = stack

    # Keep the durable G6 active_source_task_* fields untouched.  During
    # remediation, _active_source_task() temporarily returns the remediation
    # task instead, exactly as the related-problem boundary temporarily
    # suppresses the old task.
    st.session_state.current_problem_text = _source_task_student_prompt(
        remediation_task
    )
    st.session_state.problem_solved = False
    st.session_state.hint_level = 0
    st.session_state.support_request_count = 0
    return True


def _restore_prerequisite_return_anchor() -> bool:
    """Restore the saved G6 task after prerequisite remediation clears."""
    anchor = st.session_state.get("prerequisite_return_anchor")
    if not isinstance(anchor, dict) or not anchor:
        return False

    st.session_state.active_source_task_id = str(
        anchor.get("active_source_task_id") or ""
    )
    st.session_state.active_source_task_micro_skill_id = str(
        anchor.get("active_source_task_micro_skill_id") or ""
    )
    st.session_state.active_source_task_payload = dict(
        anchor.get("active_source_task_payload") or {}
    )
    st.session_state.current_problem_text = str(
        anchor.get("current_problem_text") or ""
    )
    st.session_state.course_mode = bool(anchor.get("course_mode", True))

    st.session_state.prerequisite_remediation_active = False
    st.session_state.prerequisite_remediation_micro_skill_id = ""
    st.session_state.prerequisite_remediation_task_payload = {}
    st.session_state.prerequisite_return_target_micro_skill_id = ""
    st.session_state.prerequisite_runtime_directive = {}
    st.session_state.prerequisite_return_anchor = {}
    st.session_state.task_learning_states = {}
    st.session_state.prerequisite_remediation_phase = ""
    st.session_state.prerequisite_remediation_stack = []

    st.session_state.problem_solved = False
    st.session_state.hint_level = 0
    st.session_state.support_request_count = 0
    return True



def _current_prerequisite_bundle() -> dict:
    task = st.session_state.get("prerequisite_remediation_task_payload")
    if isinstance(task, dict):
        bundle = task.get("_prerequisite_remediation_bundle")
        if isinstance(bundle, dict):
            return bundle
    return {}


def _present_independent_prerequisite_check() -> str:
    bundle = _current_prerequisite_bundle()
    check = independent_check_from_bundle(bundle)
    prompt = str(check.get("prompt") or "").strip()
    if not prompt:
        return ""
    st.session_state.prerequisite_remediation_phase = "independent_check"
    st.session_state.current_problem_text = prompt

    stack = list(st.session_state.get("prerequisite_remediation_stack", []))
    if stack:
        stack[-1] = {**stack[-1], "phase": "independent_check"}
        st.session_state.prerequisite_remediation_stack = stack
    return prompt


def _restore_parent_remediation_after_lower_clear() -> str:
    """Pop a cleared lower skill and return to its parent remediation check."""
    stack = list(st.session_state.get("prerequisite_remediation_stack", []))
    if len(stack) <= 1:
        _restore_prerequisite_return_anchor()
        return ""

    stack.pop()
    parent = stack[-1]
    st.session_state.prerequisite_remediation_stack = stack
    st.session_state.prerequisite_remediation_active = True
    st.session_state.prerequisite_remediation_micro_skill_id = str(
        parent.get("micro_skill_id") or ""
    )
    st.session_state.prerequisite_remediation_task_payload = dict(
        parent.get("task_payload") or {}
    )
    st.session_state.prerequisite_return_target_micro_skill_id = str(
        parent.get("return_target_micro_skill_id") or ""
    )
    st.session_state.prerequisite_remediation_phase = "independent_check"

    bundle = parent.get("bundle") if isinstance(parent.get("bundle"), dict) else {}
    check = independent_check_from_bundle(bundle)
    prompt = str(check.get("prompt") or "").strip()
    if prompt:
        st.session_state.current_problem_text = prompt
    return prompt


def _handle_prerequisite_remediation_turn(user_text: str) -> dict:
    """Handle deterministic remediation/probe transitions before normal tutor flow."""
    if not bool(st.session_state.get("prerequisite_remediation_active", False)):
        return {"handled": False}

    phase = str(
        st.session_state.get("prerequisite_remediation_phase") or "support"
    )
    bundle = _current_prerequisite_bundle()
    active_mid = str(
        st.session_state.get("prerequisite_remediation_micro_skill_id") or ""
    )
    return_mid = str(
        st.session_state.get("prerequisite_return_target_micro_skill_id") or ""
    )

    if phase == "support":
        # A help/visual/concept request is not evidence for the remediation
        # answer contract. Let the normal tutor + Visual Contract path handle it.
        if not _looks_like_answer_attempt_turn(user_text):
            return {"handled": False}

        checked = evaluate_remediation_anchor(bundle, user_text)
        if not checked.get("handled"):
            return {"handled": False}
        if not checked.get("evidence_is_correct"):
            return {
                "handled": True,
                "answer": (
                    "Not quite yet — this idea still needs a little more practice. "
                    "Let’s use another hint or visual, then try again."
                ),
                "directive": {},
                "evidence_is_correct": False,
            }

        prompt = _present_independent_prerequisite_check()
        if not prompt:
            return {
                "handled": True,
                "answer": (
                    "The remediation response matched the approved rule, but "
                    "no released independent check is available yet."
                ),
                "directive": {},
                "evidence_is_correct": True,
            }
        return {
            "handled": True,
            "answer": (
                "Nice work — that answer is correct. "
                "Now let’s try one on your own to make sure the idea is solid:\n\n"
                + prompt
            ),
            "directive": {},
            "evidence_is_correct": True,
        }

    if phase == "independent_check":
        checked = evaluate_independent_check(bundle, user_text)
        if not checked.get("handled"):
            return {"handled": False}

        directive = route_after_remediation_independent_check(
            active_prerequisite_micro_skill_id=active_mid,
            return_target_micro_skill_id=return_mid,
            evidence_is_correct=bool(checked.get("evidence_is_correct")),
        )
        action = str(directive.get("action") or "")

        if action == "return_upward":
            if len(st.session_state.get("prerequisite_remediation_stack", [])) > 1:
                prompt = _restore_parent_remediation_after_lower_clear()
                return {
                    "handled": True,
                    "answer": (
                        "That’s correct — nice work! "
                        "You’re ready to move back to the next skill we were working on "
                        "and try it independently."
                        + (f"\n\n{prompt}" if prompt else "")
                    ),
                    "directive": directive,
                    "evidence_is_correct": True,
                }

            _restore_prerequisite_return_anchor()
            return {
                "handled": True,
                "answer": (
                    "That’s correct — great job! "
                    "This prerequisite skill looks solid now. "
                    "Let’s return to the original Grade 6 problem and build on what you just showed."
                ),
                "directive": directive,
                "evidence_is_correct": True,
            }

        if action == "present_lower_prerequisite_probe":
            diagnostic = directive.get("diagnostic")
            diagnostic = diagnostic if isinstance(diagnostic, dict) else {}
            prompt = str(diagnostic.get("diagnostic_prompt") or "").strip()
            st.session_state.prerequisite_remediation_phase = "lower_probe"
            st.session_state.prerequisite_pending_lower_probe = dict(directive)
            if prompt:
                st.session_state.current_problem_text = prompt
            return {
                "handled": True,
                "answer": (
                    "This one is not quite clear yet. "
                    "Before we add more support, let’s quickly check one earlier idea "
                    "that may be getting in the way:"
                    + (f"\n\n{prompt}" if prompt else "")
                ),
                "directive": directive,
                "evidence_is_correct": False,
            }

        return {
            "handled": True,
            "answer": (
                "The independent check did not clear the prerequisite, and no "
                "lower approved prerequisite probe is released yet."
            ),
            "directive": directive,
            "evidence_is_correct": False,
        }

    if phase == "lower_probe":
        pending = st.session_state.get("prerequisite_pending_lower_probe")
        pending = pending if isinstance(pending, dict) else {}
        diagnostic = pending.get("diagnostic")
        diagnostic = diagnostic if isinstance(diagnostic, dict) else {}
        contract = diagnostic.get("validation_contract")
        from ai.evidence_contract import evaluate_validation_contract

        checked = evaluate_validation_contract(
            contract=contract if isinstance(contract, dict) else {},
            response=user_text,
        )
        is_clear = bool(
            checked.get("handled") and checked.get("evidence_is_correct")
        )

        directive = route_after_prerequisite_probe(
            source_micro_skill_id=str(
                pending.get("from_micro_skill_id")
                or active_mid
            ),
            prerequisite_micro_skill_id=str(
                pending.get("target_micro_skill_id") or ""
            ),
            prerequisite_id=str(
                (pending.get("route") or {}).get("route_id") or ""
            ) or None,
            diagnostic_id=str(
                diagnostic.get("diagnostic_id") or ""
            ) or None,
            evidence_is_correct=is_clear,
        )

        if is_clear:
            st.session_state.prerequisite_remediation_phase = "independent_check"
            st.session_state.prerequisite_pending_lower_probe = {}
            check = independent_check_from_bundle(bundle)
            prompt = str(check.get("prompt") or "").strip()
            if prompt:
                st.session_state.current_problem_text = prompt
            return {
                "handled": True,
                "answer": (
                    "That’s correct! That earlier skill looks solid, so we do not need "
                    "to move down any further. Let’s return to the skill we were working on "
                    "and try it independently again."
                    + (f"\n\n{prompt}" if prompt else "")
                ),
                "directive": directive,
                "evidence_is_correct": True,
            }

        activated = _activate_prerequisite_remediation(directive)
        st.session_state.prerequisite_pending_lower_probe = {}
        return {
            "handled": True,
            "answer": (
                "This check shows that an earlier skill may still need some support. "
                "Let’s work on that first, and then we’ll come back to this problem."
            ),
            "directive": directive,
            "evidence_is_correct": False,
            "context_switched": bool(activated),
        }

    return {"handled": False}


def _active_source_task() -> dict | None:
    # A reviewed prerequisite remediation can temporarily own the tutoring
    # context while the original G6 task remains stored as a return anchor.
    if bool(st.session_state.get("prerequisite_remediation_active", False)):
        remediation_task = st.session_state.get(
            "prerequisite_remediation_task_payload"
        )
        if isinstance(remediation_task, dict) and remediation_task.get(
            "micro_skill_id"
        ):
            return remediation_task

    # Free Math Help is the default. Structured source tasks are active only
    # after the student explicitly enters Course Mode.
    if not bool(st.session_state.get("course_mode", False)):
        return None

    # A related new problem can temporarily become the active tutoring context
    # while the student remains inside Course Mode. Keep the approved course
    # task as the anchor, but do not let its validator/hints/visual contract
    # contaminate the related problem.
    if bool(st.session_state.get("course_related_problem_active", False)):
        return None

    task_id = str(
        st.session_state.get("active_source_task_id") or ""
    ).strip()
    micro_skill_id = str(
        st.session_state.get("active_source_task_micro_skill_id") or ""
    ).strip()

    if not task_id or not micro_skill_id:
        return None

    # Keep the database record that was selected at the start of the session.
    # A transient retrieval failure must not make a selected task vanish.
    cached = st.session_state.get("active_source_task_payload")
    if (
        isinstance(cached, dict)
        and str(cached.get("source_task_id") or "") == task_id
        and str(cached.get("micro_skill_id") or "") == micro_skill_id
    ):
        return cached

    try:
        # 1. First look in the approved source-task graph.
        source_tasks = get_runtime_source_task_graph(micro_skill_id)
        task = next(
            (
                item
                for item in source_tasks
                if str(item.get("source_task_id") or "") == task_id
            ),
            None,
        )

        # 2. If it is not a source task, look in the approved practice bank.
        if task is None:
            practice_tasks = get_runtime_practice_task_graph(micro_skill_id)
            task = next(
                (
                    item
                    for item in practice_tasks
                    if str(item.get("source_task_id") or "") == task_id
                ),
                None,
            )

        if isinstance(task, dict):
            st.session_state.active_source_task_payload = dict(task)

        return task

    except Exception as exc:
        print("SOURCE TASK READ ERROR:", repr(exc), flush=True)

        # If the database read fails transiently, keep using a valid cached task.
        if (
            isinstance(cached, dict)
            and str(cached.get("source_task_id") or "") == task_id
            and str(cached.get("micro_skill_id") or "") == micro_skill_id
        ):
            return cached

        return None
        
def _evaluate_approved_task_response(
    task: dict | None,
    user_text: str,
) -> dict:
    """Run the authoritative database validator for the active approved task."""

    base = {
        "handled": False,
        "is_answer_attempt": False,
        "is_correct": None,
        "task_complete": False,
        "answer_status": "not_an_answer_attempt",
        "feedback": "",
        "misconception": None,
        "validator_source": "none",
        "raw_result": {},
    }

    if not isinstance(task, dict):
        return base
    if contract_for(task):
        return derived_validation(prepare_evidence(task, user_text))

    try:
        # ---------------------------------
        # Approved parameterized practice
        # ---------------------------------
        if is_practice_template_task(task):
            checked = evaluate_practice_template_answer(
                task,
                user_text,
            )

            if not checked.get("handled"):
                return base

            return {
                **base,
                "handled": True,
                "is_answer_attempt": True,
                "is_correct": bool(checked.get("correct")),
                "task_complete": bool(checked.get("correct")),
                "answer_status": str(
                    checked.get("answer_status")
                    or "validated"
                ),
                "feedback": str(
                    checked.get("feedback") or ""
                ),
                "misconception": checked.get("misconception"),
                "validator_source": "practice_validation_contract",
                "raw_result": dict(checked),
            }

        # ---------------------------------
        # Reviewed source/class task
        # ---------------------------------
        checked = evaluate_source_task_answer(
            source_task=task,
            latest_student_message=user_text,
        )

        if not checked.get("handled"):
            return base

        # Some rich tasks are submitted for teacher evidence review.
        teacher_review_only = (
            checked.get("answer_status")
            == "submitted_for_evidence_review"
        )

        return {
            **base,
            "handled": True,
            "is_answer_attempt": bool(
                checked.get("is_answer_attempt")
            ),
            "is_correct": (
                None
                if teacher_review_only
                else bool(checked.get("task_complete"))
            ),
            "evidence_is_correct": bool(checked.get("evidence_is_correct")),
            "task_complete": bool(
                checked.get("task_complete")
            ),
            "answer_status": str(
                checked.get("answer_status")
                or "validated"
            ),
            "feedback": str(
                checked.get("feedback") or ""
            ),
            "misconception": checked.get("misconception"),
            "validator_source": "source_task_validation_contract",
            "raw_result": dict(checked),
        }

    except Exception as exc:
        print(
            "APPROVED TASK VALIDATOR ERROR:",
            repr(exc),
            flush=True,
        )
        return base



def _task_presentation_visual_plan(task: dict | None) -> dict:
    """Resolve a task-start visual through Visual Contract V1.1 only.

    This helper supplies runtime observations. It does not decide which
    representation a task should use or when a curriculum visual should appear.
    """
    if not isinstance(task, dict):
        return {
            "needs_visual": False,
            "visual_type": "none",
            "visual_data": {},
            "reason": "No active task is available for visual resolution.",
            "reveals_answer": False,
            "generated_by": "Visual Contract V1.1",
            "visual_contract_attached": False,
        }

    student_id = st.session_state.get("active_student_id", "alex")
    language_preference = _get_active_language_preference(student_id)
    problem_text = _source_task_student_prompt(task)

    runtime_state = build_visual_runtime_state(
        user_text="",
        problem_text=problem_text,
        tutor_reply="",
        language=language_preference,
        support_level=0,
        turn_type="task_presentation",
        student_requests_visual=False,
        probe_count=int(
            st.session_state.get(
                "adaptive_probe_count",
                0,
            )
        ),
    )

    # Native V1.1 contracts may reference this generic runtime observation.
    runtime_state.setdefault("turn", {})
    runtime_state["turn"]["task_presentation"] = True

    if course_reference_flow_enabled(task):
        return execute_task_asset_only_v1_1(task=task, runtime_state=runtime_state)
    return resolve_student_visual(
        task=task,
        runtime_state=runtime_state,
        freeform_fallback=None,
    )



def _localized_source_task_prompt(task: dict) -> str:
    """Localize only the student-facing wording of an approved task.

    The original task dict remains authoritative for validation, evidence,
    micro-skill identity, hints, and visuals. This only changes what the learner
    sees/hears so bilingual voice controls receive both language sections.
    """
    original = _source_task_student_prompt(task)
    if not original:
        return ""

    student_id = st.session_state.get("active_student_id", "alex")
    language_preference = _get_active_language_preference(student_id)

    return enforce_response_language(
        original,
        language_preference,
        context_note=(
            "student-facing wording for an approved Grade 6 Course Mode math task. "
            "Keep the situation-to-question flow, ordered questions, and concise sentences. "
            "Preserve every number, quantity label, choice, and mathematical relationship. "
            "Do NOT turn the text back into database field names such as X Axis, "
            "Forward Query, Base Pair, Given Statements, or Subtasks."
        ),
    )


def _activate_source_task(task: dict, *, reset_conversation: bool = True, display_prompt: str | None = None) -> None:
    """Make one approved task the durable context for the student session."""
    if not isinstance(task, dict):
        return

    _clear_personalized_problem_state()

    task_id = str(task.get("source_task_id") or "").strip()
    micro_skill_id = str(task.get("micro_skill_id") or "").strip()
    if not task_id or not micro_skill_id:
        return

    st.session_state.course_related_problem_active = False
    st.session_state.course_related_problem_text = ""
    st.session_state.course_related_problem_bridge = ""

    st.session_state.active_source_task_id = task_id
    st.session_state.active_source_task_micro_skill_id = micro_skill_id
    st.session_state.active_source_task_payload = dict(task)
    st.session_state.seen_source_task_ids = list(
        dict.fromkeys(
            [
                *st.session_state.get("seen_source_task_ids", []),
                task_id,
            ]
        )
    )
    if display_prompt is None:
        display_prompt = _localized_source_task_prompt(task)
    st.session_state.current_problem_text = display_prompt
    st.session_state.problem_solved = False
    st.session_state.pending_scaffold_check = {}
    st.session_state.hint_level = 0
    st.session_state.curriculum_evidence = _source_task_evidence(task)

    if reset_conversation:
        initial_visual_plan = _task_presentation_visual_plan(task)

        task_start_message = {
            "role": "assistant",
            "content": display_prompt,
            "voice_kind": "problem",
            "source_task_id": task_id,
            "visual_problem_text": display_prompt,
            "needs_visual": bool(
                initial_visual_plan.get("needs_visual", False)
            ),
            "visual_type": initial_visual_plan.get(
                "visual_type",
                "none",
            ),
            "visual_data": initial_visual_plan.get(
                "visual_data",
                {},
            ),
            "reason": initial_visual_plan.get("reason", ""),
            "reveals_answer": False,
            "visual_id": initial_visual_plan.get("visual_id"),
            "representation_type": initial_visual_plan.get(
                "representation_type",
                "none",
            ),
            "generated_by": initial_visual_plan.get(
                "generated_by",
                "",
            ),
            "source_resolver": initial_visual_plan.get(
                "source_resolver",
            ),
            "quality_gate": initial_visual_plan.get(
                "quality_gate",
                {},
            ),
        }
        history = st.session_state.setdefault("chat_history", [])
        append_problem_start(history, task_start_message)


def _compact_task_records(value, *, limit: int = 8) -> list[dict]:
    """Keep runtime grounding factual and bounded for the LLM context."""
    if not isinstance(value, list):
        return []
    return [dict(item) for item in value[:limit] if isinstance(item, dict)]


def _source_task_runtime_context(source_task: dict | None) -> str:
    """Build the durable, approved task contract sent to the existing LLM.

    This is context, not a second rule engine: the LLM remains responsible for
    understanding a natural answer, a Chinese/Spanish paraphrase, a follow-up,
    or a message that is unrelated to the selected task.
    """
    if not isinstance(source_task, dict):
        return ""

    contract = {
        "source_task_id": source_task.get("source_task_id"),
        "canonical_title": source_task.get("canonical_title"),
        "micro_skill_id": source_task.get("micro_skill_id"),
        "task_spec": source_task.get("task_spec") or {},
        "canonical_vocabulary": _compact_task_records(source_task.get("vocabulary")),
        "possible_misconceptions": _compact_task_records(source_task.get("misconceptions")),
        "prerequisites": _compact_task_records(source_task.get("prerequisites")),
        "validator_and_evidence_rules": _compact_task_records(source_task.get("evidence_rules")),
        "released_hints": _compact_task_records(source_task.get("hints")),
    }
    factual_contract = json.dumps(contract, ensure_ascii=False, default=str)

    return (
        "CURRENT TEACHER-APPROVED TASK CONTEXT — keep this context for the "
        "entire selected-task conversation.\n"
        f"{factual_contract}\n\n"
        "Use the task specification, micro-skill, canonical vocabulary, and "
        "validator/evidence rules as the curriculum facts for this task. "
        "Interpret the student's meaning semantically in English, Spanish, "
        "Chinese, or a bilingual message. Equivalent mathematical wording is "
        "valid even if the student does not repeat a canonical vocabulary term. "
        "Do not turn vocabulary into a glossary or quiz.\n\n"
        "First decide whether the student's message is an answer or follow-up "
        "about this task. If it is, use the approved validator/evidence rules "
        "and the student's reasoning before saying it is correct or incorrect. "
        "If the message is unrelated, ambiguous, or a different math question, "
        "respond naturally as a math-learning assistant, ask a clarifying "
        "question when needed, and do not pretend it is evidence for this task. "
        "Do not replace or discard this selected task because a retrieval search "
        "does not match the latest student wording."
    )


def _source_task_evidence(source_task: dict, retrieval: dict | None = None) -> dict:
    """Represent the selected approved task in the existing evidence panel."""
    evidence = {
        "source_task": dict(source_task),
        "context": _source_task_runtime_context(source_task),
        "matches": [],
        "retrieval_method": "selected_teacher_approved_task",
    }
    if isinstance(retrieval, dict):
        evidence["latest_retrieval"] = dict(retrieval)
    return evidence


def _enter_course_mode() -> None:
    """Enter structured curriculum mode without changing tutor logic."""
    st.session_state.course_mode = True
    st.session_state.course_switch_panel_open = False
    st.session_state.course_related_problem_active = False
    st.session_state.course_related_problem_text = ""
    st.session_state.course_related_problem_bridge = ""
    st.session_state.hint_level = 0
    st.session_state.support_request_count = 0
    st.session_state.problem_solved = False
    # Course Mode owns its own approved task graph. Keep accumulated Random
    # learning evidence, but release the active Random problem mapping.
    st.session_state.random_curriculum_bridge = {}


def _return_to_course_anchor_problem() -> None:
    """Leave a related side problem and restore the anchored course task."""
    _clear_personalized_problem_state()
    anchor = st.session_state.get("active_source_task_payload")
    st.session_state.course_related_problem_active = False
    st.session_state.course_related_problem_text = ""
    st.session_state.course_related_problem_bridge = ""
    st.session_state.problem_solved = False
    st.session_state.hint_level = 0
    st.session_state.support_request_count = 0

    if isinstance(anchor, dict) and anchor:
        st.session_state.current_problem_text = _source_task_student_prompt(anchor)


def _exit_course_mode() -> None:
    """Return to general math help and release the structured course task."""
    _clear_personalized_problem_state()
    st.session_state.course_mode = False
    st.session_state.course_switch_panel_open = False
    st.session_state.course_related_problem_active = False
    st.session_state.course_related_problem_text = ""
    st.session_state.course_related_problem_bridge = ""
    st.session_state.active_source_task_id = ""
    st.session_state.active_source_task_micro_skill_id = ""
    st.session_state.active_source_task_payload = {}
    st.session_state.current_problem_text = ""
    st.session_state.problem_solved = False
    st.session_state.hint_level = 0
    st.session_state.support_request_count = 0
    st.session_state.prerequisite_remediation_active = False
    st.session_state.prerequisite_remediation_micro_skill_id = ""
    st.session_state.prerequisite_remediation_task_payload = {}
    st.session_state.prerequisite_return_target_micro_skill_id = ""
    st.session_state.prerequisite_runtime_directive = {}
    st.session_state.prerequisite_return_anchor = {}
    # Returning to Random Mode starts without an old problem-to-curriculum
    # attachment. The next new Random problem is matched fresh.
    st.session_state.random_curriculum_bridge = {}


def _render_source_task_picker() -> dict | None:
    """Keep the existing teacher-approved task picker on the restored page."""
    try:
        catalog = get_runtime_source_task_catalog()
    except Exception as exc:
        print("SOURCE TASK CATALOG ERROR:", repr(exc), flush=True)
        return None

    if not catalog:
        return None

    try:
        types=get_runtime_course_types(catalog)
    except Exception:
        st.error('The course types could not be loaded. Please try again.')
        return None
    if types:
        lesson_id=st.selectbox('Problem type',list(types),format_func=types.get,
                               key='course_problem_type')
        if st.button('Get a practice question',type='primary',key='get_course_question'):
            seen=set(st.session_state.get('seen_source_task_ids',[]))
            choices=[row for row in catalog if row.get('lesson_id')==lesson_id
                     and row['source_task_id'] not in seen]
            if not choices:
                st.info('You have tried all available questions in this type. Choose another type to continue.')
                return None
            selected=choices[0]
            try:
                graph=get_runtime_source_task_graph(str(selected['micro_skill_id']))
            except Exception:
                st.error('The question could not be loaded. Please try again.')
                return None
            task=next((row for row in graph if row['source_task_id']==selected['source_task_id']),None)
            if task:
                _activate_source_task(task)
                st.session_state.course_switch_panel_open=False
                st.rerun()
        return _active_source_task()

    by_id = {
        str(row["source_task_id"]): row
        for row in catalog
        if row.get("source_task_id")
    }
    options = [""] + list(by_id)
    active_id = str(st.session_state.get("active_source_task_id") or "")
    picker_key = f"source_task_picker::{active_id or 'none'}"
    selected_id = st.selectbox(
        "Math Course",
        options=options,
        index=options.index(active_id) if active_id in options else 0,
        format_func=lambda task_id: (
            "Choose a Math course task"
            if not task_id else _source_task_label(by_id[task_id])
        ),
        key=picker_key,
    )
    if not selected_id:
        return None

    selected = by_id[selected_id]
    active = _active_source_task()
    if not active or active.get("source_task_id") != selected_id:
        graph = get_runtime_source_task_graph(str(selected.get("micro_skill_id") or ""))
        active = next(
            (task for task in graph if task.get("source_task_id") == selected_id),
            None,
        )
        if not active:
            return None
        _activate_source_task(active)

        # The student has chosen a course problem. Collapse the chooser so the
        # normal Course Mode view returns to the two clear actions.
        st.session_state.course_switch_panel_open = False

    st.caption(f"Using Math course task: {active.get('canonical_title')}")
    return active


def _is_similar_problem_request(user_text: str) -> bool:
    text = str(user_text or "").lower()
    return (
        "similar practice problem" in text
        or "similar problem" in text
    )



def _next_published_source_task(
    source_task: dict | None,
) -> dict | None:
    """Return another approved task from the same micro-skill.

    Priority:
    1. another approved source task
    2. an approved original practice template
    """

    if not isinstance(source_task, dict):
        return None

    micro_skill_id = str(
        source_task.get("micro_skill_id") or ""
    ).strip()

    current_id = str(
        source_task.get("source_task_id") or ""
    ).strip()

    if not micro_skill_id:
        return None

    # --------------------------------
    # Pool A: approved source tasks
    # --------------------------------
    try:
        source_graph = get_runtime_source_task_graph(
            micro_skill_id
        )
    except Exception as exc:
        print(
            "SIMILAR SOURCE TASK READ ERROR:",
            repr(exc),
            flush=True,
        )
        source_graph = []

    original_prompt = _source_task_student_prompt(source_task).strip()
    ordered_sources = sorted(
        [task for task in source_graph if isinstance(task, dict)],
        key=lambda task: (
            int(task.get("sequence_in_skill") or 0),
            str(task.get("source_task_id") or ""),
        ),
    )

    seen_ids = {
        str(task_id)
        for task_id in st.session_state.get(
            "seen_source_task_ids",
            [],
        )
        if str(task_id)
    }

    # --------------------------------
    # 1. Another approved source task
    # --------------------------------
    for task in ordered_sources:
        task_id = str(
            task.get("source_task_id") or ""
        )

        if not task_id or str(task.get("micro_skill_id") or "") != micro_skill_id:
            continue

        if task_id == current_id:
            continue

        if task_id in seen_ids:
            continue

        prompt = _source_task_student_prompt(task).strip()
        if not prompt or prompt == original_prompt:
            continue
        return task

    # --------------------------------
    # 2. Unseen approved practice task
    # --------------------------------
    try:
        practice_graph = get_runtime_practice_task_graph(micro_skill_id)
    except Exception as exc:
        print("SIMILAR PRACTICE TASK READ ERROR:", repr(exc), flush=True)
        practice_graph = []
    ordered_practice = sorted(
        [task for task in practice_graph if isinstance(task, dict)],
        key=lambda task: (str(task.get("question_template_id") or ""),
                          str(task.get("source_task_id") or "")),
    )

    for task in ordered_practice:
        task_id = str(
            task.get("source_task_id") or ""
        )

        if not task_id or str(task.get("micro_skill_id") or "") != micro_skill_id:
            continue

        if task_id == current_id:
            continue

        if task_id in seen_ids:
            continue

        prompt = _source_task_student_prompt(task).strip()
        if not prompt or prompt == original_prompt:
            continue
        return task

    return None


def _similar_practice_response() -> str:
    active_source_task = _active_source_task()

    # Course practice selects a distinct reviewed task in the same skill,
    # then personalizes only that task's wording with the existing model call.
    # If the reviewed pool is exhausted, personalize the current task instead.
    if active_source_task:
        student_id = st.session_state.get("active_student_id", "alex")
        student_record = load_student(student_id)
        profile = get_context_profile(student_record)
        mode = str(
            profile.get("personalization_mode") or "use_interests"
        ).strip()
        interests = [
            str(item).strip()
            for item in (profile.get("interests") or [])
            if str(item).strip()
        ]
        language_preference = _get_active_language_preference(student_id)

        base_task = _next_published_source_task(active_source_task)
        is_new_task = base_task is not None
        if base_task is None:
            base_task = active_source_task
        original_prompt = _source_task_student_prompt(base_task)

        result = personalize_problem_context(
            original_problem=original_prompt,
            interests=interests,
            mode=mode,
            response_language=language_preference,
        )

        display_problem = str(
            result.get("problem") or original_prompt
        ).strip()
        personalized = bool(result.get("personalized"))
        context_used = str(result.get("context_used") or "").strip()

        if is_new_task:
            _activate_source_task(base_task, reset_conversation=False, display_prompt=display_problem)
        st.session_state.personalized_problem_active = personalized
        st.session_state.personalized_problem_text = (
            display_problem if personalized else ""
        )
        st.session_state.personalized_problem_source_task_id = str(
            base_task.get("source_task_id") or ""
        )
        st.session_state.personalized_problem_context = context_used
        st.session_state.current_problem_text = display_problem
        st.session_state.problem_solved = False
        st.session_state.hint_level = 0

        if mode == "original":
            return (
                "Here is the original course problem:\n\n"
                f"{display_problem}"
            )

        if personalized:
            return (
                ("Here is a new reviewed problem using a personalized context"
                 if is_new_task else
                 "No new reviewed problem is available for this skill. Here is the same course problem using a personalized context")
                + (f" ({context_used})" if context_used else "")
                + ":\n\n"
                f"{display_problem}"
            )

        return (
            "I kept the reviewed problem unchanged because a safe "
            "personalized rewrite was not available:\n\n"
            f"{display_problem}"
        )

    # Free Mode uses an approved source-task match only. A model may safely
    # rephrase an approved task, but it may not invent a new problem.
    bridge = st.session_state.get("random_curriculum_bridge", {})
    bridge = bridge if isinstance(bridge, dict) else {}
    matched_task = bridge.get("task") if isinstance(bridge.get("task"), dict) else {}
    current_problem = str(st.session_state.get("current_problem_text", "")).strip()
    candidate_task = None

    if bridge.get("matched") and str(bridge.get("match_type") or "") == "exact_task" and matched_task:
        candidate_task = _next_published_source_task(matched_task) or matched_task
    elif bridge.get("matched") and str(bridge.get("micro_skill_id") or "").strip():
        micro_skill_id = str(bridge.get("micro_skill_id") or "").strip()
        try:
            approved_tasks = get_runtime_source_task_graph(micro_skill_id)
        except Exception as exc:
            print("SIMILAR SOURCE TASK READ ERROR:", repr(exc), flush=True)
            approved_tasks = []
        seen_ids = {
            str(value)
            for value in st.session_state.get("seen_source_task_ids", [])
            if str(value).strip()
        }
        ordered_tasks = sorted(
            [item for item in approved_tasks if isinstance(item, dict)],
            key=lambda item: (
                int(item.get("sequence_in_skill") or 0),
                str(item.get("source_task_id") or ""),
            ),
        )
        candidate_task = next(
            (
                item for item in ordered_tasks
                if str(item.get("source_task_id") or "") not in seen_ids
                and _source_task_student_prompt(item).strip()
                and _source_task_student_prompt(item).strip() != current_problem
            ),
            None,
        )

    if not isinstance(candidate_task, dict):
        return (
            "I don’t have another reviewed problem for this topic right now. "
            "We can keep working on the current problem, or you can choose a "
            "reviewed Course Mode problem."
        )

    student_id = st.session_state.get("active_student_id", "alex")
    student_record = load_student(student_id)
    profile = get_context_profile(student_record)
    mode = str(profile.get("personalization_mode") or "use_interests").strip()
    interests = [
        str(item).strip()
        for item in (profile.get("interests") or [])
        if str(item).strip()
    ]
    language_preference = _get_active_language_preference(student_id)
    original_prompt = _source_task_student_prompt(candidate_task)
    result = personalize_problem_context(
        original_problem=original_prompt,
        interests=interests,
        mode=mode,
        response_language=language_preference,
    )
    display_problem = str(result.get("problem") or original_prompt).strip()
    personalized = bool(result.get("personalized"))
    _activate_source_task(
        candidate_task,
        reset_conversation=False,
        display_prompt=display_problem,
    )
    st.session_state.random_curriculum_bridge = {}
    st.session_state.personalized_problem_active = personalized
    st.session_state.personalized_problem_text = display_problem if personalized else ""
    st.session_state.personalized_problem_source_task_id = str(
        candidate_task.get("source_task_id") or ""
    )
    st.session_state.personalized_problem_context = str(
        result.get("context_used") or ""
    ).strip()
    st.session_state.current_problem_text = display_problem
    st.session_state.problem_solved = False
    st.session_state.hint_level = 0

    if personalized:
        return (
            "Here is a new reviewed problem using a personalized context"
            + (f" ({st.session_state.personalized_problem_context})"
               if st.session_state.personalized_problem_context else "")
            + f":\n\n{display_problem}"
        )
    return (
        "Here is a new reviewed problem. I kept its approved wording because "
        "a safe personalized rewrite was not available:\n\n"
        f"{display_problem}"
    )

def _extract_similar_problem_text(assistant_text: str) -> str:
    lines = [
        line.strip()
        for line in str(assistant_text or "").splitlines()
        if line.strip()
    ]

    selected = []

    for line in lines:
        lower = line.lower()

        if lower.startswith("here is a similar practice problem"):
            continue

        if lower.startswith((
            "how would",
            "how can",
            "what operation",
            "what should",
            "what is the first",
            "how could",
        )):
            break

        if any(ch.isdigit() for ch in line):
            selected.append(line)

    if selected:
        return " ".join(selected).strip()

    return str(assistant_text or "").strip()



def _csv_from_list(value) -> str:
    if isinstance(value, str):
        return value

    if isinstance(value, (list, tuple, set)):
        return ", ".join(str(item).strip() for item in value if str(item).strip())

    if value is None:
        return ""

    return str(value)


def _list_from_csv(value: str) -> list[str]:
    seen = set()
    items = []

    for item in str(value or "").split(","):
        text = item.strip()

        if not text:
            continue

        key = text.lower()

        if key in seen:
            continue

        seen.add(key)
        items.append(text)

    return items


def _options_with_current(options: list[str], current: str) -> list[str]:
    merged = list(options)

    if current and current not in merged:
        merged.append(current)

    return merged


def _render_contextualization_setup(
    student_id: str,
    student: dict,
    *,
    embedded: bool = False,
    heading: str = "🌟 Personalize My Practice",
    submit_label: str = "💾 Save Practice Preferences",
    open_chat_after_save: bool = False,
) -> dict:
    """Simple student settings: language + interests only."""
    profile = get_context_profile(student)
    learner = (
        profile.get("learner")
        if isinstance(profile.get("learner"), dict)
        else {}
    )

    interest_options = INTEREST_OPTIONS

    stored_interests = {
        str(item).strip().casefold()
        for item in (profile.get("interests") or [])
        if str(item).strip()
    }
    current_interests = [
        option
        for option in interest_options
        if option.casefold() in stored_interests
    ]

    legacy_aliases = {
        "video games": "Games",
        "games": "Games",
        "baking": "Baking",
        "basketball": "Basketball",
        "soccer": "Soccer",
        "building things": "Building Things",
        "shopping": "Shopping",
        "music": "Music",
        "animals": "Animals",
        "technology": "Technology",
        "travel": "Travel",
    }
    for old_interest in stored_interests:
        mapped = legacy_aliases.get(old_interest)
        if mapped and mapped not in current_interests:
            current_interests.append(mapped)

    panel = (
        st.container(border=True)
        if embedded
        else st.expander(heading, expanded=False)
    )

    with panel:
        if embedded:
            st.markdown(f"#### {heading}")

        st.caption(
            "Choose your language and interests. "
            "MathBridge may use your interests to make practice examples feel more familiar."
        )

        with st.form(f"personalized_practice_form_{student_id}"):
            language_options = list(LANGUAGE_MODE_OPTIONS)
            current_language = normalize_language_preference(
                learner.get("language_preference", "English")
            )

            language_preference = st.selectbox(
                "Language",
                options=language_options,
                index=(
                    language_options.index(current_language)
                    if current_language in language_options
                    else 0
                ),
            )

            selected_interests = st.multiselect(
                "My interests (choose up to 3)",
                options=interest_options,
                default=current_interests[:3],
                max_selections=3,
                help=(
                    "MathBridge may use these interests when it creates or "
                    "contextualizes practice examples."
                ),
            )

            st.markdown("**🔊 Reading Support**")
            auto_read_new_questions = st.checkbox(
                "Automatically read MathBridge responses aloud",
                value=bool(learner.get("auto_read_new_questions", False)),
                help=(
                    "When enabled, MathBridge keeps reading its own questions, "
                    "hints, explanations, diagnostic prompts, remediation, and "
                    "other tutor responses aloud. The student's own typed replies "
                    "are never read automatically. Voice is reading support and "
                    "does not count as a math hint."
                ),
            )

            submitted = st.form_submit_button(
                submit_label,
                type="primary",
                use_container_width=True,
            )

        if submitted:
            updated_profile = dict(profile)
            updated_learner = dict(learner)
            updated_learner["language_preference"] = (
                normalize_language_preference(language_preference)
            )
            updated_learner["auto_read_new_questions"] = bool(
                auto_read_new_questions
            )
            updated_profile["learner"] = updated_learner
            updated_profile["interests"] = list(selected_interests)

            # Compatibility only: no extra setting is shown to students.
            updated_profile["personalization_mode"] = (
                "use_interests"
                if selected_interests
                else "original"
            )

            student = update_context_profile(
                student_id,
                updated_profile,
            )
            st.session_state.pop(
                f"voice_auto_read_runtime::{student_id}",
                None,
            )
            st.success("Settings saved.")

            if open_chat_after_save:
                st.session_state.view = "student"

            st.rerun()

        interests = [
            str(item)
            for item in (profile.get("interests") or [])[:3]
            if str(item).strip()
        ]
        if interests:
            st.caption("Saved interests: " + " · ".join(interests))
        else:
            st.caption("Saved interests: none")

    return student



def _render_free_mode_quick_actions(student_id: str, student: dict) -> dict:
    """Keep Chat actions focused only on learning actions.

    Student preferences live on Overview / My Learning Profile, not beside
    learning-mode buttons.
    """
    st.markdown("**Quick learning actions**")
    free_col, course_col = st.columns(2)

    with free_col:
        if st.button(
            "💬 Free Math Help",
            use_container_width=True,
            key="random_mode_action",
            help="Ask any math question in the free-form MathBridge tutoring mode.",
        ):
            if st.session_state.get("course_mode", False):
                _exit_course_mode()
            st.rerun()

    with course_col:
        if st.button(
            "📘 Review Today's Math Course",
            use_container_width=True,
            key="review_today_math_course",
        ):
            _enter_course_mode()
            st.rerun()

    return student


def render_student_overview_settings() -> None:
    """Student Overview = fixed learning-profile/settings screen.

    This reuses the same stored context profile used by tutoring. No duplicate
    preference store is created.
    """
    _init_state()

    student_ids = get_allowed_student_ids()
    if not student_ids:
        load_student("alex")
        student_ids = ["alex"]

    student_id = student_ids[0]
    st.session_state.active_student_id = student_id
    st.session_state.student_id = student_id

    student = load_student(student_id)
    student_name = student.get("name", student_id.capitalize())

    st.caption(f"Student Profile: {student_name}")
    st.title("My Learning Profile")
    st.write(
        "Choose how you want MathBridge to support your practice. "
        "You can return to Overview later if you want to change these settings."
    )

    _render_contextualization_setup(
        student_id,
        student,
        embedded=True,
        heading="Practice Settings",
        submit_label="💾 Save Settings & Open Student Chat",
        open_chat_after_save=True,
    )


def render():
    _init_state()

    student_ids = get_allowed_student_ids()

    if not student_ids:
        load_student("alex")
        student_ids = ["alex"]


    if st.session_state.active_student_id not in student_ids:
        st.session_state.active_student_id = student_ids[0]
        st.session_state.student_id = student_ids[0]


    if (
        "student_selector_v2" not in st.session_state
        or st.session_state.student_selector_v2 not in student_ids
    ):
        st.session_state.student_selector_v2 = (
            st.session_state.active_student_id
        )

    student_records = {
        sid: load_student(sid)
        for sid in student_ids
    }

    if st.session_state.get("role") == "Student":
        selected_student_id = student_ids[0]
        student_name = student_records[selected_student_id].get(
            "name",
            selected_student_id.capitalize(),
        )
        st.caption(f"Student Profile: {student_name}")
    else:
        default_index = (
            student_ids.index(st.session_state.active_student_id)
            if st.session_state.active_student_id in student_ids
            else 0
        )

        selected_student_id = st.selectbox(
            "Student Profile",
            options=student_ids,
            index=default_index,
            format_func=lambda student_id: student_records[student_id].get(
                "name",
                student_id.capitalize(),
            ),
            key="student_selector_v2",
            on_change=_on_student_change,
        )

        st.session_state.active_student_id = selected_student_id
        st.session_state.student_id = selected_student_id


    student_id = st.session_state.active_student_id
    _record_student_page_session_start(student_id)
    # Reuse the record already loaded into student_records for this Streamlit rerun.
    # Do not issue a second student_memory SELECT for the same student.
    student = student_records.get(student_id) or load_student(student_id)
    if st.session_state.get("student_runtime_owner") != student_id:
        st.session_state.chat_history = []
        st.session_state.signals = {}
        st.session_state.curriculum_evidence = {}
        st.session_state.session_saved = False
        st.session_state.hint_level = 0
        st.session_state.current_problem_text = ""
        st.session_state.problem_solved = False
        st.session_state.current_topic = None
        st.session_state.support_request_count = 0
        st.session_state.active_source_task_id = ""
        st.session_state.active_source_task_micro_skill_id = ""
        st.session_state.active_source_task_payload = {}
        st.session_state.seen_source_task_ids = []
        st.session_state.personalized_problem_active = False
        st.session_state.personalized_problem_text = ""
        st.session_state.personalized_problem_source_task_id = ""
        st.session_state.personalized_problem_context = ""
        st.session_state.course_mode = False
        st.session_state.course_switch_panel_open = False
        st.session_state.practice_preferences_open = False
        st.session_state.review_topic_panel_open = False
        st.session_state.review_topic_panel_location = "top"
        st.session_state.course_related_problem_active = False
        st.session_state.course_related_problem_text = ""
        st.session_state.course_related_problem_bridge = ""
        st.session_state.prerequisite_remediation_active = False
        st.session_state.prerequisite_remediation_micro_skill_id = ""
        st.session_state.prerequisite_remediation_task_payload = {}
        st.session_state.prerequisite_return_target_micro_skill_id = ""
        st.session_state.prerequisite_runtime_directive = {}
        st.session_state.prerequisite_return_anchor = {}
        st.session_state.prerequisite_remediation_phase = ""
        st.session_state.prerequisite_remediation_stack = []
        st.session_state.prerequisite_pending_lower_probe = {}
        st.session_state.task_learning_states = {}
        st.session_state.random_curriculum_bridge = {}
        st.session_state.random_skill_learning_states = {}
        st.session_state.student_runtime_owner = student_id


    if os.getenv("DEBUG_UI", "0") == "1":
        st.caption(
            f"Current data file: data/memory/{student_id}.json"
        )

    # Student-facing page: keep the chat at full width.
    # Internal signals/curriculum evidence remain available to the runtime,
    # but are no longer rendered in the Student UI.
    col_chat = st.container()

    with col_chat:
        signals = st.session_state.get("signals") or {}
        topic = (
            signals.get("concept")
            or student.get("current_topic")
            or "Fractions"
        )

        st.subheader("Student Chat: Math Support")

        voice_language = _get_active_language_preference(
            student_id,
            student=student,
        )
        voice_auto_read = _render_chat_voice_controls(
            student_id,
            student,
        )

        if not st.session_state.get("course_mode", False):
            st.markdown("**💬 Free Math Help**")
            st.caption(
                "Ask any math question below. MathBridge will support you in a free-form tutoring session."
            )

            if not st.session_state.get("chat_history"):
                welcome_language = _get_active_language_preference(
                    st.session_state.get("active_student_id", "alex")
                )
                welcome_title, welcome_body = _free_mode_welcome_copy(
                    welcome_language
                )

                with st.chat_message("assistant"):
                    st.markdown(f"**{welcome_title}**")
                    st.markdown(welcome_body)
                    st.caption(
                        "Explain a class concept · Review a topic · "
                        "Work through a problem · Ask a math question"
                    )

            student = _render_free_mode_quick_actions(
                student_id,
                student,
            )

        else:
            current_task=_active_source_task() or {}
            topic=str((current_task.get('task_spec') or {}).get('topic') or '')
            heading=f'Math Course · {topic}' if topic else 'Math Course'
            st.markdown(f'**📘 {heading}** &nbsp;&nbsp; `Course Mode`')

            switch_col, exit_col = st.columns(2)

            with switch_col:
                if st.button(
                    "🔄 Try Another Course Problem",
                    use_container_width=True,
                    key="open_course_switch_panel",
                ):
                    st.session_state.course_switch_panel_open = True
                    st.rerun()

            with exit_col:
                if st.button(
                    "↩ Back to Free Math Help",
                    use_container_width=True,
                    key="exit_course_mode",
                    help="Exit Course Mode and return to Free Math Help.",
                ):
                    _exit_course_mode()
                    st.rerun()

            # On first entry, the student still needs to choose a course task.
            # After a task is active, the chooser stays hidden until the student
            # explicitly asks to try another course problem.
            if (
                not st.session_state.get("active_source_task_id")
                or st.session_state.get("course_switch_panel_open", False)
            ):
                st.caption(
                    "Choose another course-aligned problem and stay in Course Mode."
                )
                _render_source_task_picker()
            else:
                if st.session_state.get("prerequisite_remediation_active", False):
                    remediation_mid = str(
                        st.session_state.get(
                            "prerequisite_remediation_micro_skill_id", ""
                        )
                    ).strip()
                    st.caption(
                        "Prerequisite support in Course Mode"
                        + (f": {remediation_mid}" if remediation_mid else "")
                    )
                elif st.session_state.get("course_related_problem_active", False):
                    related_text = str(
                        st.session_state.get("course_related_problem_text") or ""
                    ).strip()
                    st.caption(
                        "Related question in Course Mode"
                        + (f": {related_text}" if related_text else "")
                    )
                    if st.button(
                        "↩ Return to Course Problem",
                        key="return_to_course_anchor_problem",
                    ):
                        _return_to_course_anchor_problem()
                        st.rerun()
                else:
                    active_course_task = _active_source_task()
                    if isinstance(active_course_task, dict):
                        caption = (
                            "Current course problem: "
                            f"{active_course_task.get('canonical_title') or 'Course task'}"
                        )
                        if st.session_state.get("personalized_problem_active", False):
                            context_label = str(
                                st.session_state.get("personalized_problem_context") or ""
                            ).strip()
                            caption += (
                                " · Personalized"
                                + (f" for {context_label}" if context_label else "")
                            )
                        st.caption(caption)

        signals = st.session_state.get("signals") or student.get("signals") or {}

        topic = (
            st.session_state.get("current_topic")
            or signals.get("concept")
            or student.get("current_topic")
            or "Fractions"
        )

        st.write("")

        _recover_submitted_chat_turn()
        _recover_pending_reply()
        interruption = st.session_state.get("_reply_interruption", {})
        if interruption.get("student_id") == student_id:
            if interruption.get("has_reply"):
                st.warning("This response was interrupted. The reply already received has been kept below.")
            else:
                st.warning("This response was interrupted before a reply arrived. Your question has been kept below; you can send it again.")

        pending_choice = _pending_clarification()
        for message_index, message in enumerate(st.session_state.chat_history):
            with st.chat_message(message["role"]):
                explanation, translated_explanation, learner_question = (
                    _split_instruction_for_visual(message["content"])
                    if message.get("role") == "assistant"
                    else (message["content"], "", "")
                )
                st.markdown(_student_chat_markdown(explanation))

                visual_type = message.get("visual_type", "none")
                visual_data = message.get("visual_data", {})
                needs_visual = bool(
                    message.get("needs_visual", False)
                    and not message.get("visual_hidden", False)
                )

                if not isinstance(visual_data, dict):
                    visual_data = {}
                translated_caption = ''

                if message.get("role") == "assistant" and os.getenv("DEBUG_VISUAL", "0") == "1":
                    with st.expander("DEBUG visual payload", expanded=False):
                        st.write("needs_visual:", needs_visual)
                        st.write("visual_type:", visual_type)
                        st.write("visual_data keys:", list(visual_data.keys()))
                        st.write("reason:", message.get("reason"))
                        st.write("reveals_answer:", message.get("reveals_answer"))

                if needs_visual and visual_type == "llm_svg":
                    svg = visual_data.get("svg", "")
                    caption = visual_data.get(
                        "caption",
                        "AI-generated visual explanation",
                    )

                    if svg:
                        _render_svg(svg, height=360, representation_type=message.get("representation_type", ""), representation_hint=message.get("visual_representation_hint", ""),
                                    raster_reading=str(message.get("visual_id") or "").startswith("G6.M1.T2."))
                        english_caption, translated_caption = _split_visual_caption(caption, voice_language)
                        if english_caption:
                            st.caption(english_caption)
                    else:
                        st.warning("This diagram could not be displayed. Please request a new diagram.")

                elif needs_visual and visual_type not in {"none", "llm_svg"}:
                    image = create_visual(
                        visual_type,
                        visual_data,
                    )

                    if image is not None:
                        st.image(
                            image,
                            caption=message.get(
                                "image_caption",
                                "Visual explanation",
                            ),
                            use_container_width=True,
                        )
                if learner_question:
                    st.markdown(_student_chat_markdown(learner_question))

                if translated_explanation:
                    st.markdown(_student_chat_markdown(translated_explanation))
                if translated_caption:
                    st.caption(translated_caption)

                if (pending_choice and message.get("clarification_id") == pending_choice["message_id"]):
                    for choice_index, choice in enumerate(pending_choice["options"]):
                        if st.button(choice, key=f"clarify_{student_id}_{pending_choice['message_id']}_{choice_index}", use_container_width=True):
                            _reply(choice, student_record=student, clarification_selection={"message_id": pending_choice["message_id"], "text": choice})
                    st.caption({"Chinese": "也可以直接输入你的意思。", "English/Chinese": "Or type what you mean. / 也可以直接输入你的意思。", "Spanish": "También puedes escribir lo que quieres decir.", "English/Spanish": "Or type what you mean. / También puedes escribir lo que quieres decir."}.get(voice_language, "Or type what you mean."))

                # Voice belongs to MathBridge-generated content, not the
                # learner's own typed chat messages. Preserve specialized kinds
                # when present; otherwise every assistant response is a normal
                # spoken instruction.
                if message.get("role") == "assistant":
                    voice_kind = str(
                        message.get("voice_kind") or "instruction"
                    ).strip() or "instruction"

                    render_listen_control(
                        str(message.get("content", "")).replace("<!-- mathbridge:question -->", "\n\n").replace("<!-- mathbridge:translation -->", "\n\n"),
                        key=f"{student_id}_{message_index}",
                        kind=voice_kind,
                        language_preference=voice_language,
                        auto_read_enabled=voice_auto_read,
                        student_id=student_id,
                    )

        # A correct answer is a real stopping point. Continuing is opt-in.
        if st.session_state.get("problem_solved", False):
            st.markdown("**What would you like to do next?**")
            deepen_col, similar_col = st.columns(2)

            with deepen_col:
                if st.button(
                    "🧠 Deepen Understanding",
                    use_container_width=True,
                    key="deepen_understanding_action",
                    help="Explain why the completed solution works without starting a new problem.",
                ):
                    _reply(_DEEPEN_UNDERSTANDING_PROMPT, student_record=student)

            with similar_col:
                if st.button(
                    "🔄 Similar Problem",
                    use_container_width=True,
                    key="similar_problem_action_solved",
                    help="Practice the same idea with another problem.",
                ):
                    _reply("Give me a similar practice problem.", student_record=student)
        else:
            # Preserve the existing Similar Problem action while the current
            # problem is still active.
            _left_spacer, b_similar, _right_spacer = st.columns([1, 1.2, 1])

            with b_similar:
                if st.button(
                    "🔄 Similar Problem",
                    use_container_width=True,
                    key="similar_problem_action",
                ):
                    _reply("Give me a similar practice problem.", student_record=student)

        st.write("")

        if st.session_state.get("course_mode", False) and not st.session_state.get(
            "course_related_problem_active", False
        ):
            submission_task = st.session_state.get(
                "prerequisite_remediation_task_payload"
                if st.session_state.get("prerequisite_remediation_active", False)
                else "active_source_task_payload"
            )
            submission_note = _course_text_submission_note(submission_task, voice_language)
            if submission_note:
                st.caption(submission_note)

        if st.session_state.get(
            "session_ended",
            False,
        ):
            if st.button(
                "🆕 Start New Session",
                use_container_width=True,
            ):
                _start_new_session()

    if prompt := st.chat_input(
        "Type your answer or question here...",
        key="student_chat_submission",
        on_submit=_capture_chat_submission,
    ):
        _reply(prompt, student_record=student, submitted=True)

def get_allowed_student_ids():
    role = st.session_state.get("role")
    memory_file = st.session_state.get("memory_file")
    username = st.session_state.get("username")

    if role == "Student":
        if memory_file:
            return [memory_file.replace(".json", "")]
        if username:
            return [username]
        return ["alex"]

    return list_student_ids()

def _init_state():

    if "active_student_id" not in st.session_state:
        st.session_state.active_student_id = (
            st.session_state.get("student_id", "alex")
        )
        
    if "session_ended" not in st.session_state:
        st.session_state.session_ended = False

    if "course_mode" not in st.session_state:
        st.session_state.course_mode = False

    if "course_switch_panel_open" not in st.session_state:
        st.session_state.course_switch_panel_open = False

    if "practice_preferences_open" not in st.session_state:
        st.session_state.practice_preferences_open = False

    if "review_topic_panel_open" not in st.session_state:
        st.session_state.review_topic_panel_open = False

    if "review_topic_panel_location" not in st.session_state:
        st.session_state.review_topic_panel_location = "top"

    if "last_problem_relationship" not in st.session_state:
        st.session_state.last_problem_relationship = {}

    if "course_related_problem_active" not in st.session_state:
        st.session_state.course_related_problem_active = False

    if "course_related_problem_text" not in st.session_state:
        st.session_state.course_related_problem_text = ""

    if "course_related_problem_bridge" not in st.session_state:
        st.session_state.course_related_problem_bridge = ""

    if "prerequisite_remediation_active" not in st.session_state:
        st.session_state.prerequisite_remediation_active = False

    if "prerequisite_remediation_micro_skill_id" not in st.session_state:
        st.session_state.prerequisite_remediation_micro_skill_id = ""

    if "prerequisite_remediation_task_payload" not in st.session_state:
        st.session_state.prerequisite_remediation_task_payload = {}

    if "prerequisite_return_target_micro_skill_id" not in st.session_state:
        st.session_state.prerequisite_return_target_micro_skill_id = ""

    if "prerequisite_runtime_directive" not in st.session_state:
        st.session_state.prerequisite_runtime_directive = {}

    if "prerequisite_return_anchor" not in st.session_state:
        st.session_state.prerequisite_return_anchor = {}

    if "prerequisite_remediation_phase" not in st.session_state:
        st.session_state.prerequisite_remediation_phase = ""

    if "prerequisite_remediation_stack" not in st.session_state:
        st.session_state.prerequisite_remediation_stack = []

    if "prerequisite_pending_lower_probe" not in st.session_state:
        st.session_state.prerequisite_pending_lower_probe = {}


    st.session_state.student_id = (
        st.session_state.active_student_id
    )

    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    if "signals" not in st.session_state:
        st.session_state.signals = {}

    if "session_saved" not in st.session_state:
        st.session_state.session_saved = False

    if "student_session_cache" not in st.session_state:
        st.session_state.student_session_cache = {}

    if "curriculum_evidence" not in st.session_state:
        st.session_state.curriculum_evidence = {}

    if "hint_level" not in st.session_state:
        st.session_state.hint_level = 0

    if "current_problem_text" not in st.session_state:
        st.session_state.current_problem_text = ""
    if "problem_solved" not in st.session_state:
        st.session_state.problem_solved = False

    if "context_used" not in st.session_state:
        st.session_state.context_used = {}

    if "support_request_count" not in st.session_state:
        st.session_state.support_request_count = 0

    if "active_source_task_id" not in st.session_state:
        st.session_state.active_source_task_id = ""

    if "active_source_task_micro_skill_id" not in st.session_state:
        st.session_state.active_source_task_micro_skill_id = ""

    if "active_source_task_payload" not in st.session_state:
        st.session_state.active_source_task_payload = {}

    if "seen_source_task_ids" not in st.session_state:
        st.session_state.seen_source_task_ids = []

    if "personalized_problem_active" not in st.session_state:
        st.session_state.personalized_problem_active = False

    if "personalized_problem_text" not in st.session_state:
        st.session_state.personalized_problem_text = ""

    if "personalized_problem_source_task_id" not in st.session_state:
        st.session_state.personalized_problem_source_task_id = ""

    if "personalized_problem_context" not in st.session_state:
        st.session_state.personalized_problem_context = ""

    if "task_learning_states" not in st.session_state:
        st.session_state.task_learning_states = {}

    if "random_curriculum_bridge" not in st.session_state:
        st.session_state.random_curriculum_bridge = {}

    if "random_skill_learning_states" not in st.session_state:
        st.session_state.random_skill_learning_states = {}

    if "pending_scaffold_check" not in st.session_state:
        st.session_state.pending_scaffold_check = {}

    if "voice_auto_read_seen" not in st.session_state:
        st.session_state.voice_auto_read_seen = {}
    if "voice_accessibility_events" not in st.session_state:
        st.session_state.voice_accessibility_events = []
    if "voice_use_count" not in st.session_state:
        st.session_state.voice_use_count = 0
    if "voice_used" not in st.session_state:
        st.session_state.voice_used = False


def _save_student_session_state(student_id: str):
    """Save the selected student's temporary browser state."""
    st.session_state.student_session_cache[student_id] = {
        "chat_history": [
            dict(message)
            for message in st.session_state.get(
                "chat_history",
                [],
            )
        ],
        "curriculum_evidence": dict(
            st.session_state.get("curriculum_evidence", {})
        ),
        "signals": dict(
            st.session_state.get("signals", {})
        ),
        "session_saved": bool(
            st.session_state.get(
                "session_saved",
                False,
            )
        ),
        "hint_level": int(
            st.session_state.get(
                "hint_level",
                0,
            )
        ),
        "current_problem_text": str(
            st.session_state.get(
                "current_problem_text",
                "",
            )
        ),
        "problem_solved": bool(
            st.session_state.get(
                "problem_solved",
                False,
            )
        ),
        "context_used": dict(
            st.session_state.get("context_used", {})
        ),
        "support_request_count": int(
            st.session_state.get("support_request_count", 0)
        ),
        "active_source_task_id": str(
            st.session_state.get("active_source_task_id", "")
        ),
        "active_source_task_micro_skill_id": str(
            st.session_state.get("active_source_task_micro_skill_id", "")
        ),
        "active_source_task_payload": dict(
            st.session_state.get("active_source_task_payload", {})
        ),
        "seen_source_task_ids": list(
            st.session_state.get("seen_source_task_ids", [])
        ),
        "personalized_problem_active": bool(
            st.session_state.get("personalized_problem_active", False)
        ),
        "personalized_problem_text": str(
            st.session_state.get("personalized_problem_text", "")
        ),
        "personalized_problem_source_task_id": str(
            st.session_state.get("personalized_problem_source_task_id", "")
        ),
        "personalized_problem_context": str(
            st.session_state.get("personalized_problem_context", "")
        ),
        "course_related_problem_active": bool(
            st.session_state.get("course_related_problem_active", False)
        ),
        "course_related_problem_text": str(
            st.session_state.get("course_related_problem_text", "")
        ),
        "course_related_problem_bridge": str(
            st.session_state.get("course_related_problem_bridge", "")
        ),
        "prerequisite_remediation_active": bool(
            st.session_state.get("prerequisite_remediation_active", False)
        ),
        "prerequisite_remediation_micro_skill_id": str(
            st.session_state.get("prerequisite_remediation_micro_skill_id", "")
        ),
        "prerequisite_remediation_task_payload": dict(
            st.session_state.get("prerequisite_remediation_task_payload", {})
        ),
        "prerequisite_return_target_micro_skill_id": str(
            st.session_state.get("prerequisite_return_target_micro_skill_id", "")
        ),
        "prerequisite_runtime_directive": dict(
            st.session_state.get("prerequisite_runtime_directive", {})
        ),
        "prerequisite_return_anchor": dict(
            st.session_state.get("prerequisite_return_anchor", {})
        ),
        "prerequisite_remediation_phase": str(
            st.session_state.get("prerequisite_remediation_phase", "")
        ),
        "prerequisite_remediation_stack": list(
            st.session_state.get("prerequisite_remediation_stack", [])
        ),
        "prerequisite_pending_lower_probe": dict(
            st.session_state.get("prerequisite_pending_lower_probe", {})
        ),
        "task_learning_states": {
            str(task_id): dict(state)
            for task_id, state in st.session_state.get(
                "task_learning_states", {}
            ).items()
            if isinstance(state, dict)
        },
        "random_curriculum_bridge": dict(
            st.session_state.get("random_curriculum_bridge", {})
        ),
        "random_skill_learning_states": {
            str(micro_skill_id): dict(state)
            for micro_skill_id, state in st.session_state.get(
                "random_skill_learning_states", {}
            ).items()
            if isinstance(state, dict)
        },
        "pending_scaffold_check": dict(
            st.session_state.get("pending_scaffold_check", {}) or {}
        ),
    }


def _on_student_change():
    """
    Called automatically before Streamlit reruns the page
    after the selector changes.
    """
    old_student_id = st.session_state.active_student_id
    new_student_id = st.session_state.student_selector_v2

    if old_student_id == new_student_id:
        return


    _recover_submitted_chat_turn(force=True)
    _recover_pending_reply()
    _save_student_session_state(old_student_id)


    new_state = st.session_state.student_session_cache.get(
        new_student_id,
        {},
    )

    st.session_state.chat_history = [
        dict(message)
        for message in new_state.get(
            "chat_history",
            [],
        )
    ]
    
    st.session_state.signals = dict(
        new_state.get("signals", {})
    )

    st.session_state.curriculum_evidence = dict(
        new_state.get("curriculum_evidence", {})
    )

    st.session_state.session_saved = bool(
        new_state.get(
            "session_saved",
            False,
        )
    )

    st.session_state.hint_level = int(
        new_state.get(
            "hint_level",
            0,
        )
    )

    st.session_state.current_problem_text = str(
        new_state.get(
            "current_problem_text",
            "",
        )
    )
    st.session_state.problem_solved = bool(
        new_state.get("problem_solved", False)
    )

    st.session_state.context_used = dict(
        new_state.get("context_used", {})
    )

    st.session_state.support_request_count = int(
        new_state.get("support_request_count", 0)
    )

    st.session_state.active_source_task_id = str(
        new_state.get("active_source_task_id", "")
    )
    st.session_state.active_source_task_micro_skill_id = str(
        new_state.get("active_source_task_micro_skill_id", "")
    )
    st.session_state.active_source_task_payload = dict(
        new_state.get("active_source_task_payload", {})
    )
    st.session_state.seen_source_task_ids = list(
        new_state.get("seen_source_task_ids", [])
    )
    st.session_state.personalized_problem_active = bool(
        new_state.get("personalized_problem_active", False)
    )
    st.session_state.personalized_problem_text = str(
        new_state.get("personalized_problem_text", "")
    )
    st.session_state.personalized_problem_source_task_id = str(
        new_state.get("personalized_problem_source_task_id", "")
    )
    st.session_state.personalized_problem_context = str(
        new_state.get("personalized_problem_context", "")
    )
    st.session_state.course_related_problem_active = bool(
        new_state.get("course_related_problem_active", False)
    )
    st.session_state.course_related_problem_text = str(
        new_state.get("course_related_problem_text", "")
    )
    st.session_state.course_related_problem_bridge = str(
        new_state.get("course_related_problem_bridge", "")
    )
    st.session_state.prerequisite_remediation_active = bool(
        new_state.get("prerequisite_remediation_active", False)
    )
    st.session_state.prerequisite_remediation_micro_skill_id = str(
        new_state.get("prerequisite_remediation_micro_skill_id", "")
    )
    st.session_state.prerequisite_remediation_task_payload = dict(
        new_state.get("prerequisite_remediation_task_payload", {})
    )
    st.session_state.prerequisite_return_target_micro_skill_id = str(
        new_state.get("prerequisite_return_target_micro_skill_id", "")
    )
    st.session_state.prerequisite_runtime_directive = dict(
        new_state.get("prerequisite_runtime_directive", {})
    )
    st.session_state.prerequisite_return_anchor = dict(
        new_state.get("prerequisite_return_anchor", {})
    )
    st.session_state.prerequisite_remediation_phase = str(
        new_state.get("prerequisite_remediation_phase", "")
    )
    st.session_state.prerequisite_remediation_stack = list(
        new_state.get("prerequisite_remediation_stack", [])
    )
    st.session_state.prerequisite_pending_lower_probe = dict(
        new_state.get("prerequisite_pending_lower_probe", {})
    )
    st.session_state.task_learning_states = {
        str(task_id): dict(state)
        for task_id, state in (
            new_state.get("task_learning_states", {}) or {}
        ).items()
        if isinstance(state, dict)
    }
    st.session_state.random_curriculum_bridge = dict(
        new_state.get("random_curriculum_bridge", {}) or {}
    )
    st.session_state.random_skill_learning_states = {
        str(micro_skill_id): dict(state)
        for micro_skill_id, state in (
            new_state.get("random_skill_learning_states", {}) or {}
        ).items()
        if isinstance(state, dict)
    }
    st.session_state.pending_scaffold_check = dict(
        new_state.get("pending_scaffold_check", {}) or {}
    )

    st.session_state.active_student_id = new_student_id
    st.session_state.student_id = new_student_id



_DEEPEN_UNDERSTANDING_PROMPT = (
    "Help me deepen my understanding of why this correct solution works. "
    "Give one concise explanation and stop. Do not ask me another question "
    "and do not start a new problem."
)

_HINT_CONTROL_PROMPTS = {
    "give me one hint, but do not give the final answer.",
    "give me a similar practice problem.",
    _DEEPEN_UNDERSTANDING_PROMPT.casefold(),
}


def _is_deepen_understanding_request(user_text: str) -> bool:
    return (
        _normalize_for_problem_tracking(user_text)
        == _normalize_for_problem_tracking(_DEEPEN_UNDERSTANDING_PROMPT)
    )

def _collect_seen_problem_texts() -> list[str]:
    seen = []

    current_problem = st.session_state.get("current_problem_text", "")
    if current_problem:
        seen.append(str(current_problem))

    for message in st.session_state.get("chat_history", []):
        content = str(message.get("content", ""))

        for line in content.splitlines():
            line = line.strip()

            if not line:
                continue

            if "?" in line and (
                "how many" in line.lower()
                or "divided" in line.lower()
                or "unit rate" in line.lower()
                or "per" in line.lower()
            ):
                seen.append(line)

    return seen

def _current_problem_text() -> str:
    return str(
        st.session_state.get("current_problem_text", "")
    ).lower()


def _problem_mentions_fraction() -> bool:
    text = _current_problem_text()

    return bool(
        re.search(
            r"\d+/\d+|fraction|half|third|quarter|fourth|eighth|decimal",
            text,
        )
    )

def _problem_is_measurement_division() -> bool:
    text = _current_problem_text()

    return bool(
        re.search(
            r"\bhow many groups of\b|\bhow many sets of\b|\bgroups of\s+\d+\b|\bsets of\s+\d+\b|\bcan be made from\b",
            text,
        )
    )



def _normalize_for_problem_tracking(text: str) -> str:
    return re.sub(
        r"\s+",
        " ",
        str(text).strip().lower(),
    )


def _visual_history_owner_problem_text(history, assistant_index, target_norm, normalize):
    message = history[assistant_index]
    if not isinstance(message, dict):
        return ""

    source_problem = str(message.get("visual_problem_text") or "").strip()
    if source_problem:
        return source_problem

    for prior in reversed(history[:assistant_index]):
        if not isinstance(prior, dict) or prior.get("role") != "user":
            continue
        prior_text = str(prior.get("content") or "").strip()
        prior_norm = normalize(prior_text)
        if (
            prior.get("turn_type") == "new_problem"
            or prior.get("voice_kind") == "problem"
            or (target_norm and prior_norm == target_norm)
        ):
            return prior_text
        if not prior.get("turn_type"):
            break
    return ""


def latest_visual_for_problem(history, problem_text, normalize):
    target_norm = normalize(str(problem_text or "").strip())
    if not target_norm:
        return {}

    seen_representations = []
    seen_representation_keys = set()
    latest_visible = None
    for index in range(len(history) - 1, -1, -1):
        message = history[index]
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        if not (message.get("needs_visual") or message.get("visual_hidden")):
            continue
        owner = _visual_history_owner_problem_text(history, index, target_norm, normalize)
        if normalize(owner) != target_norm:
            continue

        representation = str(message.get("representation_type") or "").strip()
        for value in (representation, str(message.get("template") or "").strip()):
            representation_key = value.casefold()
            if not representation_key or representation_key in {
                "none", "llm_svg", "svg", "image"
            } or representation_key in seen_representation_keys:
                continue
            # Newest first. Keep labels even for images hidden by an older
            # version; those labels still prevent an accidental repeat.
            seen_representations.append(value)
            seen_representation_keys.add(representation_key)

        if (
            latest_visible is not None
            or message.get("visual_hidden")
            or not message.get("needs_visual")
        ):
            continue
        data = message.get("visual_data")
        if not isinstance(data, dict) or not data or message.get("visual_type") == "none":
            continue
        if message.get("visual_type") == "llm_svg" and not str(data.get("svg") or "").strip():
            continue
        latest_visible = {
            "needs_visual": True,
            "visual_type": message.get("visual_type", "none"),
            "visual_id": message.get("visual_id"),
            "representation_type": (
                representation
                or str(message.get("template") or "").strip()
                or message.get("visual_type", "none")
            ),
            "template": message.get("template"),
            "history_index": index,
        }

    if not seen_representations:
        return {}
    if latest_visible is None:
        latest_visible = {
            "needs_visual": False,
            "visual_type": "none",
            "visual_data": {},
            "representation_type": seen_representations[0],
            "history_index": None,
        }
    latest_visible["seen_representations"] = seen_representations
    return latest_visible


def _reference_visual_history(history, problem_text):
    """Only displayed SVGs from the current problem occurrence, oldest first."""
    target = _normalize_for_problem_tracking(problem_text)
    boundary = 0
    for index, message in enumerate(history):
        if isinstance(message, dict) and message.get("role") == "user" and (message.get("turn_type") == "new_problem" or message.get("voice_kind") == "problem"):
            boundary = index
    visuals = []
    for index in range(boundary, len(history)):
        message = history[index]
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        if not message.get("needs_visual") or message.get("visual_hidden"):
            continue
        owner = _visual_history_owner_problem_text(history, index, target, _normalize_for_problem_tracking)
        if _normalize_for_problem_tracking(owner) != target:
            continue
        data = message.get("visual_data") or {}
        svg = data.get("svg") if isinstance(data, dict) else None
        if not isinstance(svg, str) or not svg.strip():
            continue
        visuals.append({
            "svg": svg,
            "visual_id": message.get("visual_id"),
            "source_resolver": message.get("source_resolver"),
            "measurement": message.get("measurement"),
            "representation_type": message.get("representation_type") or message.get("template") or "",
            "visual_variant_id": message.get("visual_variant_id") or "",
            "visual_summary": message.get("visual_summary") or data.get("caption") or message.get("representation_type") or "",
        })
    return visuals


def _reference_visual_context(visuals):
    """Bound prompt size without truncating SVG into invalid XML."""
    def reference(item):
        return {key: value for key, value in item.items()
                if key != "svg" or len(value) <= 24000}
    return {
        "base": reference(visuals[0]) if visuals else {},
        "current": reference(visuals[-1]) if len(visuals) > 1 else {},
        "shown": [{key: str(value)[:320] for key, value in item.items() if key != "svg"}
                  for item in visuals[-8:]],
    }


def _hint_for_selected_visual(answer, response_payload, visual_plan):
    """Select same-call scene wording only for its accepted SVG.

    Keep neutral/validated feedback for fallback, missing images and answer
    attempts. No keyword substitution, inference from SVG, or model call.
    """
    if visual_plan.get("reference_variant_rejected") and not response_payload.get("is_answer_attempt"):
        return "Here is the course diagram. Use its given labels and relationships to explore the activity."
    if (not visual_plan.get("needs_visual")
            or visual_plan.get("generated_by") != "LLM Tutor SVG"
            or response_payload.get("is_answer_attempt")
            or response_payload.get("should_stop_hinting")):
        return answer
    hint = visual_plan.get("matched_hint")
    base = visual_plan.get("hint_base_answer")
    if (isinstance(hint, str) and hint.strip()
            and isinstance(base, str) and base.strip() and answer == base):
        return hint.strip()
    return answer


def _same_svg_content(left, right):
    from xml.etree import ElementTree as ET
    def signature(svg):
        root = ET.fromstring(svg)
        return tuple((node.tag, tuple(sorted(node.attrib.items())), (node.text or "").strip())
                     for node in root.iter())
    try:
        return signature(left) == signature(right)
    except (TypeError, ValueError, ET.ParseError):
        return str(left).strip() == str(right).strip()


def append_problem_start(history, message):
    """Append a course task prompt without deleting earlier problem turns."""
    task_id = str(message.get("source_task_id") or "")
    problem_text = str(message.get("visual_problem_text") or message.get("content") or "")
    for prior in reversed(history):
        if (
            not isinstance(prior, dict)
            or prior.get("role") != "assistant"
            or prior.get("voice_kind") != "problem"
        ):
            continue
        same_task = task_id and str(prior.get("source_task_id") or "") == task_id
        same_prompt = str(prior.get("visual_problem_text") or prior.get("content") or "") == problem_text
        if same_task or same_prompt:
            return False
        break
    history.append(dict(message))
    return True


def _is_bare_division_expression(text: str) -> bool:
    return bool(
        re.fullmatch(
            r"\s*-?\d+(?:\.\d+)?\s*/\s*-?\d+(?:\.\d+)?\s*",
            str(text or ""),
        )
    )


def _division_expression_as_words(text: str) -> str:
    match = re.fullmatch(
        r"\s*(-?\d+(?:\.\d+)?)\s*/\s*(-?\d+(?:\.\d+)?)\s*",
        str(text or ""),
    )

    if not match:
        return str(text or "")

    left, right = match.groups()
    return (
        f"The student entered the division expression {left} ÷ {right}. "
        f"Treat it as {left} divided by {right}. "
        "Do not ask the student to write the division expression again. "
        "Guide the student to estimate or compute the quotient step by step without immediately giving the final answer."
    )


def _is_control_prompt(user_text: str) -> bool:
    normalized = _normalize_for_problem_tracking(user_text)
    return normalized in _HINT_CONTROL_PROMPTS

def _infer_concept_from_text(text: str) -> str | None:
    lowered = str(text or "").lower()

    if re.search(
        r"\bcoordinate\b|\bcoordinates\b|\bpoint\s*\(|\bx-coordinate\b|\by-coordinate\b|\bquadrant\b|\bcoordinate plane\b",
        lowered,
    ):
        return "coordinate plane"

    if re.search(
        r"\bratios?\b|\bratio\b|\bcompare two quantities\b|\b\d+\s*:\s*\d+\b",
        lowered,
    ):
        return "ratios"

    if re.search(r"\bunit rate\b|\bper\b|\bper one\b|\bper hour\b|\bper item\b", lowered):
        return "unit rates"

    if re.search(r"\bfraction\b|\bfractions\b|\b\d+\s*/\s*\d+\b", lowered):
        return "fractions"

    if re.search(r"\bdecimal\b|\bdecimals\b|\bpercent\b|\bpercentage\b", lowered):
        return "fraction-decimal relationships"

    if re.search(r"\bdivision\b|\bdivide\b|\bdivided\b|\b÷\b|\bhow many groups\b", lowered):
        return "division reasoning"

    return None
def _looks_like_explicit_new_problem_prompt(user_text: str) -> bool:
    text = str(user_text or "").strip()
    lowered = text.lower()

    if not text:
        return False

    # A follow-up question such as "can you explain?" or "can you show it?"
    # should stay attached to the current problem.  Only treat a prompt as a
    # new problem when it carries a math quantity/expression.  This removes the
    # previous broad rule that treated almost every question mark as a new math
    # problem.
    has_math_quantity = bool(
        re.search(r"\d|[=+*/÷]|\d+\s*:\s*\d+", text)
    )

    explicit_starters = (
        "what is",
        "evaluate",
        "solve",
        "find",
        "calculate",
        "simplify",
        "how many",
        "how much",
    )

    if lowered.startswith(explicit_starters) and has_math_quantity:
        return True

    if lowered.startswith("if ") and "?" in lowered and has_math_quantity:
        return True

    return False
def _looks_like_full_math_problem(user_text: str) -> bool:
    text = str(user_text or "").strip()
    lowered = text.lower()

    if len(text) < 8:
        return False

    # Explicit classroom problem verbs.
    problem_markers = (
        "what is",
        "evaluate",
        "solve",
        "find",
        "calculate",
        "simplify",
        "how many",
        "how much",
        "cost",
        "when",
        "if",
    )

    if any(marker in lowered for marker in problem_markers):
        return True

    # Expressions / equations with variables or operators.
    has_math_symbol = bool(
        re.search(r"[+\-*/÷=]", text)
    )

    has_variable = bool(
        re.search(r"\b[a-zA-Z]\b", text)
    )

    has_number = bool(
        re.search(r"\d", text)
    )

    if has_math_symbol and has_number:
        return True

    if has_variable and has_number and ("=" in text or "+" in text or "-" in text):
        return True

    if text.endswith("?"):
        return True

    return False

def _looks_like_new_student_problem(user_text: str) -> bool:
    """
    Detect whether the student typed a new problem/question.

    This is only for Socratic state tracking. It does not decide the math
    concept, visual type, or curriculum source.
    """

    if _is_control_prompt(user_text):
        return False
    if _looks_like_full_math_problem(user_text):
        return True

    normalized = _normalize_for_problem_tracking(user_text)
    if _infer_concept_from_text(normalized):
        return True
    if _is_bare_division_expression(user_text):
        return True
    if len(normalized) < 8:
        return False

    if "?" in normalized:
        return True

    problem_starters = (
        "what is",
        "how many",
        "how much",
        "why",
        "find",
        "solve",
        "calculate",
        "a car",
        "a student",
        "a recipe",
        "if ",
    )

    return any(starter in normalized for starter in problem_starters)


def _similarity(a: str, b: str) -> float:
    import difflib

    a_norm = _normalize_for_problem_tracking(a)
    b_norm = _normalize_for_problem_tracking(b)

    if not a_norm or not b_norm:
        return 0.0

    return difflib.SequenceMatcher(
        None,
        a_norm,
        b_norm,
    ).ratio()


def _maybe_reset_hint_level_for_new_problem(user_text: str) -> int:
    """
    Return the hint level to use for the current reply.

    New typed problems reset hint_level to 0 so a previous problem does not
    unlock answer-revealing visuals for a new problem.
    """

    current_problem = st.session_state.get(
        "current_problem_text",
        "",
    )

    if _is_visual_only_followup_request(user_text, current_problem):
        return int(st.session_state.get("hint_level", 0))

    if not _looks_like_new_student_problem(user_text):
        return int(st.session_state.get("hint_level", 0))

    if not current_problem:
        st.session_state.current_problem_text = user_text
        st.session_state.hint_level = 0
        st.session_state.problem_solved = False
        return 0
    

    if _similarity(user_text, current_problem) < 0.55:
        st.session_state.current_problem_text = user_text
        st.session_state.hint_level = 0
        st.session_state.problem_solved = False
        return 0
    

    return int(st.session_state.get("hint_level", 0))


def _is_new_problem_turn(user_text: str, previous_problem_text: str) -> bool:
    """Return True only when this turn should start a new problem.

    This prevents a freshly typed problem from being sent to the answer
    evaluator as if it were the student's answer to itself.
    """

    if not _looks_like_new_student_problem(user_text):
        return False

    if not previous_problem_text:
        return True

    if _is_visual_only_followup_request(user_text, previous_problem_text):
        return False

    return _similarity(user_text, previous_problem_text) < 0.55


def _effective_user_text_for_agent(user_text: str) -> str:
    """
    Build the text sent to the tutor / retriever / visual planner.

    If the student is responding to an existing problem, include that problem
    as context so short replies like "3" are not treated as a new standalone
    math problem.
    """

    if _is_bare_division_expression(user_text):
        return _division_expression_as_words(user_text)

    current_problem = st.session_state.get(
        "current_problem_text",
        "",
    )

    if current_problem and (
        _is_control_prompt(user_text)
        or _is_visual_only_followup_request(user_text, current_problem)
    ):
        return (
            "Current math problem:\n"
            f"{current_problem}\n\n"
            "Student request:\n"
            f"{user_text}"
        )

    if current_problem and not _looks_like_new_student_problem(user_text):
        return (
            "Current math problem:\n"
            f"{current_problem}\n\n"
            "Student response:\n"
            f"{user_text}\n\n"
            "Respond to the student in the context of the current problem."
        )

    return user_text

def _latest_visual_for_problem(problem_text: str) -> dict:
    """Return metadata for the newest visual tied to this active problem.

    Free Mode uses only its representation label to avoid a repeated drawing;
    it does not reuse or pass the old image payload to a renderer.
    """
    history = st.session_state.get("chat_history", []) or []
    return latest_visual_for_problem(
        history,
        problem_text,
        _normalize_for_problem_tracking,
    )


def _free_mode_visual_constraints(task: dict | None) -> str:
    """Return math-only facts from an exact curriculum match for Free Mode.

    Visual assets and answer/validation contracts are deliberately excluded.
    """
    if not isinstance(task, dict) or not task:
        return ""
    spec = task.get("task_spec")
    spec = spec if isinstance(spec, dict) else {}
    allowed_spec_keys = (
        "context", "givens", "base_pair", "given_statements",
        "subtasks", "graph_sets", "required_actions", "question", "prompt",
    )
    safe_spec = {
        key: spec[key]
        for key in allowed_spec_keys
        if key in spec and spec[key] not in (None, "", [], {})
    }
    facts = {
        key: task[key]
        for key in ("canonical_title", "task_summary")
        if task.get(key) not in (None, "", [], {})
    }
    if safe_spec:
        facts["task_math_facts"] = safe_spec
    if not facts:
        return ""
    return json.dumps(facts, ensure_ascii=False, default=str)


def _append_user_turn_once(content: str) -> None:
    history = st.session_state.setdefault("chat_history", [])
    turn_id = (st.session_state.get("_reply_turn") or {}).get("id")
    if turn_id:
        if any(m.get("role") == "user" and m.get("_turn_id") == turn_id for m in history):
            return
    elif (history and history[-1].get("role") == "user"
          and history[-1].get("content") == content):
        return
    message = {"role": "user", "content": content}
    if turn_id:
        message["_turn_id"] = turn_id
    history.append(message)


def _teaching_approach_history(
    max_chars_per_group: int = 1200,
    *,
    new_problem_turn: bool = False,
) -> dict:
    """Separate same-problem and cross-problem abstract Tutor strategies."""
    history = st.session_state.get("chat_history", []) or []
    active_problem_boundary = -1
    for index, message in enumerate(history):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        if (
            message.get("turn_type") == "new_problem"
            or message.get("voice_kind") == "problem"
        ):
            active_problem_boundary = index

    grouped = {
        "same_problem_approaches": [],
        "previous_problem_approaches": [],
        "same_problem_tutor_replies": [],
        "previous_problem_replies_without_approach": [],
    }
    seen = {key: set() for key in grouped}
    used_chars = {key: 0 for key in grouped}

    def _append_reply(group: str, field: str, value: str) -> None:
        reply = " ".join(str(value or "").split())
        key = _normalize_for_problem_tracking(reply)
        if not reply or not key or key in seen[group]:
            return
        remaining = max_chars_per_group - used_chars[group]
        if remaining <= 0:
            return
        reply = reply[:remaining]
        grouped[field].append(reply)
        seen[group].add(key)
        used_chars[group] += len(reply)

    # The current user turn is routed before its turn_type is written back to
    # chat_history. When it is a new problem, the replies after the previous
    # problem boundary therefore still need to be treated as prior-problem
    # history for this Tutor call.
    for index, message in reversed(list(enumerate(history))):
        if not isinstance(message, dict) or message.get("role") != "assistant":
            continue
        group = "previous_problem_approaches" if new_problem_turn else (
            "same_problem_approaches"
            if index > active_problem_boundary
            else "previous_problem_approaches"
        )
        reply = str(message.get("content") or "").strip()
        approach = " ".join(
            str(message.get("teaching_approach_used") or "").split()
        )
        if group == "same_problem_approaches":
            if not grouped.get("previous_formula"):
                # Old messages only have the display equation; resolve it against
                # the local catalog just like a stored ID on the next Tutor call.
                equations = re.findall(r"(?m)^\$\$\n([^\n]+)\n\$\$$", reply)
                if equations:
                    grouped["previous_formula"] = message.get("formula_reference_id") or equations[0]
            _append_reply(
                "same_problem_tutor_replies",
                "same_problem_tutor_replies",
                reply,
            )
            # The full same-problem replies below carry their methods; do not
            # send a second, duplicate summary for the same text.
            continue
        elif not approach:
            # Older turns may predate the abstract summary field. Pass their
            # Tutor wording only as a fallback so Tutor can infer the method.
            _append_reply(
                "previous_problem_replies_without_approach",
                "previous_problem_replies_without_approach",
                reply,
            )
        if not approach:
            continue
        key = _normalize_for_problem_tracking(approach)
        if not key or key in seen[group]:
            continue

        remaining = max_chars_per_group - used_chars[group]
        if remaining <= 0:
            continue
        approach = approach[:remaining]
        grouped[group].append(approach)
        seen[group].add(key)
        used_chars[group] += len(approach)

    return grouped


def _current_problem_tutor_history(history: list[dict]) -> list[dict]:
    """Keep only conversation turns after the active problem boundary."""
    active_problem_boundary = -1
    for index, message in enumerate(history):
        if not isinstance(message, dict) or message.get("role") != "user":
            continue
        if (
            message.get("turn_type") == "new_problem"
            or message.get("voice_kind") == "problem"
        ):
            active_problem_boundary = index

    if active_problem_boundary < 0:
        return list(history)
    return list(history[active_problem_boundary + 1:])


def _is_hint_or_next_step_request(user_text: str) -> bool:
    normalized = _normalize_for_problem_tracking(user_text)
    return normalized in {
        "give me one hint, but do not give the final answer.",
    }


def _looks_like_answer_attempt_turn(user_text: str) -> bool:
    text = str(user_text or "").strip()
    lowered = text.lower()

    if not text:
        return False

    if _is_control_prompt(text):
        return False

    help_markers = (
        "hint",
        "help",
        "explain",
        "why",
        "i don't understand",
        "i dont understand",
        "not sure",
        "show me",
        "next step",
        "similar problem",
    )

    if any(marker in lowered for marker in help_markers):
        return False

    # Plain numeric answers: 23, =23, 4, 4.0, -2
    if re.fullmatch(r"=?\s*-?\d+(?:\.\d+)?\s*", text):
        return True

    # Numeric answers with units: 23 dollars, 4 groups, 5 notebooks
    if re.fullmatch(
        r"=?\s*-?\d+(?:\.\d+)?\s*[a-zA-Z ]{0,24}",
        text,
    ):
        return True

    # Fraction answers: 1/2, =3/4, 1 1/6
    if re.fullmatch(
        r"=?\s*(?:\d+\s+)?\d+\s*/\s*\d+\s*",
        text,
    ):
        return True

    # Algebraic answers: x=5, a = 5, 5x, 23a
    if re.fullmatch(
        r"[a-zA-Z]\s*=\s*-?\d+(?:\.\d+)?",
        text,
    ):
        return True

    if re.fullmatch(
        r"-?\d+(?:\.\d+)?\s*[a-zA-Z]",
        text,
    ):
        return True

    answer_starters = (
        "the answer is",
        "answer is",
        "it is",
        "it's",
        "i think",
        "i got",
        "my answer is",
    )

    if any(lowered.startswith(starter) for starter in answer_starters):
        return True

    # Short expression answer, such as 4*5+3 or 4×5+3=23.
    if len(text) <= 60 and any(ch.isdigit() for ch in text):
        if any(op in text for op in ["=", "+", "-", "*", "×", "÷"]):
            return True

    return False


def _looks_like_correct_confirmation(text: str) -> bool:
    normalized = str(text or "").lower()

    negative_markers = (
        "not correct",
        "isn't correct",
        "incorrect",
        "not quite",
        "try again",
        "too small",
        "too large",
        "too many",
        "too few",
    )

    if any(marker in normalized for marker in negative_markers):
        return False

    correct_markers = (
        "your answer is correct",
        "that is correct",
        "that's correct",
        "which is correct",
        "is correct.",
        "correct!",
        "exactly right",
        "that's exactly right",
        "that’s exactly right",
        "you found that",
        "nice work",
        "great job",
        "you got it",
        "well done",
    )

    return any(marker in normalized for marker in correct_markers)


def _has_explicit_correct_acknowledgement(text: str) -> bool:
    """Return True when the student-facing reply already says the answer is correct."""
    normalized = " ".join(str(text or "").casefold().split())
    markers = (
        "your answer is correct", "that is correct", "that's correct", "that’s correct",
        "correct!", "exactly right", "you got it", "nice work", "great job", "well done",
        "答对了", "答案正确", "完全正确", "没错", "做对了",
        "es correcto", "es correcta", "respuesta correcta", "muy bien", "bien hecho",
    )
    return any(marker in normalized for marker in markers)


def _correct_answer_next_step_copy(
    language: str,
    *,
    course_mode: bool,
    had_support: bool,
) -> tuple[str, str]:
    """Terminal correct-answer copy. Continuing is always student-selected."""
    mode = str(language or "English").strip()

    if mode == "Chinese":
        return (
            "✅ 答对了！",
            "这一题已经完成。你可以选择“加深理解”，或者做一道“相似题”。",
        )

    if mode == "Spanish":
        return (
            "✅ ¡Correcto!",
            "Este problema ya está completo. Puedes elegir profundizar la comprensión o intentar un problema parecido.",
        )

    if mode == "English/Chinese":
        return (
            "✅ Correct! / 答对了！",
            "This problem is complete. Choose Deepen Understanding or Similar Problem below. / 这一题已经完成，请在下面选择“加深理解”或“相似题”。",
        )

    if mode == "English/Spanish":
        return (
            "✅ Correct! / ¡Correcto!",
            "This problem is complete. Choose Deepen Understanding or Similar Problem below. / Este problema ya está completo; elige profundizar o intentar uno parecido.",
        )

    return (
        "✅ Correct!",
        "This problem is complete. Choose Deepen Understanding or Similar Problem below.",
    )


def _polish_correct_answer_feedback(
    answer: str,
    *,
    language: str,
    course_mode: bool,
    had_support: bool,
) -> str:
    """Stop the current problem cleanly after correctness is established.

    Correctness has already been determined by the approved validator or the
    routed evaluator. Do not retain an automatically generated Socratic
    follow-up here; the learner chooses whether to deepen or practice again.
    """
    lead, follow = _correct_answer_next_step_copy(
        language,
        course_mode=course_mode,
        had_support=had_support,
    )
    if language in {"English/Spanish", "English/Chinese"}:
        second = "Español" if language == "English/Spanish" else "中文"
        en_lead, other_lead = lead.split(" / ", 1)
        en_follow, other_follow = follow.split(" / ", 1)
        return f"English: {en_lead}\n\n{en_follow}\n\n{second}: {other_lead}\n\n{other_follow}"
    return f"{lead}\n\n{follow}"



def _solved_problem_followup(language: str, *, course_mode: bool) -> str:
    _, follow = _correct_answer_next_step_copy(
        language,
        course_mode=course_mode,
        had_support=False,
    )
    return follow


def _structured_runtime_diagnosis(
    source_task: dict,
    response_payload: dict,
    retrieval: dict,
) -> dict:
    """Expose structured evidence already produced by the approved runtime."""
    state = (
        response_payload.get("learning_state")
        if isinstance(response_payload.get("learning_state"), dict)
        else response_payload.get("curriculum_learning_state")
        if isinstance(response_payload.get("curriculum_learning_state"), dict)
        else retrieval.get("learning_state")
        if isinstance(retrieval.get("learning_state"), dict)
        else retrieval.get("curriculum_learning_state")
        if isinstance(retrieval.get("curriculum_learning_state"), dict)
        else {}
    )

    possible_id = str(
        state.get("possible_misconception_id")
        or response_payload.get("possible_misconception_id")
        or ""
    ).strip()
    confirmed_id = str(
        state.get("confirmed_misconception_id")
        or response_payload.get("confirmed_misconception_id")
        or ""
    ).strip()

    evidence_state = str(
        state.get("math_performance")
        or state.get("evidence_state")
        or response_payload.get("answer_status")
        or "collecting_evidence"
    ).replace("_", " ").strip()

    return {
        "gap_summary": response_payload.get("gap_summary", {}),
        "diagnosis_source": "approved_runtime",
        "target_skill": str(source_task.get("micro_skill_id") or "").strip(),
        "evidence_state": evidence_state,
        "answer_status": str(response_payload.get("answer_status") or "").strip(),
        "learning_outcome": str(response_payload.get("learning_outcome") or "").strip(),
        "possible_misconception_id": possible_id,
        "confirmed_misconception_id": confirmed_id,
        "evidence": [
            item
            for item in [
                f"Answer status: {response_payload.get('answer_status')}"
                if response_payload.get("answer_status") else "",
                f"Learning outcome: {response_payload.get('learning_outcome')}"
                if response_payload.get("learning_outcome") else "",
                (
                    f"Support used: {int(state.get('support_used_count') or 0)} "
                    "time(s)"
                    if state.get("support_used_count") is not None
                    else ""
                ),
                (
                    "Independent correct attempts: "
                    f"{int(state.get('independent_correct_count') or 0)}"
                    if state.get("independent_correct_count") is not None
                    else ""
                ),
                (
                    "Supported correct attempts: "
                    f"{int(state.get('supported_correct_count') or 0)}"
                    if state.get("supported_correct_count") is not None
                    else ""
                ),
                (
                    f"Incorrect attempts: {int(state.get('incorrect_count') or 0)}"
                    if state.get("incorrect_count") is not None
                    else ""
                ),
            ]
            if item
        ],
        "readiness": str(state.get("readiness") or "").strip(),
        "support_used_count": int(state.get("support_used_count") or 0),
        "independent_correct_count": int(
            state.get("independent_correct_count") or 0
        ),
        "supported_correct_count": int(
            state.get("supported_correct_count") or 0
        ),
        "incorrect_count": int(state.get("incorrect_count") or 0),
        "evidence_events": [
            dict(item)
            for item in (state.get("evidence_events") or [])[-8:]
            if isinstance(item, dict)
        ],
    }


def _fast_signals_from_turn(
    user_text: str,
    response_payload: dict,
    retrieval: dict,
    current_hint_level: int,
    *,
    is_answer_attempt_turn: bool = False,
    counted_as_support_request: bool = False,
) -> dict:
    """
    Lightweight per-turn signals for fast demo performance.

    Full signal extraction can still run when the session is ended.
    """
    previous = st.session_state.get("signals", {}) or {}

    text_for_concept = " ".join([
    str(st.session_state.get("current_problem_text", "")),
    str(user_text or ""),
    str(response_payload.get("answer", "")),
    str(retrieval.get("context", "")),
    ])

    detected_concept = _infer_concept_from_text(text_for_concept)

    concept = (
        response_payload.get("concept")
        or retrieval.get("concept")
        or retrieval.get("detected_concept")
        or detected_concept
        or st.session_state.get("current_topic")
        or "New math topic"
    )

    if _is_bare_division_expression(
        st.session_state.get("current_problem_text", "") or user_text
    ):
        concept = "dividing whole numbers by whole numbers"

    support_count = int(st.session_state.get("support_request_count", 0))

    if len(st.session_state.get("chat_history", [])) >= 4:
        engagement = "Moderate"
    else:
        engagement = previous.get("engagement", "Low")

    next_support = (
        response_payload.get("next_support")
        or previous.get("next_support")
        or "Use the tutor's latest question as the next support step."
    )   

    active_task = _active_source_task()
    runtime_state = (
        response_payload.get("learning_state")
        if isinstance(response_payload.get("learning_state"), dict)
        else {}
    )
    structured_misconception = str(
        runtime_state.get("confirmed_misconception_id")
        or runtime_state.get("possible_misconception_id")
        or response_payload.get("confirmed_misconception_id")
        or response_payload.get("possible_misconception_id")
        or ""
    ).strip()

    result = {
        "concept": concept,
        "misconception": structured_misconception or (
            previous.get("misconception") if not active_task else "—"
        ) or "—",
        "hints_used": f"{support_count} student help request(s)",
        "engagement": engagement,
        "next_support": next_support,
    }

    random_bridge = dict(
        st.session_state.get("random_curriculum_bridge", {}) or {}
    )

    # Persist the structured curriculum identity that already exists in the
    # runtime.  Teacher / Parent views must not have to infer a micro-skill ID
    # from diagnosis prose.
    #
    # This adds NO new curriculum match, LLM call, database schema, or STAAR
    # record.  It simply carries the existing approved ID into current_signals.
    structured_micro_skill_id = ""
    curriculum_match_type = ""

    if isinstance(active_task, dict):
        structured_micro_skill_id = str(
            active_task.get("micro_skill_id") or ""
        ).strip()
        curriculum_match_type = "course_task"

    elif (
        random_bridge.get("matched")
        and str(random_bridge.get("micro_skill_id") or "").strip()
    ):
        structured_micro_skill_id = str(
            random_bridge.get("micro_skill_id") or ""
        ).strip()
        curriculum_match_type = str(
            random_bridge.get("match_type") or ""
        ).strip()

    if structured_micro_skill_id:
        result["micro_skill_id"] = structured_micro_skill_id
        result["target_micro_skill_id"] = structured_micro_skill_id
        result["curriculum_match_type"] = curriculum_match_type
    random_exact_task = bool(
        not active_task
        and random_bridge.get("matched")
        and random_bridge.get("match_type") == "exact_task"
        and isinstance(random_bridge.get("task"), dict)
        and random_bridge.get("task")
    )

    if isinstance(active_task, dict):
        result["skill_diagnosis"] = _structured_runtime_diagnosis(
            active_task,
            response_payload,
            retrieval,
        )

    elif random_exact_task:
        # Random Mode exact-task already has:
        # - an approved source task / micro-skill,
        # - exact-task validator output when the learner submits an attempt,
        # - curriculum_learning_state updated every turn, including repeated
        #   support requests such as hint / visual / concept questions.
        #
        # Running generate_skill_diagnosis() here asks a second LLM to
        # reinterpret the same evidence. Reuse the existing structured state
        # instead; diagnosis still updates every turn because the bridge state
        # is updated every turn.
        result["skill_diagnosis"] = _structured_runtime_diagnosis(
            dict(random_bridge.get("task") or {}),
            response_payload,
            retrieval,
        )
        result["skill_diagnosis"]["runtime_mode"] = "random_exact_task"
        print(
            "[FAST_SIGNALS] Random exact_task: reused approved bridge "
            "diagnosis; skipped duplicate Diagnostic LLM.",
            flush=True,
        )

    else:
        # A new question alone is not diagnostic evidence. Keep the previous
        # diagnosis until the learner answers or makes a real support request.
        if is_answer_attempt_turn or counted_as_support_request:
            try:
                student_id = st.session_state.get("active_student_id", "alex")
                student_record = load_student(student_id)
                result["skill_diagnosis"] = generate_skill_diagnosis(
                    chat_history=st.session_state.get("chat_history", []),
                    current_problem=st.session_state.get("current_problem_text", "") or user_text,
                    curriculum_context=str(retrieval.get("context", "") or ""),
                    signals=result,
                    prior_signals_history=student_record.get("signals_history", []),
                    context_profile=get_context_profile(student_record),
                    response_language=_get_active_language_preference(
                        student_id, student=student_record
                    ),
                )
                diagnostic_question = str(
                    result["skill_diagnosis"].get("next_diagnostic_question") or ""
                ).strip()
                if diagnostic_question:
                    result["next_support"] = diagnostic_question
            except Exception as exc:
                print("SKILL DIAGNOSIS FAST SIGNAL ERROR:", repr(exc))
        elif isinstance(previous.get("skill_diagnosis"), dict):
            result["skill_diagnosis"] = dict(previous["skill_diagnosis"])

    # Keep the existing diagnosis wording, evidence schema, and mastery logic.
    # Attach only the exact runtime identity so downstream teacher supports
    # (including STAAR) can use the approved micro-skill deterministically.
    if structured_micro_skill_id:
        diagnosis_payload = result.get("skill_diagnosis")
        if isinstance(diagnosis_payload, dict):
            diagnosis_payload.setdefault(
                "micro_skill_id",
                structured_micro_skill_id,
            )
            diagnosis_payload.setdefault(
                "target_micro_skill_id",
                structured_micro_skill_id,
            )
            diagnosis_payload.setdefault(
                "curriculum_match_type",
                curriculum_match_type,
            )

    return result



def _svg_label_layout_script() -> str:
    """Measured, bounded label-only repair inside the existing SVG iframe.

    SVG text metrics are known here, after fonts load. Do not estimate them in
    Python, move mathematical geometry, hide a figure, or request a new SVG.
    """
    return r'''<script>
(() => {
  function placeLabels() {
    const svg = document.querySelector('svg[data-mathbridge-diagram], body > svg');
    if (!svg || !svg.viewBox.baseVal.width) return;
    const view = svg.viewBox.baseVal, inverse = svg.getCTM().inverse();
    const matrix = el => inverse.multiply(el.getCTM());
    const point = (m,x,y) => ({x:m.a*x+m.c*y+m.e,y:m.b*x+m.d*y+m.f});
    const box = el => {
      const b=el.getBBox(),m=matrix(el);
      const p=[point(m,b.x,b.y),point(m,b.x+b.width,b.y),point(m,b.x,b.y+b.height),point(m,b.x+b.width,b.y+b.height)];
      const x=Math.min(...p.map(v=>v.x)),y=Math.min(...p.map(v=>v.y));
      return {x,y,w:Math.max(...p.map(v=>v.x))-x,h:Math.max(...p.map(v=>v.y))-y};
    };
    const overlaps=(a,b,g=2)=>a.x<b.x+b.w+g&&b.x<a.x+a.w+g&&a.y<b.y+b.h+g&&b.y<a.y+a.h+g;
    const inside=b=>b.x>=view.x+2&&b.y>=view.y+2&&b.x+b.w<=view.x+view.width-2&&b.y+b.h<=view.y+view.height-2;
    // Exact line/box clipping, not overlap with a filled shape's bounding box.
    const crosses=(b,p,q)=>{
      let lo=0,hi=1,dx=q.x-p.x,dy=q.y-p.y;
      const a=[-dx,dx,-dy,dy],z=[p.x-b.x,b.x+b.w-p.x,p.y-b.y,b.y+b.h-p.y];
      for(let i=0;i<4;i++) {
        if(Math.abs(a[i])<1e-9){if(z[i]<0)return false;continue;}
        const t=z[i]/a[i];if(a[i]<0)lo=Math.max(lo,t);else hi=Math.min(hi,t);
        if(lo>hi)return false;
      }return true;
    };
    const texts=[...svg.querySelectorAll('text')];
    if(texts.length>80)return;
    const labels=texts.map(el=>({el,b:box(el)}));
    // Find aligned strips made of adjacent equal cells. Exclude captions,
    // colour keys and labels inside cells from row-label placement.
    const strips = [];
    if (svg.hasAttribute('data-mathbridge-fraction-comparison')) {
      const rows = [];
      for (const el of svg.querySelectorAll('rect')) {
        const m=matrix(el), style=getComputedStyle(el);
        if (Math.abs(m.b)+Math.abs(m.c)>1e-6 || style.display==='none' || style.visibility==='hidden') continue;
        const b=box(el);
        if (!(b.w>0 && b.h>0) || b.w>=view.width) continue;
        let row=rows.find(r=>Math.abs(r.y-b.y)<.5 && Math.abs(r.h-b.h)<.5 && Math.abs(r.w-b.w)<.5);
        if (!row) { row={...b,cells:[]}; rows.push(row); }
        row.cells.push(b);
      }
      const runs=[];
      for (const row of rows) {
        let run;
        for (const cell of row.cells.sort((a,b)=>a.x-b.x)) {
          if (!run || Math.abs(run.x+run.w-cell.x)>1) {
            run={...cell,count:1}; runs.push(run);
          } else { run.w=cell.x+cell.w-run.x; run.count++; }
        }
      }
      for (const r of runs) if (r.count>1 && runs.some(o=>o!==r && o.count===r.count
          && Math.abs(o.x-r.x)<1 && Math.abs(o.w-r.w)<1 && Math.abs(o.y-r.y)>=r.h-1)) strips.push(r);
    }
    // Only explicitly owned counting circles are obstacles for this repair.
    // Coordinate points, fraction sectors and decorative circles are excluded.
    const circles=[];
    for(const el of svg.querySelectorAll('g[data-mathbridge-counted-circles="true"] > circle')) {
      const m=matrix(el),b=box(el),style=getComputedStyle(el);
      if(Math.abs(m.b)>1e-6||Math.abs(m.c)>1e-6||style.display==='none'||style.visibility==='hidden')continue;
      const stroke=style.stroke==='none'?0:parseFloat(style.strokeWidth)||0;
      const rx=b.w/2+stroke*Math.abs(m.a)/2+2,ry=b.h/2+stroke*Math.abs(m.d)/2+2;
      if(rx>0&&ry>0)circles.push({x:b.x+b.w/2,y:b.y+b.h/2,rx,ry});
    }
    const hitsCircle=(b,c)=>((c.x-Math.max(b.x,Math.min(c.x,b.x+b.w)))/c.rx)**2+
      ((c.y-Math.max(b.y,Math.min(c.y,b.y+b.h)))/c.ry)**2<1;
    const edges=[];
    for(const el of svg.querySelectorAll('polygon,polyline,line')) {
      if(getComputedStyle(el).stroke==='none')continue;
      const m=matrix(el);
      if(el.tagName==='line') {
        const p=point(m,el.x1.baseVal.value,el.y1.baseVal.value),q=point(m,el.x2.baseVal.value,el.y2.baseVal.value);
        // Axes/grid lines pass under labels intentionally. Never shift their
        // tick values to escape a coordinate grid.
        if(Math.abs(p.x-q.x)>1e-6&&Math.abs(p.y-q.y)>1e-6)edges.push([p,q]);
      }else{
        const pts=Array.from({length:el.points.numberOfItems},(_,i)=>{const p=el.points.getItem(i);return point(m,p.x,p.y);});
        for(let i=1;i<pts.length;i++)edges.push([pts[i-1],pts[i]]);
        if(el.tagName==='polygon'&&pts.length)edges.push([pts[pts.length-1],pts[0]]);
      }
    }
    if(edges.length>240)return;
    for(const label of labels) {
      const {el,b}=label,text=(el.textContent||'').trim();
      if(text.length<2||/^[\s\d.+\-−/:%(),]+$/.test(text)||el.dataset.layout==='fixed'||el.dataset.localLabelShift)continue;
      const midY=b.y+b.h/2, midX=b.x+b.w/2;
      const row=strips.find(r=>midY>=r.y && midY<=r.y+r.h && (midX<r.x || midX>r.x+r.w));
      const gap=Math.max(3,b.h*.24);
      const fitsRow=c=>!row || (c.x>=view.x+gap && c.x+c.w<=view.x+view.width-gap
        && !strips.some(r=>overlaps(c,r,gap)));
      const clear=c=>inside(c)&&fitsRow(c)&&!labels.some(other=>other!==label&&overlaps(c,other.b))&&!edges.some(([p,q])=>crosses(c,p,q))&&!circles.some(ball=>hitsCircle(c,ball));
      if(clear(b))continue;
      const font=parseFloat(getComputedStyle(el).fontSize),m=matrix(el);
      const step=font*Math.max(Math.hypot(m.a,m.b),Math.hypot(m.c,m.d));
      if(!Number.isFinite(step)||step<=0)continue;
      const limit=2*step,offsets=[0,-step/2,step/2,-step,step,-limit,limit];
      const candidates=[];
      for(const dx of offsets)for(const dy of offsets)candidates.push({x:b.x+dx,y:b.y+dy,w:b.w,h:b.h});
      for(const c of circles)if(hitsCircle(b,c)) {
        candidates.push({x:c.x-c.rx-b.w,y:b.y,w:b.w,h:b.h},{x:c.x+c.rx,y:b.y,w:b.w,h:b.h},
          {x:b.x,y:c.y-c.ry-b.h,w:b.w,h:b.h},{x:b.x,y:c.y+c.ry,w:b.w,h:b.h});
      }
      for(const other of labels)if(other!==label&&overlaps(b,other.b)) {
        const o=other.b;
        candidates.push({x:b.x,y:o.y-b.h-3,w:b.w,h:b.h},{x:b.x,y:o.y+o.h+3,w:b.w,h:b.h},
          {x:o.x-b.w-3,y:b.y,w:b.w,h:b.h},{x:o.x+o.w+3,y:b.y,w:b.w,h:b.h});
      }
      if(row) {
        const clipX=x=>Math.max(view.x+gap,Math.min(x,view.x+view.width-gap-b.w));
        const sides=[row.x-gap-b.w,row.x+row.w+gap];
        // Keep a label on its own row if either margin has space. When
        // both are narrow, align it immediately above/below the same strip.
        const aligned=sides.map(x=>({...b,x})).sort((a,c)=>Math.abs(a.x-b.x)-Math.abs(c.x-b.x));
        const nearX=clipX(b.x);
        const adjacent=[row.y-gap-b.h,row.y+row.h+gap]
          .flatMap(y=>[nearX,clipX(row.x),clipX(row.x+row.w-b.w)].map(x=>({...b,x,y})));
        candidates.push(...aligned,...adjacent);
      }
      candidates.sort((a,c)=>Math.hypot(a.x-b.x,a.y-b.y)-Math.hypot(c.x-b.x,c.y-b.y));
      const dest=candidates.find(c=>(row || Math.hypot(c.x-b.x,c.y-b.y)<=limit)&&clear(c));
      if(!dest)continue; // No safe nearby position: preserve the original label.
      const pm=matrix(el.parentNode).inverse(),dx=dest.x-b.x,dy=dest.y-b.y;
      const tx=pm.a*dx+pm.c*dy,ty=pm.b*dx+pm.d*dy;
      el.setAttribute('transform',`translate(${tx} ${ty}) ${(el.getAttribute('transform')||'')}`.trim());
      el.dataset.localLabelShift=JSON.stringify({dx,dy});label.b=dest;
    }
  }
  const ready=document.fonts ? document.fonts.ready : Promise.resolve();
  ready.then(()=>{try{placeLabels();}catch(e){/* Preserve the original on unsupported SVG. */}});
})();
</script>'''


def _render_svg(svg: str, height: int = 360, representation_type: str = "", representation_hint: str = "", raster_reading: bool = False) -> None:
    try:
        from ai.visuals.visual_planner import record_svg_stages
        record_svg_stages({"render_input": svg}, iframe_height=height)
    except Exception:
        pass
    if raster_reading:
        svg = svg.replace("<svg", '<svg data-mathbridge-raster-reading="true"', 1)
    # An existing semantic field selects this display-only adaptation. No new
    # model call and no inference from a particular pair of fractions.
    if any(str(value or "").strip().lower().startswith("fraction_")
           for value in (representation_type, representation_hint)):
        svg = svg.replace("<svg", '<svg data-mathbridge-fraction-comparison="true"', 1)
    # Keep the whole diagram available; the reading view scales the same SVG
    # uniformly inside a two-axis scroll region, without editing its contents.
    document = (
        '<style>html,body{margin:0;width:100%;height:100%;overflow:hidden;background:transparent}'
        'body{box-sizing:border-box;padding:8px}'
        '[data-mathbridge-overview]{box-sizing:border-box;max-width:100%;min-width:0}'
        '[data-mathbridge-overview][data-raster-original]{background:white;border:1px solid #d5e0e8; border-radius:12px;padding:10px}'
        'body>svg,[data-mathbridge-overview]>svg{display:block;margin-inline:auto;'
        'width:100% !important;height:100% !important;max-width:100%}'
        '[data-mathbridge-controls]{display:flex;flex-wrap:wrap;gap:8px;padding:4px 0 8px;'
        'font-family:system-ui,sans-serif}'
        '[data-mathbridge-controls][hidden],[data-mathbridge-help][hidden]{display:none}'
        '[data-mathbridge-controls] button{font:inherit;font-size:16px;line-height:1.3;'
        'min-height:44px;padding:8px 12px;border:1px solid #8995a3;border-radius:8px;'
        'background:white;color:#243746;cursor:pointer}'
        '[data-mathbridge-controls] button[aria-pressed="true"]{background:#edf2f6;'
        'border-color:#243746}'
        '[data-mathbridge-controls] button:focus-visible,[data-mathbridge-viewport]:focus-visible'
        '{outline:2px solid #245d8a;outline-offset:-2px}'
        '[data-mathbridge-viewport]{width:100%;overflow:auto;box-sizing:border-box}'
        '[data-mathbridge-viewport]::-webkit-scrollbar{width:10px;height:10px}'
        '[data-mathbridge-viewport]::-webkit-scrollbar-track{background:#edf2f6}'
        '[data-mathbridge-viewport]::-webkit-scrollbar-thumb{background:#8496a7;border-radius:5px}'
        '[data-mathbridge-viewport][hidden]{display:none}'
        '[data-mathbridge-viewport]>img{display:block;max-width:none}'
        '[data-mathbridge-help]{font:14px/1.4 system-ui,sans-serif;color:#465565;margin:8px 0 4px}'
        '</style>' + svg + r'''<script>
(() => {
    const svg = document.querySelector('body > svg');
    if (!svg) return;
    let view = svg.viewBox.baseVal;
    if (!(view.width > 0 && view.height > 0)) {
        // Percentage or absent dimensions do not define drawing coordinates.
        if (!svg.hasAttribute('width') || !svg.hasAttribute('height') ||
            svg.width.baseVal.unitType === 2 || svg.height.baseVal.unitType === 2) return;
        const width = svg.width.baseVal.value, height = svg.height.baseVal.value;
        if (!(width > 0 && height > 0)) return;
        svg.setAttribute('viewBox', `0 0 ${width} ${height}`);
        view = svg.viewBox.baseVal;
    }
    view = {x:view.x, y:view.y, width:view.width, height:view.height};
    svg.dataset.mathbridgeDiagram = '';
    svg.setAttribute('preserveAspectRatio', 'xMidYMid meet');
    // Presentation only: remove a full white canvas, never white shapes or
    // the pixels of an authored image. The stored/reference SVG is unchanged.
    svg.style.background = 'transparent';
    const hasRaster = Boolean(svg.querySelector('image'));
    if (!hasRaster) {
        for (const rect of Array.from(svg.children).filter(el => el.localName === 'rect')) {
            const coordinate = (length, extent) => length.baseVal.unitType === 2
                ? length.baseVal.valueInSpecifiedUnits * extent / 100 : length.baseVal.value;
            const x=coordinate(rect.x,view.width), y=coordinate(rect.y,view.height);
            const w=coordinate(rect.width,view.width), h=coordinate(rect.height,view.height);
            if (Math.abs(x-view.x)<0.5 && Math.abs(y-view.y)<0.5 &&
                w>=view.width-0.5 && h>=view.height-0.5 &&
                getComputedStyle(rect).fill === 'rgb(255, 255, 255)') {
                rect.style.fill='transparent';
            }
        }
    }
    document.documentElement.style.height = 'auto';
    document.body.style.height = 'auto';
    const controls = document.createElement('div');
    controls.dataset.mathbridgeControls = '';
    controls.hidden = true;
    controls.setAttribute('role', 'group');
    controls.setAttribute('aria-label', 'Diagram display');
    const whole = document.createElement('button'), read = document.createElement('button');
    whole.type = read.type = 'button';
    whole.textContent = 'Whole diagram';
    read.textContent = 'Read labels';
    controls.append(whole, read);
    const overview = document.createElement('div');
    overview.dataset.mathbridgeOverview = '';
    if (hasRaster) overview.dataset.rasterOriginal = '';
    const viewport = document.createElement('div');
    viewport.dataset.mathbridgeViewport = '';
    const detail = document.createElement('img');
    detail.alt = 'Enlarged detail of the same math diagram';
    detail.draggable = false;
    viewport.append(detail);
    viewport.setAttribute('role', 'region');
    viewport.setAttribute('aria-label', 'Math diagram');
    const help = document.createElement('p');
    help.dataset.mathbridgeHelp = '';
    help.id = 'mathbridge-diagram-help';
    help.textContent = 'Enlarged detail: scroll to explore. Tap a label in the whole diagram above to move here.';
    help.hidden = true;
    svg.before(controls, overview);
    overview.append(svg);
    overview.after(help, viewport);
    let reading = false, unitFont = Infinity, scheduled = false;
    let fractionState = null;
    const readablePixels = 16;

    // Keep both wholes on one canvas at one scale. Only prose is flowed into
    // HTML; mathematical marks stay attached to their original geometry.
    function fractionBox(el) {
        const b=el.getBBox(), m=svg.getCTM().inverse().multiply(el.getCTM());
        const p=[[b.x,b.y],[b.x+b.width,b.y],[b.x,b.y+b.height],[b.x+b.width,b.y+b.height]]
            .map(([x,y])=>({x:m.a*x+m.c*y+m.e,y:m.b*x+m.d*y+m.f}));
        const x=Math.min(...p.map(p=>p.x)), y=Math.min(...p.map(p=>p.y));
        return {x,y,w:Math.max(...p.map(p=>p.x))-x,h:Math.max(...p.map(p=>p.y))-y};
    }
    function fractionUnion(boxes) {
        const x=Math.min(...boxes.map(b=>b.x)), y=Math.min(...boxes.map(b=>b.y));
        return {x,y,w:Math.max(...boxes.map(b=>b.x+b.w))-x,h:Math.max(...boxes.map(b=>b.y+b.h))-y};
    }
    function initFraction() {
        const texts=[...svg.querySelectorAll('text')];
        // Leave unsupported artwork on the existing complete-diagram reader.
        if (texts.length>80 || texts.filter(t=>/^\s*\d+\s*\/\s*\d+\s*$/.test(t.textContent)).length<2) return;
        if(svg.dataset.mathbridgeFractionComparison !== 'true'){
            // Some existing payloads call a fraction number line a coordinate
            // plane. Recognize only a one-dimensional line with fraction labels;
            // keep Cartesian axes on their existing reader.
            const lines=[...svg.querySelectorAll('line')].filter(e=>!e.closest('defs,marker,clipPath,mask'));
            const boxes=lines.map(fractionBox);
            const horizontal=Math.max(0,...boxes.filter(b=>b.h<1e-6).map(b=>b.w));
            const vertical=Math.max(0,...boxes.map(b=>b.h));
            if(!horizontal || vertical>=horizontal/4 || texts.some(t=>/^[xy]$/i.test(t.textContent.trim())))return;
        }
        const shapes=[...svg.querySelectorAll('rect,circle,ellipse,path,line,polygon,polyline,use')]
            .filter(el=>!el.closest('defs,clipPath,mask,marker,symbol') && getComputedStyle(el).display!=='none')
            .filter(el=>{
                if(el.tagName!=='rect')return true;
                const b=fractionBox(el);
                return !(b.x<=view.x && b.y<=view.y && b.x+b.w>=view.x+view.width && b.y+b.h>=view.y+view.height);
            });
        if(!shapes.length || shapes.length>1200)return;
        const ink=fractionUnion(shapes.map(fractionBox));
        const entries=texts.map(el=>({el,style:el.getAttribute('style'),transform:el.getAttribute('transform'),font:parseFloat(getComputedStyle(el).fontSize),box:fractionBox(el)}));
        const flowed=entries.filter(({el,box:b})=>{
            const t=(el.textContent||'').trim();
            if(!/\p{L}/u.test(t))return false;
            // Titles, outside notes and sentence-length prose can wrap without
            // relocating a point, fraction, tick, cell or coloured region.
            return b.y+b.h<=ink.y || b.y>=ink.y+ink.h || t.split(/\s+/).length>=2;
        });
        const before=document.createElement('div'), after=document.createElement('div');
        for(const box of [before,after]){
            box.style.cssText='font:16px/1.45 system-ui,sans-serif;overflow-wrap:anywhere;color:#243746';
            box.hidden=true;
        }
        before.dataset.mathbridgeFractionNotes='title'; after.dataset.mathbridgeFractionNotes='notes';
        for(const entry of flowed){
            const p=document.createElement('p'); p.textContent=entry.el.textContent;
            p.style.margin='6px 0';
            (entry.box.y+entry.box.h<=ink.y?before:after).append(p);
        }
        overview.before(before);overview.after(after);
        fractionState={entries,flowed,shapes,before,after,originalView:svg.getAttribute('viewBox')};
    }
    function restoreFraction() {
        const s=fractionState;
        for(const {el,style,transform} of s.entries){
            if(style===null)el.removeAttribute('style');else el.setAttribute('style',style);
            if(transform===null)el.removeAttribute('transform');else el.setAttribute('transform',transform);
        }
        svg.setAttribute('viewBox',s.originalView);
        delete svg.dataset.mathbridgeFractionFit;
        s.before.hidden=s.after.hidden=true;
    }
    function fitFraction(available) {
        const s=fractionState, live=s.entries.filter(e=>!s.flowed.includes(e));
        try {
            for(const {el} of s.flowed)el.style.display='none';
            const ink=s.shapes.map(fractionBox);
            let b=fractionUnion([...ink,...live.map(e=>fractionBox(e.el))]);
            // Fixed-point fit: fonts affect the envelope; the envelope affects
            // the shared scale. Geometry coordinates are never rewritten.
            for(let i=0;i<12;i++){
                const scale=(available-16)/b.w;
                for(const {el,font} of live){
                    const m=svg.getCTM().inverse().multiply(el.getCTM());
                    const localScale=Math.min(Math.hypot(m.a,m.b),Math.hypot(m.c,m.d));
                    if(!(localScale>0))throw Error('unsupported text transform');
                    el.style.fontSize=Math.max(font,readablePixels/(scale*localScale))+'px';
                }
                const next=fractionUnion([...ink,...live.map(e=>fractionBox(e.el))]);
                if(Math.abs(next.w-b.w)<0.01){b=next;break;}b=next;
            }
            // Move only mathematical labels straddling an ink boundary.
            // Labels deliberately inside a region stay there; shapes never move.
            const gap=4*b.w/(available-16);
            for(const {el} of live){
                const t=fractionBox(el), cx=t.x+t.w/2, cy=t.y+t.h/2;
                const hits=ink.filter(k=>Math.min(t.x+t.w,k.x+k.w)>=Math.max(t.x,k.x) &&
                    Math.min(t.y+t.h,k.y+k.h)>=Math.max(t.y,k.y));
                if(!hits.length)continue;
                const k=fractionUnion(hits), moves=[];
                if(cx<=k.x)moves.push([k.x-gap-t.x-t.w,0]);
                if(cx>=k.x+k.w)moves.push([k.x+k.w+gap-t.x,0]);
                if(cy<=k.y)moves.push([0,k.y-gap-t.y-t.h]);
                if(cy>=k.y+k.h)moves.push([0,k.y+k.h+gap-t.y]);
                if(!moves.length)continue;
                const [dx,dy]=moves.sort((a,b)=>Math.hypot(...a)-Math.hypot(...b))[0];
                const m=svg.getCTM().inverse().multiply(el.parentElement.getCTM()).inverse();
                const tx=m.a*dx+m.c*dy, ty=m.b*dx+m.d*dy;
                el.setAttribute('transform',`translate(${tx} ${ty}) ${el.getAttribute('transform')||''}`);
            }
            b=fractionUnion([...ink,...live.map(e=>fractionBox(e.el))]);
            const pad=8*b.w/(available-16);
            svg.setAttribute('viewBox',`${b.x-pad} ${b.y-pad} ${b.w+pad*2} ${b.h+pad*2}`);
            svg.style.setProperty('width',available+'px','important');
            svg.style.setProperty('height',available*(b.h+pad*2)/(b.w+pad*2)+'px','important');
            svg.dataset.mathbridgeFractionFit='true';
            s.before.hidden=s.after.hidden=false;
            return true;
        }catch(_){restoreFraction();return false;}
    }

    function setSize(width) {
        svg.style.setProperty('width', `${width}px`, 'important');
        svg.style.setProperty('height', `${width * view.height / view.width}px`, 'important');
        svg.style.maxWidth = 'none';
    }
    function syncFrame() {
        const frame = window.frameElement;
        if (!frame) return;
        const height = Math.ceil(document.body.getBoundingClientRect().height) + 2;
        if (height <= 0) return;
        frame.style.width = '100%';
        frame.style.maxWidth = '100%';
        frame.style.display = 'block';
        frame.style.height = `${height}px`;
        frame.setAttribute('height', String(height));
        const container = frame.closest('[data-testid="stElementContainer"], .element-container');
        if (container) {
            container.style.height = `${height}px`;
            container.style.flexBasis = `${height}px`;
        }
    }
    function layout(reset = false, focus = null) {
        const boxStyle = getComputedStyle(overview);
        const available = overview.clientWidth - parseFloat(boxStyle.paddingLeft) - parseFloat(boxStyle.paddingRight);
        if (available <= 0) return;
        const fitWidth = Math.min(available, view.width);
        if (fractionState) {
            restoreFraction();
            if (available < view.width && unitFont * fitWidth / view.width < readablePixels && fitFraction(fitWidth)) {
                controls.hidden = help.hidden = viewport.hidden = true;
                svg.style.cursor = '';
                syncFrame();
                return;
            }
        }
        const rasterFactor = hasRaster && svg.dataset.mathbridgeRasterReading === 'true'
            ? Math.max(1, view.width / fitWidth) : 1;
        const factor = Number.isFinite(unitFont) && unitFont > 0
            ? Math.max(rasterFactor, readablePixels / (unitFont * fitWidth / view.width)) : rasterFactor;
        const cx = (viewport.scrollLeft + viewport.clientWidth / 2) / (viewport.scrollWidth || 1);
        const cy = (viewport.scrollTop + viewport.clientHeight / 2) / (viewport.scrollHeight || 1);
        controls.hidden = !(factor > 1.01 || reading);
        whole.setAttribute('aria-pressed', String(!reading));
        read.setAttribute('aria-pressed', String(reading));
        help.hidden = !reading;
        viewport.hidden = !reading;
        svg.style.cursor = controls.hidden ? '' : 'zoom-in';
        viewport.tabIndex = reading ? 0 : -1;
        if (reading) viewport.setAttribute('aria-describedby', help.id);
        else viewport.removeAttribute('aria-describedby');
        const width = fitWidth * (reading ? factor : 1);
        setSize(fitWidth);
        detail.style.width = `${width}px`;
        detail.style.height = `${width * view.height / view.width}px`;
        // Bound the viewing window, never the SVG. All four edges remain
        // reachable by native touch, keyboard, or scrollbar navigation.
        let screenHeight = window.innerHeight;
        try { screenHeight = window.parent.innerHeight; } catch (_) {}
        const readingHeight = Math.max(120, Math.min(360, screenHeight * 0.45));
        viewport.style.height = reading ? `${Math.min(width * view.height / view.width, readingHeight)}px` : 'auto';
        if (!reading) viewport.scrollTo(0, 0);
        else {
            const center = focus || (reset ? {x:0.5, y:0.5} : {x:cx, y:cy});
            viewport.scrollTo(center.x * viewport.scrollWidth - viewport.clientWidth / 2,
                              center.y * viewport.scrollHeight - viewport.clientHeight / 2);
        }
        syncFrame();
    }
    function measureText() {
        // Measure the smallest visible font in original drawing coordinates.
        // Include tspans and transforms; ignore hidden/non-text decorations.
        const rootScale = svg.getBoundingClientRect().width / view.width;
        let smallest = Infinity;
        for (const el of svg.querySelectorAll('text,tspan')) {
            if (![...el.childNodes].some(n => n.nodeType === 3 && n.textContent.trim())) continue;
            let hidden = false;
            for (let p = el; p && p !== overview; p = p.parentElement) {
                const style = getComputedStyle(p);
                if (style.display === 'none' || style.visibility === 'hidden' ||
                    style.visibility === 'collapse' || Number(style.opacity) === 0) { hidden = true; break; }
            }
            if (hidden) continue;
            try {
                const box = el.getBBox(), m = el.getScreenCTM();
                if (!m || !box.width || !box.height) continue;
                const font = parseFloat(getComputedStyle(el).fontSize);
                const sum = m.a*m.a + m.b*m.b + m.c*m.c + m.d*m.d;
                const det = m.a*m.d - m.b*m.c;
                const scale = Math.sqrt(Math.max(0, (sum - Math.sqrt(Math.max(0, sum*sum - 4*det*det))) / 2));
                const size = font * scale / rootScale;
                if (Number.isFinite(size) && size > 0) smallest = Math.min(smallest, size);
            } catch (_) { /* Keep the whole diagram usable on unsupported text. */ }
        }
        unitFont = smallest;
    }
    function schedule() {
        if (scheduled) return;
        scheduled = true;
        requestAnimationFrame(() => { scheduled = false; layout(); });
    }
    function prepareDetail() {
        // Isolate the SVG in an image document so its IDs/gradients cannot
        // conflict with the overview. Only root display dimensions change.
        const copy = svg.cloneNode(true);
        copy.style.removeProperty('width');
        copy.style.removeProperty('height');
        copy.style.removeProperty('max-width');
        copy.style.removeProperty('cursor');
        copy.setAttribute('width', String(view.width));
        copy.setAttribute('height', String(view.height));
        detail.src = 'data:image/svg+xml;charset=utf-8,' + encodeURIComponent(new XMLSerializer().serializeToString(copy));
    }
    svg.addEventListener('click', event => {
        if (controls.hidden) return;
        const box = svg.getBoundingClientRect();
        reading = true;
        layout(true, {x:(event.clientX-box.left)/box.width, y:(event.clientY-box.top)/box.height});
    });
    whole.addEventListener('click', () => { reading = false; layout(true); });
    read.addEventListener('click', () => { reading = true; layout(true); });
    // Observe available width, not our own height, to avoid resizing loops.
    let lastWidth = 0;
    new ResizeObserver(entries => {
        const width = entries[0].contentRect.width;
        if (Math.abs(width - lastWidth) > 0.5) { lastWidth = width; schedule(); }
    }).observe(document.body);
    window.addEventListener('resize', schedule);
    layout(true);
    const ready = document.fonts ? document.fonts.ready : Promise.resolve();
    ready.then(() => requestAnimationFrame(() => { measureText(); prepareDetail(); initFraction(); layout(true); }));
})();
</script>''' + _svg_label_layout_script()
    )
    components.html(document, height=height, scrolling=False)



def _get_active_language_preference(
    student_id: str | None = None,
    *,
    student: dict | None = None,
) -> str:
    """Return the active language without re-reading student_memory when possible."""
    sid = student_id or st.session_state.get("active_student_id") or "alex"

    try:
        student_record = student if isinstance(student, dict) else load_student(str(sid))
        profile = get_context_profile(student_record)
        learner = profile.get("learner", {}) if isinstance(profile, dict) else {}
        return normalize_language_preference(
            learner.get("language_preference", "English")
        )
    except Exception:
        return "English"

def _looks_like_division_problem_text(text: str) -> bool:
    text = str(text or "").strip().lower()

    if not text:
        return False

    return bool(
        re.search(
            r"\d+(?:\.\d+)?\s*(?:/|÷)\s*\d+(?:\.\d+)?",
            text,
        )
        or re.search(
            r"\d+(?:\.\d+)?\s+divided\s+by\s+\d+(?:\.\d+)?",
            text,
        )
    )


def _first_numeric_fraction(text: str) -> Fraction | None:
    match = re.search(
        r"-?\d+(?:\.\d+)?(?:\s*/\s*-?\d+(?:\.\d+)?)?",
        str(text or "").strip(),
    )
    if not match:
        return None

    token = match.group(0).replace(" ", "")
    try:
        if "/" in token:
            left, right = token.split("/", 1)
            denominator = Fraction(right)
            if denominator == 0:
                return None
            return Fraction(left) / denominator
        return Fraction(token)
    except Exception:
        return None



def _first_ratio_pair(text: str) -> tuple[Fraction, Fraction] | None:
    match = re.search(
        r"(?<!\\d)([-+]?\\d+(?:\\.\\d+)?)\\s*(?::|/|to)\\s*"
        r"([-+]?\\d+(?:\\.\\d+)?)(?!\\d)",
        str(text or ""),
        flags=re.IGNORECASE,
    )
    if not match:
        return None
    try:
        left = Fraction(match.group(1))
        right = Fraction(match.group(2))
    except Exception:
        return None
    if right == 0:
        return None
    return left, right


def _evaluate_pending_scaffold_answer(user_text: str) -> dict:
    """Local scaffold check: zero LLM calls and zero database calls."""
    check = st.session_state.get("pending_scaffold_check")
    if not isinstance(check, dict) or not check:
        return {"handled": False}

    if not _looks_like_answer_attempt_turn(user_text):
        return {"handled": False}

    kind = str(check.get("kind") or "").strip().lower()
    operands = check.get("operands")
    if not isinstance(operands, list) or len(operands) != 2:
        st.session_state.pending_scaffold_check = {}
        return {"handled": False}

    try:
        left = Fraction(str(operands[0]))
        right = Fraction(str(operands[1]))
    except Exception:
        st.session_state.pending_scaffold_check = {}
        return {"handled": False}

    if kind == "ordered_ratio":
        student_pair = _first_ratio_pair(user_text)
        if student_pair is None or right == 0:
            return {"handled": False}

        student_left, student_right = student_pair
        # Preserve requested order while accepting mathematically equivalent
        # ratios such as 10:4 for an expected 5:2.
        correct = (
            student_right != 0
            and student_left * right == student_right * left
        )
        return {
            "handled": True,
            "correct": bool(correct),
            "kind": "ordered_ratio",
            "expected_ratio": f"{float(left):g}:{float(right):g}",
            "student_ratio": f"{float(student_left):g}:{float(student_right):g}",
            "operands": [float(left), float(right)],
            "unit": str(check.get("unit") or "").strip(),
        }

    if kind != "arithmetic":
        st.session_state.pending_scaffold_check = {}
        return {"handled": False}

    operation = str(check.get("operation") or "").strip().lower()
    if operation not in {"add", "subtract", "multiply", "divide"}:
        st.session_state.pending_scaffold_check = {}
        return {"handled": False}

    if operation == "add":
        expected, symbol = left + right, "+"
    elif operation == "subtract":
        expected, symbol = left - right, "-"
    elif operation == "multiply":
        expected, symbol = left * right, "×"
    else:
        if right == 0:
            st.session_state.pending_scaffold_check = {}
            return {"handled": False}
        expected, symbol = left / right, "÷"

    student_value = _first_numeric_fraction(user_text)
    if student_value is None:
        return {"handled": False}

    return {
        "handled": True,
        "correct": student_value == expected,
        "kind": "arithmetic",
        "operation": operation,
        "operands": [float(left), float(right)],
        "expression": f"{float(left):g} {symbol} {float(right):g}",
        "expected_value": float(expected),
        "student_value": float(student_value),
        "unit": str(check.get("unit") or "").strip(),
    }


def _recover_submitted_chat_turn(*, force=False):
    pending = st.session_state.get("_submitted_chat_turn")
    if not isinstance(pending, dict):
        return
    if pending["student_id"] != st.session_state.get("active_student_id", "alex"):
        return
    active = st.session_state.get("_reply_turn") or {}
    if active.get("id") == pending["id"]:
        # Ownership was transferred before an interruption. Existing reply
        # recovery owns this turn; the submission must not be recovered twice.
        st.session_state.pop("_submitted_chat_turn", None)
        return
    if not force and st.session_state.get("student_chat_submission"):
        # The submit trigger is present only on its original run. Let the
        # existing chat_input branch process it once at the bottom of render().
        return
    _preserve_interrupted_reply(pending)
    st.session_state.pop("_submitted_chat_turn", None)


def _capture_chat_submission():
    """Capture the submit event before render/load work; no model calls."""
    text = st.session_state.get("student_chat_submission")
    if not isinstance(text, str) or not text.strip():
        return
    _recover_submitted_chat_turn(force=True)
    _recover_pending_reply()
    st.session_state["_submitted_chat_turn"] = {
        "id": uuid.uuid4().hex,
        "student_id": st.session_state.get("active_student_id", "alex"),
        "user_text": text,
        "history_start": len(st.session_state.get("chat_history", [])),
        "started": time.perf_counter(), "stage": "submitted", "checkpoint": "",
    }


def _reply_turn_stage(stage: str, checkpoint: str | None = None):
    """Local checkpoints only: never retry or call a model from recovery."""
    turn = st.session_state.get("_reply_turn")
    if not isinstance(turn, dict):
        return
    turn["stage"] = stage
    if checkpoint is not None and str(checkpoint).strip():
        turn["checkpoint"] = str(checkpoint)
    print("[CHAT_TURN]", json.dumps({
        "turn_id": turn["id"], "stage": stage,
        "elapsed_seconds": round(time.perf_counter() - turn["started"], 3),
    }), flush=True)


def _attach_free_grade(message, grade, outcome):
    if not isinstance(grade, dict) or not grade:
        return
    question = _split_instruction_for_visual(message["content"])[2]
    if outcome == "help" and not question and grade.get("focus"):
        # Legacy plain-text hints have no section markers.
        question = message["content"]
    message["free_grade_state"] = {**grade, "last_question": question or message["content"]}
    if outcome in {"incomplete", "complete"}:
        message["free_problem_completed"] = outcome == "complete"


def _preserve_interrupted_reply(turn: dict):
    # A normal rerun at the end of a successful turn is not an interruption.
    if turn.get("stage") == "complete":
        return
    history = st.session_state.setdefault("chat_history", [])
    tail = history[turn["history_start"]:]
    if not any(m.get("role") == "user" and (
        m.get("_turn_id") == turn["id"] or
        (not m.get("_turn_id") and m.get("content") == turn["user_text"])
    ) for m in tail):
        history.append({"role": "user", "content": turn["user_text"], "_turn_id": turn["id"]})
    # Final messages may already be committed before signal/memory work fails.
    # Do not append a second text-only copy in that case.
    has_reply = turn.get("committed", False) or any(
        m.get("role") == "assistant"
        and m.get("reason") != "Problem relationship bridge"
        for m in tail
    )
    if not has_reply and turn.get("checkpoint"):
        recovered = {
            "role": "assistant", "content": turn["checkpoint"],
            "needs_visual": False, "visual_type": "none", "visual_data": {},
            "_interrupted_turn_id": turn["id"],
        }
        _attach_free_grade(recovered, turn.get("free_grade_state"), turn.get("free_grade_outcome"))
        history.append(recovered)
    for message in reversed(history[turn["history_start"]:]):
        if "free_problem_completed" in message:
            st.session_state.problem_solved = message["free_problem_completed"]
            break
    st.session_state["_reply_interruption"] = {
        "student_id": turn["student_id"], "turn_id": turn["id"],
        "stage": turn["stage"], "has_reply": bool(has_reply or turn.get("checkpoint")),
    }
    # Save the transcript in the existing in-session student cache, without
    # additional database writes or model calls. Other learning state stays as-is.
    cache = st.session_state.setdefault("student_session_cache", {})
    student_cache = cache.setdefault(turn["student_id"], {})
    student_cache["chat_history"] = [dict(m) for m in history]
    student_cache["problem_solved"] = bool(st.session_state.get("problem_solved"))
    print("[CHAT_TURN_RECOVERED]", json.dumps({
        "turn_id": turn["id"], "stage": turn["stage"],
        "reply_preserved": bool(has_reply or turn.get("checkpoint")),
    }), flush=True)


def _recover_pending_reply():
    """Called on a fresh run, when session-state access is safe again."""
    turn = st.session_state.get("_reply_turn")
    if not isinstance(turn, dict):
        return
    if turn.get("student_id") != st.session_state.get("active_student_id", "alex"):
        return
    if turn.get("stage") != "complete":
        _preserve_interrupted_reply(turn)
    # Clear only after recovery succeeded. If this run is also interrupted,
    # the next run can finish recovery without duplicating transcript entries.
    st.session_state.pop("_reply_turn", None)


def _log_reply_interruption(turn: dict, exc: BaseException):
    # Do not call ANY Streamlit API here, including session_state.get/pop.
    # STOP remains pending and would interrupt that API access a second time.
    if turn.get("stage") != "complete":
        print("[CHAT_TURN_INTERRUPTED]", json.dumps({
            "turn_id": turn["id"], "stage": turn["stage"],
            "exception_type": type(exc).__name__,
            "checkpoint_available": bool(turn.get("checkpoint")),
            "frames": [{"file": f.filename, "line": f.lineno, "function": f.name}
                       for f in traceback.extract_tb(exc.__traceback__)],
        }), flush=True)


def _pending_clarification():
    task = _active_source_task() or {}
    return pending_clarification(st.session_state.get("chat_history", []),
                                 st.session_state.get("current_problem_text", ""),
                                 task.get("source_task_id", ""))


def _reply(user_text: str, student_record: dict | None = None, *, submitted=False, clarification_selection=None):
    _recover_pending_reply()
    turn = {
        "id": uuid.uuid4().hex, "student_id": st.session_state.get("active_student_id", "alex"),
        "user_text": user_text, "history_start": len(st.session_state.get("chat_history", [])),
        "started": time.perf_counter(), "stage": "start", "checkpoint": "",
    }
    pending = st.session_state.get("_submitted_chat_turn") if submitted else None
    if (isinstance(pending, dict)
            and pending["student_id"] == turn["student_id"]
            and pending["user_text"] == user_text):
        turn = pending
    # Transfer before removing the submission, so interruption between the two
    # writes always leaves at least one recoverable copy with the same ID.
    st.session_state["_reply_turn"] = turn
    if pending is turn:
        st.session_state.pop("_submitted_chat_turn", None)
    try:
        st.session_state.pop("_reply_interruption", None)
        _reply_turn_stage("start")
        _run_reply_turn(user_text, student_record=student_record, clarification_selection=clarification_selection)
    except Exception as exc:
        _log_reply_interruption(turn, exc)
        # Ordinary failure: request only a UI rerun, not a model retry.
        # The next render recovers from the already stored turn.
        st.rerun()
    except BaseException as exc:
        _log_reply_interruption(turn, exc)
        raise
    # No finally cleanup: Stop also interrupts session_state.pop(). A normal
    # completion is marked complete and cleared on the next render instead.


def _run_reply_turn(user_text: str, student_record: dict | None = None, *, clarification_selection=None):
    clarification_followup = _pending_clarification()
    chosen_clarification = valid_choice(clarification_followup, clarification_selection)
    if clarification_selection is not None and not chosen_clarification:
        return  # A stale button cannot answer a different question.
    # Show a prominent processing state while the Tutor response is being built.
    # Keep the placeholder so an explicit visual follow-up can reveal Tutor text
    # before a slower visual fallback finishes.
    processing_overlay = _show_center_processing_overlay()

    timings = {}
    total_start = time.perf_counter()

    # render() already loaded the active student for this rerun. Reuse that same
    # record across grade-scope, language, and tutor-context preparation instead
    # of repeatedly querying student_memory during one Free Mode turn.
    turn_student_id = st.session_state.get("active_student_id", "alex")
    turn_student = (
        student_record
        if isinstance(student_record, dict)
        else load_student(turn_student_id)
    )

    _reply_turn_stage("preprocess")
    scaffold_validation = {} if clarification_followup else _evaluate_pending_scaffold_answer(user_text)

    remediation_turn = {} if clarification_followup else _handle_prerequisite_remediation_turn(user_text)
    if remediation_turn.get("handled"):
        st.session_state.session_saved = False
        _append_user_turn_once(user_text)
        answer = str(remediation_turn.get("answer") or "").strip()
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": answer,
            "voice_kind": _voice_kind_for_prerequisite_runtime_response(
                remediation_turn
            ),
            "needs_visual": False,
            "visual_type": "none",
            "visual_data": {},
            "reason": "Prerequisite remediation runtime V1.2",
            "reveals_answer": False,
            "generated_by": "Prerequisite Remediation Runtime V1.2",
            "runtime_directive": dict(
                remediation_turn.get("directive")
                if isinstance(remediation_turn.get("directive"), dict)
                else {}
            ),
        })
        _save_student_session_state(st.session_state.active_student_id)
        _reply_turn_stage("complete")
        st.rerun()
        return

    if _is_similar_problem_request(user_text):
        t0 = time.perf_counter()

        st.session_state.session_saved = False
        _append_user_turn_once(user_text)

        assistant_text = _similar_practice_response()

        # In Course Mode, _similar_practice_response keeps a reviewed task
        # as the mathematical authority and may personalize only its displayed
        # wording. Do not parse that wording back into a free-form problem.
        if not _active_source_task():
            similar_problem_text = _extract_similar_problem_text(
                assistant_text
            )

            if similar_problem_text:
                st.session_state.current_problem_text = similar_problem_text
                st.session_state.problem_solved = False
                st.session_state.hint_level = 0
                # Similar Problem is a fresh Random Mode problem. Match it once
                # now so later answers/hints reuse the same curriculum identity.
                st.session_state.random_curriculum_bridge = (
                    match_free_mode_problem_to_curriculum(similar_problem_text)
                )

        last_message = (
            st.session_state.get("chat_history", [])[-1]
            if st.session_state.get("chat_history")
            else {}
        )
        if not (
            last_message.get("role") == "assistant"
            and last_message.get("content") == assistant_text
        ):
            similar_active_task = _active_source_task()

            if similar_active_task:
                similar_visual_plan = _task_presentation_visual_plan(
                    similar_active_task
                )
            else:
                similar_visual_plan = {
                    "needs_visual": False,
                    "visual_type": "none",
                    "visual_data": {},
                    "reason": "No structured task visual was resolved.",
                    "reveals_answer": False,
                    "generated_by": "",
                }

            st.session_state.chat_history.append({
                "role": "assistant",
                "content": assistant_text,
                "voice_kind": "similar_problem",
                "source_task_id": str(
                    similar_active_task.get("source_task_id") or ""
                ) if isinstance(similar_active_task, dict) else "",
                "visual_problem_text": str(
                    st.session_state.get("current_problem_text") or ""
                ).strip(),
                "needs_visual": bool(
                    similar_visual_plan.get(
                        "needs_visual",
                        False,
                    )
                ),
                "visual_type": similar_visual_plan.get(
                    "visual_type",
                    "none",
                ),
                "visual_data": similar_visual_plan.get(
                    "visual_data",
                    {},
                ),
                "reason": similar_visual_plan.get(
                    "reason",
                    "",
                ),
                "reveals_answer": False,
                "generated_by": similar_visual_plan.get(
                    "generated_by",
                    "",
                ),
                "visual_id": similar_visual_plan.get(
                    "visual_id",
                ),
                "representation_type": similar_visual_plan.get(
                    "representation_type",
                    "none",
                ),
                "source_resolver": similar_visual_plan.get(
                    "source_resolver",
                ),
                "quality_gate": similar_visual_plan.get(
                    "quality_gate",
                    {},
                ),
            })
        student_record_for_context = turn_student
        st.session_state.context_used = summarize_context_used(
            student_record_for_context,
            current_problem=st.session_state.get(
                "current_problem_text",
                "",
            ),
            selected_context="similar practice problem",
        )

        _save_student_session_state(st.session_state.active_student_id)

        timings["similar_problem"] = time.perf_counter() - t0
        timings["total"] = time.perf_counter() - total_start
        timings["unaccounted"] = 0.0

        st.session_state.last_timings = dict(timings)
        print("TIMINGS:", timings)

        _reply_turn_stage("complete")
        st.rerun()
        return

    if (
        st.session_state.get("problem_solved")
        and _is_hint_or_next_step_request(user_text)
    ):
        t0 = time.perf_counter()

        st.session_state.session_saved = False
        _append_user_turn_once(user_text)

        solved_language = _get_active_language_preference(
            turn_student_id,
            student=turn_student,
        )
        assistant_text = _solved_problem_followup(
            solved_language,
            course_mode=bool(st.session_state.get("course_mode", False)),
        )

        st.session_state.chat_history.append({
            "role": "assistant",
            "content": assistant_text,
            "needs_visual": False,
            "visual_type": "none",
            "visual_data": {},
            "reason": "Correct-answer next-step guard",
            "reveals_answer": False,
            "generated_by": "Student Success Feedback",
        })

        _save_student_session_state(st.session_state.active_student_id)

        timings["solved_guard"] = time.perf_counter() - t0
        timings["total"] = time.perf_counter() - total_start
        timings["unaccounted"] = 0.0

        st.session_state.last_timings = dict(timings)
        print("TIMINGS:", timings)

        _reply_turn_stage("complete")
        st.rerun()
        return

    # -----------------------------
    # Preprocess / centralized turn router
    # -----------------------------
    t0 = time.perf_counter()
    preprocess_started = t0
    preprocess_breakdown = {}

    _pre_step = time.perf_counter()
    student_id = st.session_state.active_student_id
    language_preference = _get_active_language_preference(
        student_id,
        student=turn_student,
    )
    turn_context_profile = get_context_profile(turn_student)
    learner_profile = (
        turn_context_profile.get("learner", {})
        if isinstance(turn_context_profile, dict)
        else {}
    )
    active_grade_level = str(
        learner_profile.get("grade_level") or "6"
    ).strip() or "6"
    active_source_task = _active_source_task()
    change_visual_request = _is_change_visual_request(user_text)
    explicit_visual_request = bool(
        _is_explicit_visual_request(user_text)
        or change_visual_request
    )
    post_solve_deepen_turn = bool(
        st.session_state.get("problem_solved", False)
        and _is_deepen_understanding_request(user_text)
    )

    previous_problem_text = str(
        st.session_state.get("current_problem_text", "")
    ).strip()

    preprocess_breakdown["setup_local"] = (
        time.perf_counter() - _pre_step
    )
    _pre_step = time.perf_counter()

    # ---------------------------------------------------------
    # Problem Relationship V1 — active context routing
    # ---------------------------------------------------------
    relationship_current_problem = (
        _source_task_display_prompt(active_source_task)
        if active_source_task
        else previous_problem_text
    )

    relationship_result = {}
    related_bridge_text = ""

    visual_only_followup = _is_visual_only_followup_request(
        user_text,
        previous_problem_text,
    )
    locally_known_visual_followup = bool(
        previous_problem_text and visual_only_followup
    )
    if chosen_clarification:
        relationship_result = {"relationship_type": "same_problem", "confidence": 1.0, "reason": "Student selected the active clarification choice."}
    elif relationship_current_problem and not locally_known_visual_followup:
        _reply_turn_stage("problem_relationship")
        relationship_result = classify_problem_relationship(
            current_problem=relationship_current_problem,
            latest_student_message=user_text,
            current_micro_skill_id=(
                str(active_source_task.get("micro_skill_id") or "")
                if isinstance(active_source_task, dict)
                else ""
            ),
            current_task_title=(
                str(active_source_task.get("canonical_title") or "")
                if isinstance(active_source_task, dict)
                else ""
            ),
            current_task_spec=(
                active_source_task.get("task_spec") or {}
                if isinstance(active_source_task, dict)
                else {}
            ),
            course_mode=bool(
                st.session_state.get("course_mode", False)
                and active_source_task
            ),
            recent_problem_turns=st.session_state.get("chat_history", []),
        )

        st.session_state.last_problem_relationship = dict(
            relationship_result
        )

        print(
            "[PROBLEM_RELATIONSHIP]",
            json.dumps(
                {
                    "student_message": user_text,
                    **relationship_result,
                },
                ensure_ascii=False,
                default=str,
            ),
            flush=True,
        )

    preprocess_breakdown["problem_relationship"] = (
        time.perf_counter() - _pre_step
    )
    _pre_step = time.perf_counter()

    relationship_type = str(
        relationship_result.get("relationship_type") or ""
    ).strip()

    if (
        not active_source_task
        and not st.session_state.get("course_mode", False)
        and relationship_result.get("classifier_status") == "fallback"
    ):
        # Classification failure is neither an answer attempt nor a new topic.
        # Preserve the problem and its progress; do not tutor against stale facts
        # or guess from text similarity. No retry/model call is made here.
        answer = (
            "I couldn't determine whether your message starts a new problem or continues the last one. "
            "Your progress is saved. Please tell me which you mean and include your question or answer."
        )
        mode = normalize_language_preference(language_preference)
        if mode == "English/Chinese":
            answer += "\n\n我这次没能确定你是在问新题，还是继续上一题。你的进度已保留。请说明是哪一种，并附上你的问题或答案。"
        elif mode == "English/Spanish":
            answer += (
                "\n\nNo pude determinar si tu mensaje inicia un problema nuevo o continúa el anterior. "
                "Tu progreso está guardado. Dime cuál de las dos opciones quieres e incluye tu pregunta o respuesta."
            )
        _append_user_turn_once(user_text)
        st.session_state.chat_history.append({
            "role": "assistant", "content": answer, "needs_visual": False,
            "reason": "Problem relationship classification unavailable",
        })
        st.session_state["_reply_turn"]["committed"] = True
        _save_student_session_state(student_id)
        _reply_turn_stage("complete")
        st.rerun()
        return

    # A mathematically related NEW problem becomes the active tutoring
    # context, but Course Mode itself stays on. The approved source task is
    # retained as the anchor and can be restored with the UI button.
    if (
        active_source_task
        and st.session_state.get("course_mode", False)
        and relationship_type == "related_new_problem"
    ):
        related_bridge_text = str(
            relationship_result.get("bridge_text") or ""
        ).strip()

        st.session_state.course_related_problem_active = True
        st.session_state.course_related_problem_text = user_text.strip()
        st.session_state.course_related_problem_bridge = related_bridge_text
        st.session_state.current_problem_text = user_text.strip()
        st.session_state.problem_solved = False
        st.session_state.hint_level = 0
        st.session_state.support_request_count = 0

        # Critical boundary: the old course task must not validate, diagnose,
        # hint, or choose visuals for the newly active related problem.
        active_source_task = None
        previous_problem_text = user_text.strip()

    is_support_only_turn = bool(
        _is_control_prompt(user_text)
        or (visual_only_followup and previous_problem_text)
    )

    # A selected task is a durable conversation contract.  Do not abandon it
    # because a student changes language, asks a natural follow-up, or says
    # something that happens to look like another math question.  The LLM sees
    # both the task contract and the student message and decides whether the
    # turn is task evidence, a clarification, or an unrelated question.
    if active_source_task:
        turn_type = "source_task_support" if is_support_only_turn else "source_task_turn"
    else:
        looks_like_explicit_new_problem = (
            _looks_like_explicit_new_problem_prompt(user_text)
        )
        looks_like_new_problem = _is_new_problem_turn(
            user_text,
            previous_problem_text,
        )

        if relationship_type in {
            "related_new_problem",
            "unrelated_new_problem",
        }:
            # In Free Mode, both kinds are NEW active problems.  The
            # relationship classifier has already decided whether the new
            # instance is mathematically connected to the old one; routing
            # must not force an unrelated new problem back into the previous
            # problem as an answer attempt.
            turn_type = "new_problem"
        elif relationship_type == "same_problem" and previous_problem_text:
            # The classified active problem owns natural follow-ups. Do not
            # let a question-mark heuristic replace its visual provenance.
            turn_type = "support" if is_support_only_turn else "response_to_current_problem"
        elif is_support_only_turn:
            turn_type = "support"
        elif looks_like_explicit_new_problem or looks_like_new_problem:
            turn_type = "new_problem"
        elif previous_problem_text:
            turn_type = "response_to_current_problem"
        else:
            turn_type = "normal"

    is_new_problem_turn = turn_type == "new_problem"
    force_answer_attempt = False
    is_response_to_current_problem = turn_type in {
        "response_to_current_problem",
        "source_task_turn",
    }

    preprocess_breakdown["turn_routing_local"] = (
        time.perf_counter() - _pre_step
    )
    _pre_step = time.perf_counter()

    free_mode = not active_source_task and not st.session_state.get("course_mode", False)
    problem_input = (relationship_result.get("new_problem_text") or user_text).strip() if free_mode else user_text.strip()
    if free_mode and relationship_result.get("skip_only"):
        _append_user_turn_once(user_text)
        answer = free_attempt_feedback({}, "skip", language_preference)
        st.session_state.chat_history.append({
            "role": "assistant", "content": answer, "skipped_problem": previous_problem_text,
            "needs_visual": False, "reason": "Student skipped the active problem",
        })
        st.session_state.current_problem_text = ""
        st.session_state.problem_solved = False
        st.session_state.pending_scaffold_check = {}
        st.session_state.random_curriculum_bridge = {}
        st.session_state.hint_level = 0
        st.session_state.support_request_count = 0
        st.session_state["_reply_turn"]["committed"] = True
        _save_student_session_state(student_id)
        _reply_turn_stage("complete")
        st.rerun()
        return

    if is_new_problem_turn:
        st.session_state.current_problem_text = problem_input
        st.session_state.problem_solved = False
        st.session_state.pending_scaffold_check = {}
        st.session_state.hint_level = 0

        # Random Mode stays free-form in the UI, but a NEW problem is attached
        # to the approved curriculum when a high-confidence match exists.
        # This never enables Course Mode. Exact-task and micro-skill matches
        # remain different so a different task's validator is never reused.
        if (
            not active_source_task
            and not st.session_state.get("course_mode", False)
        ):
            st.session_state.random_curriculum_bridge = (
                match_free_mode_problem_to_curriculum(problem_input)
            )
        else:
            st.session_state.random_curriculum_bridge = {}

    preprocess_breakdown["curriculum_bridge"] = (
        time.perf_counter() - _pre_step
    )
    _pre_step = time.perf_counter()

    current_problem_text = str(
        st.session_state.get("current_problem_text", "")
    ).strip()

    current_hint_level = int(
        st.session_state.get("hint_level", 0)
    )

    if is_new_problem_turn:
        current_hint_level = 0

    if active_source_task:
        displayed_problem = (
            current_problem_text
            or _source_task_display_prompt(active_source_task)
        )
        agent_user_text = (
            f"Current displayed problem:\n{displayed_problem}\n\n"
            f"Student message:\n{user_text}\n\n"
            f"{_source_task_runtime_context(active_source_task)}\n\n"
            "The displayed problem may be a presentation-only personalization "
            "of the reviewed source task. Use its story nouns/context when "
            "speaking to the student, but keep the reviewed source-task "
            "contract authoritative for all mathematics and correctness."
        )

    elif is_response_to_current_problem:
        agent_user_text = (
            f"Current math problem:\n{current_problem_text}\n\n"
            f"Student message:\n{user_text}\n\n"
            "Respond flexibly in the context of the current problem. "
            "If this is an answer attempt, give feedback. If it is a request "
            "for translation, explanation, clarification, platform help, or a "
            "different language, help the student naturally while preserving the learning goal."
        )

    elif is_support_only_turn and current_problem_text:
        agent_user_text = (
            f"Current math problem:\n{current_problem_text}\n\n"
            f"Student request:\n{user_text}"
        )

    elif is_new_problem_turn:
        problem_input = current_problem_text or user_text.strip()
        new_problem_text = (
            _division_expression_as_words(problem_input)
            if _is_bare_division_expression(problem_input)
            else problem_input
        )
        agent_user_text = (
            "NEW_UNSOLVED_PROBLEM\n"
            f"Current math problem:\n{problem_input}\n\n"
            f"Student message / normalized problem description:\n{new_problem_text}\n\n"
            "FIRST-TURN PEDAGOGY CONTRACT:\n"
            "- This is a new unsolved problem, not an answer-check turn.\n"
            "- Do NOT give the final numeric answer, final ratio, final coordinate, "
            "or complete the whole solution for the student.\n"
            "- Do NOT write phrases such as 'the answer is ...'.\n"
            "- Teach one small relevant mathematical idea first. Use the approved "
            "micro-skill/curriculum bridge when one is available.\n"
            "- When useful, give one short parallel example with different, simpler "
            "numbers; do not solve the student's exact problem in that example.\n"
            "- Connect the idea back to this problem and end with exactly one "
            "meaningful step for the student to do."
        )

    else:
        agent_user_text = user_text

    st.session_state.session_saved = False

    _append_user_turn_once(user_text)

    if is_new_problem_turn:
        for _message in reversed(st.session_state.get("chat_history", [])):
            if (
                _message.get("role") == "user"
                and _message.get("content") == user_text
            ):
                _message["voice_kind"] = "problem"
                if free_mode and previous_problem_text and relationship_result.get("new_problem_text"):
                    _message["skipped_problem"] = previous_problem_text
                break

    if related_bridge_text:
        st.session_state.chat_history.append({
            "role": "assistant",
            "content": related_bridge_text,
            "needs_visual": False,
            "visual_type": "none",
            "visual_data": {},
            "reason": "Problem relationship bridge",
            "reveals_answer": False,
            "generated_by": "Problem Relationship V1",
        })

    preprocess_breakdown["prompt_and_history_local"] = (
        time.perf_counter() - _pre_step
    )
    _pre_step = time.perf_counter()

    # ---------------------------------
    # Authoritative approved-task validation
    # ---------------------------------
    approved_validation = (
        {
            "handled": False,
            "is_answer_attempt": False,
            "is_correct": None,
            "task_complete": False,
            "answer_status": "scaffold_answer_not_full_task",
            "feedback": "",
            "misconception": None,
            "validator_source": "local_scaffold",
            "raw_result": {},
        }
        if scaffold_validation.get("handled")
        else ({} if clarification_followup else _evaluate_approved_task_response(
            active_source_task,
            user_text,
        ))
    )

    if (
        approved_validation.get("handled")
        and approved_validation.get("is_answer_attempt")
    ):
        force_answer_attempt = True

        # Give the existing Tutor/LLM the database result as a fact.
        # It may phrase the feedback naturally, but may not change correctness.
        agent_user_text += (
            "\n\nAUTHORITATIVE DATABASE VALIDATION RESULT:\n"
            + json.dumps(
                {
                    "is_correct": approved_validation.get("is_correct"),
                    "task_complete": approved_validation.get("task_complete"),
                    "answer_status": approved_validation.get("answer_status"),
                    "feedback": approved_validation.get("feedback"),
                },
                ensure_ascii=False,
            )
            + "\nThe database validation result is authoritative. "
              "Do not contradict its correctness judgment. "
              "Phrase the response naturally in the student's selected language."
        )
    preprocess_breakdown["approved_validation"] = (
        time.perf_counter() - _pre_step
    )

    preprocess_total = time.perf_counter() - preprocess_started
    measured_preprocess = sum(preprocess_breakdown.values())
    preprocess_breakdown["other"] = max(
        0.0,
        preprocess_total - measured_preprocess,
    )
    preprocess_breakdown["total"] = preprocess_total

    st.session_state.last_preprocess_breakdown = dict(
        preprocess_breakdown
    )
    print(
        "[PREPROCESS_BREAKDOWN]",
        json.dumps(
            preprocess_breakdown,
            ensure_ascii=False,
            default=str,
        ),
        flush=True,
    )

    timings["preprocess"] = preprocess_total



    # -----------------------------
    # Tutor chain
    # -----------------------------
    t0 = time.perf_counter()

    _reply_turn_stage("tutor")
    with st.spinner("Thinking..."):
        tutor_params = inspect.signature(
            get_tutor_response_payload_with_context
        ).parameters

        kwargs = {}

        if "hint_level" in tutor_params:
            kwargs["hint_level"] = current_hint_level

        active_problem_for_evaluator = (
            _source_task_runtime_context(active_source_task)
            if active_source_task
            else (
                ""
                if is_new_problem_turn
                else st.session_state.get("current_problem_text", "")
            )
        )
        if "current_problem_text" in tutor_params:
            kwargs["current_problem_text"] = active_problem_for_evaluator

        if "textbook_problem_text" in tutor_params:
            kwargs["textbook_problem_text"] = displayed_problem if active_source_task else current_problem_text

        if "force_answer_attempt" in tutor_params:
            kwargs["force_answer_attempt"] = force_answer_attempt

        if "response_language" in tutor_params:
            kwargs["response_language"] = language_preference
            
        if "source_task" in tutor_params:
            kwargs["source_task"] = active_source_task

        random_curriculum_bridge = (
            dict(st.session_state.get("random_curriculum_bridge", {}) or {})
            if not active_source_task
            else {}
        )
        random_bridge_micro_skill_id = str(
            random_curriculum_bridge.get("micro_skill_id") or ""
        ).strip()

        if "curriculum_bridge" in tutor_params:
            kwargs["curriculum_bridge"] = random_curriculum_bridge

        if "course_action_evidence" in tutor_params and approved_validation.get("gap_summary"):
            kwargs["course_action_evidence"] = approved_validation["gap_summary"]["action_evidence"]

        if "curriculum_answer_text" in tutor_params:
            # Keep the raw student turn separate from the tutor-facing wrapper.
            # Exact Random-task validation must validate only what the child typed.
            kwargs["curriculum_answer_text"] = user_text

        if "scaffold_validation" in tutor_params:
            kwargs["scaffold_validation"] = dict(
                scaffold_validation
                if isinstance(scaffold_validation, dict)
                else {}
            )

        if (
            "curriculum_learning_state" in tutor_params
            and random_bridge_micro_skill_id
        ):
            prior_random_skill_state = (
                st.session_state.get("random_skill_learning_states", {})
                .get(random_bridge_micro_skill_id, {})
            )
            kwargs["curriculum_learning_state"] = (
                dict(prior_random_skill_state)
                if isinstance(prior_random_skill_state, dict)
                else {}
            )

        if "student_intent_override" in tutor_params:
            if explicit_visual_request:
                kwargs["student_intent_override"] = "visual_support"
            elif post_solve_deepen_turn:
                # Post-solve deepening is optional explanation, not new
                # curriculum evidence and not a workflow support transition.
                kwargs["student_intent_override"] = "general_conversation"

        active_task_state_key = ""
        if isinstance(active_source_task, dict):
            active_task_state_key = str(
                active_source_task.get("source_task_id") or ""
            ).strip()

        if (
            "learning_state" in tutor_params
            and active_task_state_key
        ):
            prior_task_state = (
                st.session_state.get("task_learning_states", {})
                .get(active_task_state_key, {})
            )
            kwargs["learning_state"] = (
                dict(prior_task_state)
                if isinstance(prior_task_state, dict)
                else {}
            )

        student_record_for_context = None
        if (
            "contextualization_context" in tutor_params
            or "curriculum_profile" in tutor_params
        ):
            student_record_for_context = turn_student

        if "contextualization_context" in tutor_params:
            kwargs["contextualization_context"] = (
                build_contextualization_context(
                    student=student_record_for_context,
                    current_problem=current_problem_text or user_text,
                    curriculum_context=(
                        json.dumps(
                            random_curriculum_bridge.get(
                                "curriculum_context", {}
                            ),
                            ensure_ascii=False,
                            default=str,
                        )
                        if random_curriculum_bridge.get("matched")
                        else ""
                    ),
                    signals=st.session_state.get("signals", {}),
                )
            )

        if "curriculum_profile" in tutor_params:
            kwargs["curriculum_profile"] = turn_context_profile

        if "active_grade_level" in tutor_params:
            kwargs["active_grade_level"] = active_grade_level

        if "instructional_support_requested" in tutor_params:
            kwargs["instructional_support_requested"] = _is_hint_or_next_step_request(user_text)

        tutor_history = st.session_state.chat_history[:-1]
        if not active_source_task:
            tutor_history = (
                []
                if is_new_problem_turn
                else _current_problem_tutor_history(tutor_history)
            )

        same_problem_followup = bool(
            previous_problem_text
            and not is_new_problem_turn
            and not post_solve_deepen_turn
        )
        reference_free_mode = bool(not active_source_task and not st.session_state.get("course_mode", False))
        course_reference_enabled = course_reference_flow_enabled(active_source_task)
        course_original_plan = _task_presentation_visual_plan(active_source_task) if course_reference_enabled else {}
        course_svg_fallback = course_reference_enabled or course_tutor_svg_allowed(active_source_task)
        reference_problem = current_problem_text or previous_problem_text or user_text
        reference_history = (
            _reference_visual_history(st.session_state.get("chat_history", []), reference_problem)
            if (reference_free_mode or course_svg_fallback) and not is_new_problem_turn else []
        )
        reference_original_plan = {}
        reference_task = random_curriculum_bridge.get("task") if (
            reference_free_mode and random_curriculum_bridge.get("matched")
            and random_curriculum_bridge.get("match_type") == "exact_task"
        ) else None
        if reference_task and not reference_history:
            reference_original_plan = execute_task_asset_only_v1_1(
                task=reference_task,
                runtime_state=build_visual_runtime_state(
                    user_text=user_text, problem_text=reference_problem, tutor_reply="",
                    language=language_preference, support_level=current_hint_level,
                    turn_type=turn_type, student_requests_visual=True,
                ),
            )
        reference_context = _reference_visual_context(reference_history)
        course_reference_images = []
        course_variant_enabled = bool(course_reference_enabled and course_original_plan.get("needs_visual")
                                      and original_was_shown(course_original_plan, reference_history))
        if course_reference_enabled:
            reference_context, course_reference_images = course_original_reference(
                active_source_task, course_original_plan, reference_history)
        if "support_request_context" in tutor_params:
            support_request_context = _teaching_approach_history(
                new_problem_turn=is_new_problem_turn,
            )
            support_request_context.update({
                "clarification_followup": clarification_followup,
                # Send every earlier same-problem Tutor reply explicitly,
                # including the first response and turns without a Hint tag.
                "same_problem_followup": same_problem_followup,
                "free_hint_guidance": not st.session_state.get("course_mode", False),
                "free_mode_visual_svg_enabled": reference_free_mode,
                "course_mode_visual_svg_enabled": bool((course_variant_enabled if course_reference_enabled else course_svg_fallback) and (explicit_visual_request or change_visual_request)),
                "course_reference_visual_flow": course_reference_enabled,
                "course_reference_variant_enabled": course_variant_enabled,
                "course_reference_images": course_reference_images,
                "free_mode_visual_svg_requested": bool(explicit_visual_request or change_visual_request or is_new_problem_turn),
                "free_mode_visual_redraw_requested": bool(reference_history),
                "free_mode_visual_reference": reference_context,
                "free_mode_course_original_available": bool(reference_original_plan.get("needs_visual") and not change_visual_request),
                "free_mode_visual_previous_summaries": [item["visual_summary"] for item in reference_context["shown"]],
                "free_mode_visual_previous_variant_ids": [item["visual_variant_id"] for item in reference_context["shown"]],
                "visual_change_requested": bool(
                    change_visual_request and previous_problem_text
                ),
            })
            if free_mode:
                previous_grade = {}
                if not is_new_problem_turn:
                    for msg in reversed(st.session_state.chat_history):
                        saved = msg.get("free_grade_state")
                        if saved and saved.get("problem") == current_problem_text:
                            previous_grade = saved
                            break
                        if msg.get("voice_kind") in {"problem", "similar_problem"} or msg.get("skipped_problem"):
                            break
                support_request_context["free_grading"] = {
                    "opening": is_new_problem_turn, "previous": previous_grade,
                    "solved": bool(st.session_state.get("problem_solved")),
                }
            kwargs["support_request_context"] = support_request_context

        if same_problem_followup and not active_source_task:
            # Those Tutor replies are already in support_request_context; keep
            # the ordered learner turns here without duplicating their text.
            tutor_history = [
                message for message in tutor_history
                if isinstance(message, dict) and message.get("role") == "user"
            ]

        if _proposal_guest_record(turn_student_id) is not None:
            requested = (turn_student.get("context_profile") or {}).get("interests") or []
            if requested:
                agent_user_text += (
                    "\nWhen giving instructional help, the learner requests a familiar scene from "
                    + str(requested[0]) + " in the instructional example. Name a concrete object or "
                    "activity and explain how it represents the math in both answer and matched_hint. "
                    "Keep the original problem and its units intact. If its scene is already specified, "
                    "make this a separate analogy. Ask for one next step without computing the final answer."
                )
        response_payload, retrieval = (
            get_tutor_response_payload_with_context(
                agent_user_text,
                tutor_history,
                **kwargs,
            )
        )

    clarification = response_payload.get("clarification")
    if response_payload.get("answer_status") == "clarification_needed" and clarification:
        if not current_problem_text:
            current_problem_text = user_text.strip()
            st.session_state.current_problem_text = current_problem_text
        st.session_state.chat_history.append({
            "role": "assistant", "content": clarification["question"],
            "clarification": clarification, "clarification_id": uuid.uuid4().hex,
            "clarification_problem": current_problem_text,
            "source_task_id": str((active_source_task or {}).get("source_task_id") or ""),
            "needs_visual": False, "visual_type": "none", "visual_data": {},
            "answer_status": "clarification_needed", "reason": "Clarification from the existing Tutor call",
        })
        if not active_source_task:
            st.session_state.random_curriculum_bridge = {}
        st.session_state["_reply_turn"]["committed"] = True
        st.session_state.session_saved = False
        _save_student_session_state(student_id)
        _reply_turn_stage("complete")
        st.rerun()
        return
    clarified_request = response_payload.get("clarified_request")
    if clarification_followup and isinstance(clarified_request, str) and clarified_request.strip() and not active_source_task:
        current_problem_text = clarified_request.strip()
        st.session_state.current_problem_text = current_problem_text

    if response_payload.get("free_grade_state"):
        st.session_state["_reply_turn"].update({
            "free_grade_state": response_payload["free_grade_state"],
            "free_grade_outcome": response_payload["free_grade_outcome"],
        })
    _reply_turn_stage("tutor_returned", response_payload.get("answer", ""))

    scope_result = check_grade_scope(
        tutor_scope=response_payload.get("grade_scope"),
        active_grade_level=active_grade_level,
        response_language=language_preference,
        subject_domain=response_payload.get("subject_domain", "math"),
    )
    grade_scope_notice = str(scope_result.get("student_message") or "").strip()

    returned_scaffold_check = response_payload.get("scaffold_check")
    returned_scaffold_check = (
        dict(returned_scaffold_check)
        if isinstance(returned_scaffold_check, dict)
        else {}
    )

    if scaffold_validation.get("handled"):
        st.session_state.pending_scaffold_check = returned_scaffold_check
    elif returned_scaffold_check:
        st.session_state.pending_scaffold_check = returned_scaffold_check

    if active_source_task and response_payload.get("gap_summary"):
        # Final aggregator, not Student prevalidation or prose, owns all consumers.
        approved_validation = derived_validation(response_payload["gap_summary"])
        approved_validation["is_answer_attempt"] = bool(response_payload.get("is_answer_attempt"))

    returned_task_learning_state = response_payload.get("learning_state")
    if (
        isinstance(active_source_task, dict)
        and active_task_state_key
        and isinstance(returned_task_learning_state, dict)
        and not change_visual_request
    ):
        task_states = dict(
            st.session_state.get("task_learning_states", {})
        )
        task_states[active_task_state_key] = dict(
            returned_task_learning_state
        )
        st.session_state.task_learning_states = task_states

    returned_random_learning_state = response_payload.get(
        "curriculum_learning_state"
    )
    if (
        random_bridge_micro_skill_id
        and isinstance(returned_random_learning_state, dict)
        and not change_visual_request
    ):
        random_states = dict(
            st.session_state.get("random_skill_learning_states", {})
        )
        random_states[random_bridge_micro_skill_id] = dict(
            returned_random_learning_state
        )
        st.session_state.random_skill_learning_states = random_states

    runtime_directive = (
        response_payload.get("runtime_directive")
        if isinstance(response_payload.get("runtime_directive"), dict)
        else {}
    )
    prerequisite_context_switched = False

    if runtime_directive:
        action = str(runtime_directive.get("action") or "").strip()
        st.session_state.prerequisite_runtime_directive = dict(
            runtime_directive
        )

        if action == "activate_prerequisite_remediation":
            prerequisite_context_switched = _activate_prerequisite_remediation(
                runtime_directive
            )

        elif action in {"return_to_source_skill", "return_upward"}:
            # Only restore the top-level G6 anchor when a remediation context
            # is actually active. A successful first G5 probe simply leaves
            # the existing G6 task in place.
            if st.session_state.get("prerequisite_remediation_active", False):
                _restore_prerequisite_return_anchor()

    timings["tutor_chain"] = time.perf_counter() - t0
    tutor_inner_timings = response_payload.get("_timings", {})

    if isinstance(tutor_inner_timings, dict):
        for name, seconds in tutor_inner_timings.items():
            if isinstance(seconds, (int, float)):
                timings[f"tutor_{name}"] = seconds

    answer = response_payload.get(
        "answer",
        "Let's work through this together.",
    )

    student_intent = str(
        response_payload.get("student_intent") or ""
    ).strip().lower()

    tutor_visual_recommended = bool(
        response_payload.get("visual_support_recommended", False)
    )
    tutor_visual_representation = str(
        response_payload.get("visual_representation_hint") or "none"
    ).strip().casefold()
    tutor_visual_semantics = (
        dict(response_payload.get("visual_semantics") or {})
        if isinstance(response_payload.get("visual_semantics"), dict)
        else {}
    )
    tutor_visual_disclosure = (
        dict(response_payload.get("visual_disclosure_policy") or {})
        if isinstance(response_payload.get("visual_disclosure_policy"), dict)
        else {}
    )

    if explicit_visual_request:
        student_intent = "visual_support"
        response_payload["student_intent"] = "visual_support"
        tutor_visual_recommended = True
        if tutor_visual_disclosure.get("answer_status") not in {"withheld", "revealed"}:
            tutor_visual_disclosure = {
                "student_action": "Use the diagram to work through the next step.",
                "protected_relations": [],
                "answer_status": "withheld",
            }

    # On the first Free Mode response to a new problem, try to provide a visual
    # automatically. The visual planner still decides whether it has a safe,
    # useful representation; unsupported cases can return no image. This
    # avoids making elementary learners know to ask for a diagram first.
    automatic_initial_visual = bool(
        not active_source_task
        and not st.session_state.get("course_mode", False)
        and is_new_problem_turn
        and not is_support_only_turn
    )

    # This is the single adaptive visual-support decision for the turn.
    # Explicit requests and Tutor recommendations also trigger visuals on
    # follow-up turns; ordinary follow-ups do not create a new image by default.
    visual_support_needed = bool(
        explicit_visual_request
        or student_intent == "visual_support"
        or tutor_visual_recommended
        or automatic_initial_visual
    )

    is_answer_attempt_turn = bool(
        response_payload.get("is_answer_attempt", False)
    )

    answer_is_correct = bool(
        response_payload.get("is_correct_answer", False)
    )

    # Approved database validation outranks the generic LLM evaluator.
    if (
        approved_validation.get("handled")
        and approved_validation.get("is_answer_attempt")
    ):
        is_answer_attempt_turn = True

        database_correctness = approved_validation.get(
            "is_correct"
        )

        if database_correctness is not None:
            answer_is_correct = bool(database_correctness)

        response_payload["is_answer_attempt"] = True

        if database_correctness is not None:
            response_payload["is_correct_answer"] = (
                answer_is_correct
            )

        # Safety fallback:
        # If the tutor text contradicts the database result,
        # use the reviewed validator feedback instead.
        validator_feedback = str(
            approved_validation.get("feedback") or ""
        ).strip()

        if approved_validation.get("gap_summary"):
            # Gap evidence remains authoritative; preserve the Tutor's wording
            # unless it is absent or contradicts the incomplete task state.
            gap = approved_validation["gap_summary"]
            if (not str(answer or "").strip() or gap["task_complete"]
                    or _looks_like_correct_confirmation(answer)):
                answer = gap["feedback"]
        elif approved_validation.get("answer_status") == "correct_partial":
            # Positive relationship evidence is not whole-task completion.
            # Do not let an LLM completion phrase promote this partial result.
            if validator_feedback:
                answer = validator_feedback
        elif database_correctness is True:
            if (
                not _looks_like_correct_confirmation(answer)
                and validator_feedback
            ):
                answer = validator_feedback

        elif database_correctness is False:
            if (
                _looks_like_correct_confirmation(answer)
                and validator_feedback
            ):
                answer = validator_feedback

    if grade_scope_notice:
        answer = (
            grade_scope_notice
            + "\n\n"
            + answer
        )

    if answer_is_correct and not prerequisite_context_switched:
        answer = _polish_correct_answer_feedback(
            answer,
            language=language_preference,
            course_mode=bool(st.session_state.get("course_mode", False)),
            had_support=bool(
                current_hint_level > 0
                or int(st.session_state.get("support_request_count", 0)) > 0
            ),
        )
        if not response_payload.get("free_grade_state"):
            st.session_state.problem_solved = True
        st.session_state.pending_scaffold_check = {}

    # Hint usage is counted from the tutoring pipeline outcome, not from a
    # hard-coded phrase list. A typed student turn counts as help use when:
    # - the student is working inside an existing problem,
    # - the turn is not a new problem,
    # - the evaluator/tutor did not classify it as an answer attempt, and
    # - the response did not confirm a correct answer.
    # This covers natural messages like "how?", "I have no idea",
    # "can you explain", or a language/accessibility request, while keeping
    # correct answers out of the count.
    support_seeking_intents = {
        "request_hint",
        "visual_support",
        "concept_question",
        "language_support",
    }

    counted_as_support_request = bool(
        previous_problem_text
        and student_intent in support_seeking_intents
        and not is_new_problem_turn
        and not change_visual_request
        and not answer_is_correct
        and not _is_similar_problem_request(user_text)
        and not post_solve_deepen_turn
        and not scaffold_validation.get("handled")
    )

    if counted_as_support_request:
        st.session_state.support_request_count = int(
            st.session_state.get("support_request_count", 0)
        ) + 1

    # Store the routed outcome on the latest user turn so the signal agent can
    # count authentic help use without relying on keyword matching.
    for message in reversed(st.session_state.get("chat_history", [])):
        if message.get("role") == "user":
            message["student_intent"] = student_intent or turn_type
            message["turn_type"] = turn_type
            message["counted_as_support_request"] = counted_as_support_request
            break

    # -------------------------------------------------------------
    # Explicit visual follow-up: Tutor text first, visual second.
    #
    # The Tutor response is already complete here. If the learner explicitly
    # asked to SEE a representation, remove the blocking center overlay and
    # show the text now instead of making the learner wait for a drawing-agent
    # timeout. The final persisted assistant_message below remains authoritative
    # after the normal Streamlit rerun.
    # -------------------------------------------------------------
    _reply_turn_stage("visual", answer)
    if explicit_visual_request and str(answer or "").strip():
        try:
            processing_overlay.empty()
            with st.chat_message("assistant"):
                st.markdown(_student_chat_markdown(answer))
                st.caption("Preparing the visual…")
        except Exception as exc:
            # Presentation failure must never interrupt the tutoring turn.
            print(
                "EARLY TUTOR TEXT RENDER ERROR:",
                repr(exc),
                flush=True,
            )

    # -----------------------------
    # Visual planner
    # -----------------------------
    t0 = time.perf_counter()

    # A natural visual follow-up inherits the active math problem. This value
    # deliberately contains the math context, not merely "show me a picture".
    visual_user_text = (
        current_problem_text
        or previous_problem_text
        or user_text
    )

    current_problem_visual = _latest_visual_for_problem(
        visual_user_text
    )
    free_mode_visual_turn = bool(
        not active_source_task
        and not st.session_state.get("course_mode", False)
    )
    # Displayed SVGs remain in history and serve as same-problem references.
    if free_mode_visual_turn and (response_payload.get("tutor_visual_output") or {}).get("show_visual"):
        tutor_visual_recommended = True
        visual_support_needed = True
    force_new_free_visual = bool(
        free_mode_visual_turn
        and (
            explicit_visual_request
            or (
                current_problem_visual
                and (
                    tutor_visual_recommended
                    or student_intent == "visual_support"
                )
            )
        )
    )
    reusable_visual_plan = (
        reusable_course_visual(active_source_task, current_problem_visual,
                               st.session_state.get('chat_history', []))
        if (
            not free_mode_visual_turn
            and explicit_visual_request
            and not change_visual_request
            and not course_reference_enabled
        )
        else {}
    )

    structured_visual_selection = {}

    # Tutor/workflow selects an exact approved visual ID. student.py does not
    # infer a representation from hint number, task ID, keywords, or topic.
    requested_visual_id = str(
        response_payload.get("requested_visual_id") or ""
    ).strip()

    allowed_visual_ids = {
        str(item.get("visual_id") or "").strip()
        for item in (
            active_source_task.get("visuals", [])
            if isinstance(active_source_task, dict)
            else []
        )
        if isinstance(item, dict)
        and str(item.get("visual_id") or "").strip()
    }

    if requested_visual_id and requested_visual_id in allowed_visual_ids:
        structured_visual_selection["visual_id"] = requested_visual_id
    elif (
        explicit_visual_request
        and len(allowed_visual_ids) == 1
    ):
        structured_visual_selection["visual_id"] = next(
            iter(allowed_visual_ids)
        )

    random_bridge_for_visual = dict(
        st.session_state.get("random_curriculum_bridge", {}) or {}
    )
    matched_free_task = (
        random_bridge_for_visual.get("task")
        if free_mode_visual_turn
        and random_bridge_for_visual.get("matched")
        and random_bridge_for_visual.get("match_type") == "exact_task"
        else None
    )
    free_mode_math_constraints = _free_mode_visual_constraints(
        matched_free_task
    )
    free_mode_disclosure_policy = dict(tutor_visual_disclosure)
    if free_mode_visual_turn and visual_support_needed:
        # A visual must not disclose a relation the student is expected to
        # determine, even when the Tutor did not independently recommend one.
        free_mode_disclosure_policy["answer_status"] = "withheld"
    free_mode_visual_policy = (
        _load_visual_representation_policy()
        if free_mode_visual_turn or course_tutor_svg_allowed(active_source_task)
        else {}
    )

    print("\n========== VISUAL DEBUG: BEFORE RESOLVER ==========", flush=True)
    print("1. student_intent:", student_intent, flush=True)
    print("1b. explicit_visual_request:", explicit_visual_request, flush=True)
    print("1c. tutor_visual_recommended:", tutor_visual_recommended, flush=True)
    print("1d. tutor_visual_representation:", tutor_visual_representation, flush=True)
    print("1e. visual_support_needed:", visual_support_needed, flush=True)
    print("1f. automatic_initial_visual:", automatic_initial_visual, flush=True)
    print("2. requested_visual_id:", requested_visual_id, flush=True)
    print("3. allowed_visual_ids:", sorted(allowed_visual_ids), flush=True)
    print("4. structured_visual_selection:", structured_visual_selection, flush=True)
    print("===================================================\n", flush=True)

    if course_reference_enabled and (visual_support_needed or structured_visual_selection):
        visual_plan = course_reference_plan(active_source_task, course_original_plan, reference_history,
            response_payload.get("tutor_visual_output") or {}, problem_text=visual_user_text,
            student_message=user_text, hint_level=current_hint_level)
        if visual_plan.get("course_reference_visual_id"):
            visual_plan = enforce_free_mode_disclosure(visual_plan, tutor_visual_disclosure,
                _load_visual_representation_policy(), fallback_to_scaffold=False)
            if not visual_plan.get("needs_visual"):
                visual_plan = {**course_original_plan, "reason":"Variant disclosure check failed; retained course original."}
            visual_plan["visual_contract_attached"] = True
    elif reusable_visual_plan:
        # Course Mode retains its existing approved-task behavior. Free Mode
        # never reaches this branch: its old visual is hidden and redrawn.
        visual_plan = reusable_visual_plan
        print(
            "[VISUAL_REUSE]",
            {
                "visual_type": visual_plan.get("visual_type"),
                "visual_id": visual_plan.get("visual_id"),
                "representation_type": visual_plan.get("representation_type"),
            },
            flush=True,
        )
    elif answer_is_correct and not (
        free_mode_visual_turn and explicit_visual_request
    ):
        visual_plan = {
            "needs_visual": False,
            "visual_type": "none",
            "visual_data": {},
            "reason": "No new visual needed after a correct answer.",
            "reveals_answer": False,
            "generated_by": "Answer-feedback guard",
        }
    elif (
        not free_mode_visual_turn
        and previous_problem_text
        and not is_new_problem_turn
        and current_problem_visual
        and not visual_support_needed
        and not explicit_visual_request
        and not change_visual_request
    ):
        # A normal follow-up should keep the existing task diagram in the
        # transcript instead of rerunning the course contract and replacing
        # it with a generic reasoning frame. A requested/recommended visual
        # still proceeds through the normal contract route.
        visual_plan = {
            "needs_visual": False,
            "visual_type": "none",
            "visual_data": {},
            "reason": (
                "Kept the existing current-problem visual on this follow-up; "
                "no new picture was requested."
            ),
            "reveals_answer": False,
            "generated_by": "Current-Problem Visual Preservation",
        }
    else:
        visual_runtime_state = build_visual_runtime_state(
            user_text=user_text,
            problem_text=visual_user_text,
            tutor_reply=answer,
            language=language_preference,
            support_level=int(
                (
                    response_payload.get("learning_state")
                    if isinstance(
                        response_payload.get("learning_state"),
                        dict,
                    )
                    else {}
                ).get(
                    "hint_level",
                    (
                        min(current_hint_level + 1, 5)
                        if (
                            isinstance(active_source_task, dict)
                            and active_source_task.get("_is_prerequisite_remediation")
                            and counted_as_support_request
                        )
                        else st.session_state.get("hint_level", 0)
                    ),
                )
            ),
            turn_type=turn_type,
            visual_selection={
                **structured_visual_selection,
                "tutor_representation_hint": tutor_visual_representation,
                "disclosure_policy": tutor_visual_disclosure,
                "change_visual_request": change_visual_request,
                "previous_visual_representation": str(
                    current_problem_visual.get("representation_type")
                    or current_problem_visual.get("template")
                    or ""
                ),
                "previous_visual_representations": list(
                    current_problem_visual.get("seen_representations") or []
                ),
                "force_new_visual": force_new_free_visual,
            },
            student_requests_visual=bool(
                explicit_visual_request
                or student_intent == "visual_support"
                or automatic_initial_visual
            ),
            tutor_recommends_visual=bool(
                tutor_visual_recommended
                or structured_visual_selection
            ),
            probe_count=int(
                st.session_state.get("adaptive_probe_count", 0)
            ),
        )
        if free_mode_math_constraints:
            visual_runtime_state.setdefault("content", {})[
                "curriculum_visual_constraints"
            ] = free_mode_math_constraints
        free_visual_curriculum_context = str(
            retrieval.get("context", "") or ""
        )
        if free_mode_math_constraints:
            free_visual_curriculum_context += (
                "\n\nMath-only constraints from the matched course task "
                "(the exact-task asset route has already been checked):\n"
                + free_mode_math_constraints
            )

        def _audit_free_mode_candidate(candidate):
            if not isinstance(candidate, dict) or not candidate.get("needs_visual"):
                return candidate
            return enforce_free_mode_disclosure(
                candidate,
                free_mode_disclosure_policy,
                free_mode_visual_policy,
                fallback_to_scaffold=False,
            )

        def _freeform_visual_fallback():
            contextualization_context_for_visual = kwargs.get(
                "contextualization_context",
                "",
            )
            # An exact matched task's original image was checked in the
            # asset-only route above. This callback uses only its math facts;
            # it never re-enters the full Course Mode task contract.
            deterministic = plan_deterministic_visual(
                problem_text=visual_user_text,
                representation_hint=tutor_visual_representation,
                tutor_reply=answer,
                visual_semantics=tutor_visual_semantics,
                concept=(
                    response_payload.get("concept")
                    or retrieval.get("concept")
                    or retrieval.get("detected_concept")
                    or st.session_state.get(
                        "signals",
                        {},
                    ).get("concept", "")
                ),
                hint_level=current_hint_level,
                contextualization_context=(
                    str(contextualization_context_for_visual or "")
                    + (
                        "\n\nMath constraints: "
                        + free_mode_math_constraints
                        if free_mode_math_constraints
                        else ""
                    )
                ),
            )

            if deterministic.get("needs_visual"):
                deterministic = _audit_free_mode_candidate(deterministic)
                if deterministic.get("needs_visual"):
                    return deterministic

            # 3) If the remaining case is a simple fraction-bar representation,
            #    use a deterministic equal-part renderer and run the same
            #    disclosure check used for other Free Mode candidates.
            fraction_bar_plan = plan_structured_fraction_bar(
                problem_text=visual_user_text,
                tutor_reply=answer,
            )

            if (
                fraction_bar_plan.get("needs_visual")
                or fraction_bar_plan.get("fraction_bar_applicable")
            ):
                return _audit_free_mode_candidate(fraction_bar_plan)

            # Stop here: reference redraw fallback is local-only. Do not invoke
            # a representation selector, SVG generator, or model repair.
            return {
                "needs_visual": False,
                "visual_type": "none",
                "visual_data": {},
                "reason": (
                    "No approved task asset, deterministic renderer, or safe "
                    "structured representation was available for this turn."
                ),
                "reveals_answer": False,
                "generated_by": "Free Mode Visual Router",
            }

        visual_plan = None
        use_course_original = bool(
            free_mode_visual_turn
            and matched_free_task
            and visual_support_needed
            and not change_visual_request
            and not reference_history
        )
        if use_course_original:
            course_asset_plan = reference_original_plan or execute_task_asset_only_v1_1(
                task=matched_free_task,
                runtime_state=visual_runtime_state,
            )
            if course_asset_plan.get("needs_visual"):
                course_asset_plan = enforce_free_mode_disclosure(
                    course_asset_plan,
                    free_mode_disclosure_policy,
                    _load_visual_representation_policy(),
                    fallback_to_scaffold=False,
                )
                course_asset_disclosure_gate = course_asset_plan.get(
                    "disclosure_gate"
                )
                course_asset_disclosure_gate = (
                    course_asset_disclosure_gate
                    if isinstance(course_asset_disclosure_gate, dict)
                    else {}
                )
                if (
                    course_asset_plan.get("needs_visual")
                    and course_asset_disclosure_gate.get("passed")
                ):
                    visual_plan = course_asset_plan
            print(
                "[FREE_MODE_COURSE_ORIGINAL]",
                {
                    "matched_exact_task": True,
                    "selected": bool(
                        isinstance(visual_plan, dict)
                        and visual_plan.get("course_original_candidate")
                    ),
                    "visual_id": (
                        visual_plan.get("visual_id")
                        if isinstance(visual_plan, dict)
                        else course_asset_plan.get("visual_id")
                    ),
                    "reason": (
                        visual_plan.get("reason")
                        if isinstance(visual_plan, dict)
                        else course_asset_plan.get("reason")
                    ),
                    "disclosure_gate": (
                        visual_plan.get("disclosure_gate")
                        if isinstance(visual_plan, dict)
                        else course_asset_plan.get("disclosure_gate")
                    ),
                },
                flush=True,
            )

        if visual_plan is None and free_mode_visual_turn and not visual_support_needed:
            visual_plan = {"needs_visual": False, "visual_type": "none", "visual_data": {},
                           "reason": "No visual requested or recommended."}
        if visual_plan is None and free_mode_visual_turn:
            raw_candidate = response_payload.get("tutor_visual_output") or {}
            verified_reference = next((item for item in reversed(reference_history) if item.get("measurement")), None)
            candidate = validate_visual_candidate(
                raw_candidate, hint_level=current_hint_level, problem_text=visual_user_text,
                previous_measurement=verified_reference["measurement"] if verified_reference else None,
            )
            if candidate.get("needs_visual"):
                svg = (candidate.get("visual_data") or {}).get("svg", "")
                repeated = any(_same_svg_content(svg, item["svg"]) for item in reference_history)
                if not repeated:
                    candidate = _audit_free_mode_candidate(candidate)
                    if candidate.get("needs_visual"):
                        candidate["representation_type"] = raw_candidate.get("representation_type") or "freeform"
                        candidate["visual_variant_id"] = raw_candidate.get("visual_variant_id") or ""
                        candidate["visual_summary"] = raw_candidate.get("visual_summary") or ""
                        # Only the selected Tutor candidate owns this paired hint.
                        candidate["matched_hint"] = raw_candidate.get("matched_hint") or ""
                        candidate["hint_base_answer"] = raw_candidate.get("hint_base_answer") or ""
                        visual_plan = candidate
                else:
                    candidate = {"needs_visual": False, "reason": "Tutor returned an already displayed SVG."}
            print("[REFERENCE_TUTOR_SVG]", {
                "accepted": visual_plan is not None,
                "reason": candidate.get("reason"),
                "quality_gate": candidate.get("quality_gate"),
                "disclosure_gate": candidate.get("disclosure_gate"),
                "shown_count": len(reference_history),
            }, flush=True)
            if visual_plan is None and (candidate.get("measurement_rejected") or candidate.get("geometry_rejected")):
                visual_plan = candidate
                if verified_reference:
                    layout_failure=candidate.get('failure_kind')=='layout'
                    note = ("The new drawing could not fit its labels and geometry. Here is the previous checked diagram."
                            if layout_failure else "The new drawing did not pass the math check. Here is the previous checked diagram.")
                    if "chinese" in str(language_preference).lower():
                        note += ("\n\n本次重画的标签与图形布局未成功，这里沿用上一次核对过的图。" if layout_failure
                                 else "\n\n新图未通过数学核对，这里沿用上一次核对过的图。")
                    elif "spanish" in str(language_preference).lower():
                        note += "\n\nEl nuevo dibujo no pasó la comprobación. Se muestra el diagrama anterior ya verificado."
                    if candidate.get('failure_kind') == 'handoff':
                        note = "The new drawing could not be completed. Here is the previous checked diagram."
                        if "chinese" in str(language_preference).lower():
                            note += "\n\n本次重画的图形处理未完成，这里沿用上一次核对过的图。"
                        elif "spanish" in str(language_preference).lower():
                            note += "\n\nNo se pudo completar el nuevo dibujo. Se muestra el diagrama anterior ya verificado."
                    visual_plan = {"needs_visual": True, "visual_type": "llm_svg",
                                   "visual_data": {"svg": verified_reference["svg"], "caption": note},
                                   "measurement": verified_reference["measurement"],
                                   "representation_type": verified_reference["representation_type"],
                                   "visual_summary": note, "generated_by": "Previously verified drawing",
                                   "reuse_note": note}
            if visual_plan is None:
                # Local only: do not enter the representation selector or SVG LLM again.
                visual_plan = _freeform_visual_fallback()
                fallback_svg = (visual_plan.get("visual_data") or {}).get("svg", "")
                if visual_plan.get("needs_visual") and any(
                    _same_svg_content(fallback_svg, item["svg"]) for item in reference_history
                ):
                    visual_plan = {"needs_visual": False, "visual_type": "none", "visual_data": {},
                                   "reason": "No new valid visual; previous diagram remains in history."}
        elif visual_plan is None:
            visual_plan = resolve_student_visual(
                task=active_source_task,
                runtime_state=visual_runtime_state,
                freeform_fallback=None if active_source_task else _freeform_visual_fallback,
            )

        # If an approved task owns a Visual Contract, keep that contract fully
        # authoritative. Only when the task has NO structured Visual Contract
        # and the learner explicitly asks for a visual do we use the existing
        # safe fallback stack.
        if (
            active_source_task
            and (
                visual_support_needed
                or structured_visual_selection
            )
            and not visual_plan.get("visual_contract_attached")
            and not visual_plan.get("needs_visual")
        ):
            # The Tutor already drew this requested diagram in its existing
            # response. Consume that output before making a second drawing call.
            raw_course_svg = response_payload.get("tutor_visual_output") or {}
            course_svg = review_tutor_visual_candidate(
                raw_course_svg, hint_level=current_hint_level,
                problem_text=visual_user_text,
                student_message=user_text,
            ) if raw_course_svg.get("show_visual") else {}
            if course_svg.get("needs_visual"):
                visual_plan = enforce_free_mode_disclosure(
                    course_svg, tutor_visual_disclosure,
                    free_mode_visual_policy, fallback_to_scaffold=False,
                )

        if (
            active_source_task
            and (visual_support_needed or structured_visual_selection)
            and not visual_plan.get("visual_contract_attached")
            and not visual_plan.get("needs_visual")
        ):
            contextualization_context_for_visual = kwargs.get(
                "contextualization_context",
                "",
            )

            if change_visual_request:
                explicit_visual_fallback = plan_visual(
                    user_text=visual_user_text,
                    student_message=user_text,
                    tutor_reply=answer,
                    curriculum_context=free_visual_curriculum_context,
                    hint_level=current_hint_level,
                )
            else:
                explicit_visual_fallback = plan_deterministic_visual(
                    problem_text=visual_user_text,
                    representation_hint=tutor_visual_representation,
                    tutor_reply=answer,
                    visual_semantics=tutor_visual_semantics,
                    concept=(
                        response_payload.get("concept")
                        or retrieval.get("concept")
                        or retrieval.get("detected_concept")
                        or st.session_state.get(
                            "signals",
                            {},
                        ).get("concept", "")
                    ),
                    hint_level=current_hint_level,
                    contextualization_context=(
                        contextualization_context_for_visual
                    ),
                )

            if (
                not change_visual_request
                and not explicit_visual_fallback.get("needs_visual")
            ):
                explicit_visual_fallback = plan_structured_fraction_bar(
                    problem_text=visual_user_text,
                    tutor_reply=answer,
                )

            if not change_visual_request and not (
                explicit_visual_fallback.get("needs_visual")
                or explicit_visual_fallback.get(
                    "fraction_bar_applicable"
                )
            ):
                explicit_visual_fallback = plan_visual(
                    user_text=visual_user_text,
                    student_message=user_text,
                    tutor_reply=answer,
                    curriculum_context=retrieval.get(
                        "context",
                        "",
                    ),
                    hint_level=current_hint_level,
                )

            visual_plan = explicit_visual_fallback
            visual_plan["course_missing_contract_fallback"] = True

        if free_mode_visual_turn and (
            visual_support_needed or visual_plan.get("needs_visual")
        ):
            visual_plan = enforce_free_mode_disclosure(
                visual_plan,
                free_mode_disclosure_policy,
                free_mode_visual_policy,
                fallback_to_scaffold=False,
            )
            if (
                visual_plan.get("needs_visual")
                and str(visual_plan.get("representation_type") or "")
                .strip()
                .casefold()
                == "reasoning_frame"
            ):
                # A blank work frame is not a diagram of the active math.
                # Do not present it as a successful Free Mode visual.
                visual_plan = {
                    "needs_visual": False,
                    "visual_type": "none",
                    "visual_data": {},
                    "reason": (
                        "The visual route produced only a generic reasoning "
                        "frame, which is not a problem-specific diagram."
                    ),
                    "reveals_answer": False,
                    "generated_by": "Free Mode Visual Router",
                    "visual_contract_attached": False,
                    "disclosure_gate": {
                        "passed": False,
                        "rejected_generic_frame": True,
                    },
                }

        print("\n========== VISUAL DEBUG: AFTER RESOLVER ==========", flush=True)
        print(
            "5. final_visual_plan:",
            {
                "needs_visual": visual_plan.get("needs_visual"),
                "visual_type": visual_plan.get("visual_type"),
                "visual_id": visual_plan.get("visual_id"),
                "representation_type": visual_plan.get("representation_type"),
                "generated_by": visual_plan.get("generated_by"),
                "source_resolver": visual_plan.get("source_resolver"),
                "display_policy_active": visual_plan.get("display_policy_active"),
                "course_missing_contract_fallback": visual_plan.get(
                    "course_missing_contract_fallback"
                ),
                "reason": visual_plan.get("reason"),
                "quality_gate": visual_plan.get("quality_gate"),
                "disclosure_gate": visual_plan.get("disclosure_gate"),
                "free_mode_route": (
                    "course_asset_then_same_tutor_svg_then_local_fallback"
                    if not active_source_task
                    else "approved_visual_contract"
                ),
            },
            flush=True,
        )
        print("=================================================\n", flush=True)

    if course_reference_enabled or free_mode_visual_turn or course_tutor_svg_allowed(active_source_task):
        answer = _hint_for_selected_visual(answer, response_payload, visual_plan)
        if visual_plan.get("reuse_note") and visual_plan.get("needs_visual"):
            answer += "\n\n" + visual_plan["reuse_note"]

    _reply_turn_stage("message_assembly")
    timings["visual_plan"] = time.perf_counter() - t0

    visual_type = visual_plan.get("visual_type", "none")
    visual_data = visual_plan.get("visual_data", {})
    needs_visual = bool(visual_plan.get("needs_visual", False))

    if explicit_visual_request and not needs_visual:
        # A safe rejection must not look like a successful drawing request.
        answer += (
            "\n\nI couldn't produce a checked diagram for this request. "
            "Please ask me to draw one specific numbered part, or describe "
            "which quantities you want to see."
        )

    if not isinstance(visual_data, dict):
        visual_data = {}

    # Reuse the student record already loaded at the start of this turn.
    # summarize_context_used() only needs the learner/context profile here,
    # so querying student_memory again after visual generation is redundant.
    student_record_for_context = turn_student
    context_used = summarize_context_used(
        student_record_for_context,
        current_problem=current_problem_text or user_text,
    )

    if retrieval.get("database_used"):
        matched_teks = ", ".join(retrieval.get("matched_teks") or [])
        selected_grade = retrieval.get("selected_grade") or "6"
        context_used["curriculum_context"] = (
            f"Grade {selected_grade} · Supabase structured curriculum"
            f" · TEKS: {matched_teks or 'matched from database'}"
        )
    elif retrieval.get("retrieval_method") or retrieval.get("matches"):
        context_used["curriculum_context"] = (
            f"{context_used.get('curriculum_context', 'Grade 6 math')} · "
            f"retrieval: {retrieval.get('retrieval_method', 'available')}"
        )

    if active_source_task:
        context_used["curriculum_context"] = (
            f"Reviewed source task · {active_source_task.get('source_task_id')} · "
            f"{active_source_task.get('micro_skill_id')}"
        )

    context_used["learning_state"] = (
        f"Concept: {st.session_state.get('signals', {}).get('concept', 'not available')}; "
        f"support requests: {st.session_state.get('support_request_count', 0)}; "
        f"turn type: {turn_type}."
    )
    visual_template = visual_plan.get("template")
    base_context_decision = context_used.get(
        "personalization_decision",
        "Use context only when it clarifies the math.",
    )

    visual_generated_by = str(
        visual_plan.get("generated_by") or ""
    )
    source_resolver = str(
        visual_plan.get("source_resolver") or ""
    )
    quality_gate = (
        visual_plan.get("quality_gate")
        if isinstance(
            visual_plan.get("quality_gate"),
            dict,
        )
        else {}
    )

    if visual_generated_by == "Visual Contract V1.1":
        if visual_plan.get("needs_visual"):
            quality_status = (
                "quality passed"
                if quality_gate.get("passed")
                else "quality status unavailable"
            )
            resolver_text = (
                f" · {source_resolver}"
                if source_resolver
                else ""
            )
            context_used["visual_context"] = (
                "Structure-controlled visual"
                f"{resolver_text} · {quality_status}"
            )
            context_used["personalization_decision"] = (
                f"{base_context_decision} Mathematical visual semantics "
                "came from Visual Contract V1.1; the selected renderer "
                "was allowed to control presentation only."
            )
        elif visual_plan.get("visual_contract_attached"):
            context_used["visual_context"] = (
                "A Visual Contract V1.1 is attached, but its "
                "display policy is not active for this turn."
            )
            context_used["personalization_decision"] = (
                f"{base_context_decision} The structured visual policy "
                "was preserved instead of generating a replacement visual."
            )
        else:
            context_used["visual_context"] = (
                "No structured visual contract is attached to this task."
            )
            context_used["personalization_decision"] = (
                f"{base_context_decision} Free-form visual fallback remained "
                "available because no structured visual contract owned the turn."
            )

    elif visual_generated_by == "Deterministic Visual Template":
        context_used["visual_context"] = (
            f"Free-form deterministic visual fallback: {visual_template}."
        )
        context_used["personalization_decision"] = (
            f"{base_context_decision} No structured visual contract owned "
            "the turn, so the deterministic free-form fallback was used."
        )

    elif visual_plan.get("visual_type") == "llm_svg":
        context_used["visual_context"] = (
            "Free-form LLM visual fallback used for a problem without "
            "a structured visual contract."
        )
        context_used["personalization_decision"] = (
            f"{base_context_decision} The free-form LLM visual path was "
            "available only because no structured visual contract owned the turn."
        )

    else:
        context_used["visual_context"] = (
            "No visual was displayed for this turn."
        )
        context_used["personalization_decision"] = (
            f"{base_context_decision} The current visual routing did not "
            "require a displayed visual."
        )
    st.session_state.context_used = dict(context_used)

    display_formula = response_payload.get("display_formula")
    assistant_message = {
        "role": "assistant",
        "content": answer,
        "formula_reference_id": (
            response_payload.get("formula_reference_id", "")
            if display_formula and f"$$\n{display_formula}\n$$" in answer else ""
        ),
        "voice_kind": _voice_kind_for_tutor_response(
            response_payload,
            student_intent=student_intent,
            active_source_task=active_source_task,
            runtime_directive=runtime_directive,
            answer_is_correct=answer_is_correct,
            answer_text=answer,
        ),
        "teaching_approach_used": str(
            response_payload.get("teaching_approach_used") or ""
        ).strip()[:160],
        "needs_visual": needs_visual,
        "visual_type": visual_type,
        "visual_data": visual_data,
        "visual_variant_id": visual_plan.get("visual_variant_id", ""),
        "measurement": visual_plan.get("measurement"),
        "visual_representation_hint": tutor_visual_representation,
        "visual_summary": visual_plan.get("visual_summary", ""),
        "visual_problem_text": visual_user_text,
        "reason": visual_plan.get("reason", ""),
        "reveals_answer": visual_plan.get("reveals_answer", False),
        "context_used": context_used,
        "generated_by": visual_plan.get(
            "generated_by",
            "",
        ),
        "visual_id": visual_plan.get(
            "visual_id",
        ),
        "representation_type": visual_plan.get(
            "representation_type",
            "none",
        ),
        "template": visual_plan.get("template"),
        "source_resolver": visual_plan.get(
            "source_resolver",
        ),
        "quality_gate": visual_plan.get(
            "quality_gate",
            {},
        ),
        "runtime_directive": dict(runtime_directive),
        "prerequisite_context_switched": bool(
            prerequisite_context_switched
        ),
        "grade_scope": {
            "status": scope_result.get("scope_status"),
            "confidence": scope_result.get("confidence"),
            "reason": scope_result.get("reason"),
            "notice_shown": bool(grade_scope_notice),
        },
    }

    # Deterministic visuals are rendered only when the chat history is displayed.
    # Keep the timing key for existing latency logs, but do not pre-render here.
    timings["visual_validate"] = 0.0
  

    _attach_free_grade(assistant_message, response_payload.get("free_grade_state"),
                       response_payload.get("free_grade_outcome"))
    st.session_state.chat_history.append(
        assistant_message
    )
    st.session_state["_reply_turn"]["committed"] = True
    if "free_problem_completed" in assistant_message:
        st.session_state.problem_solved = assistant_message["free_problem_completed"]
    _reply_turn_stage("reply_committed")

    # The reviewed workflow owns scaffold progression. In
    # curriculum_grounding.apply_workflow_outcome(), a transition advances the
    # stored hint level only when the reviewed next step has
    # counts_as_procedural_hint=true. Student intent itself does not decide the
    # level.
    returned_learning_state = response_payload.get("learning_state")

    if (
        active_source_task
        and isinstance(returned_learning_state, dict)
        and returned_learning_state.get("hint_level") is not None
        and not change_visual_request
    ):
        st.session_state.hint_level = min(
            max(int(returned_learning_state.get("hint_level") or 0), 0),
            5,
        )
    elif (
        counted_as_support_request
        and isinstance(active_source_task, dict)
        and bool(response_payload.get("fallback_vocabulary_gate_used"))
    ):
        # Legacy/fallback Course Mode has no reviewed learning_workflow to
        # advance hint_level for us. Once the approved vocabulary gate has
        # been shown, move the lightweight support level to 1 so the next
        # "I don't know", "what does that mean?", or hint request is handled
        # naturally instead of replaying the exact same vocabulary gate.
        st.session_state.hint_level = max(current_hint_level, 1)
    elif (
        counted_as_support_request
        and isinstance(active_source_task, dict)
        and active_source_task.get("_is_prerequisite_remediation")
    ):
        # Prerequisite remediation has a DB-authored five-level hint ladder but
        # may not yet have a separate learning_workflow row. Progress the
        # support counter only after an authentic support request.
        st.session_state.hint_level = min(
            current_hint_level + 1,
            5,
        )
    elif counted_as_support_request and not active_source_task:
        # General/untracked math has no reviewed workflow, so retain the legacy
        # lightweight progression only in that mode.
        st.session_state.hint_level = min(
            current_hint_level + 1,
            3,
        )
    else:
        st.session_state.hint_level = current_hint_level

    retrieval_matches = retrieval.get("matches", []) or []
    retrieval_context = str(retrieval.get("context", "") or "").strip()
    retrieval_method = str(
        retrieval.get("retrieval_method")
        or retrieval.get("method")
        or ""
    ).lower()

    should_update_curriculum_evidence = bool(
        retrieval_matches
        or (
            retrieval_context
            and not retrieval_method.startswith("skipped")
        )
    )

    if active_source_task:
        # The selected approved task remains the evidence source even when a
        # free-text retrieval has no lexical match for a Spanish/Chinese or
        # natural-language follow-up.
        st.session_state.curriculum_evidence = _source_task_evidence(
            active_source_task,
            retrieval,
        )
    elif should_update_curriculum_evidence:
        st.session_state.curriculum_evidence = retrieval

    # -----------------------------
    # Signal extraction
    # -----------------------------
    t0 = time.perf_counter()

    _reply_turn_stage("signals_and_learning_record")
    use_fast_signals = os.getenv(
        "MATHBRIDGE_FAST_SIGNALS",
        "1"
    ) == "1"

    if use_fast_signals:
        signals = _fast_signals_from_turn(
            user_text=user_text,
            response_payload=response_payload,
            retrieval=retrieval,
            current_hint_level=current_hint_level,
            is_answer_attempt_turn=is_answer_attempt_turn,
            counted_as_support_request=counted_as_support_request,
        )
    else:
        student_record = load_student(student_id)

        signals = extract_signals(
            st.session_state.chat_history,
            curriculum_context=retrieval.get("context", ""),
            prior_signals_history=student_record.get("signals_history", []),
            current_problem=st.session_state.get("current_problem_text", "") or user_text,
            context_profile=get_context_profile(student_record),
        )

    # Persist a compact student-turn record together with the existing learning
    # signals. This gives Parent/Teacher reports a durable history of what the
    # learner actually asked without storing the full tutor conversation in
    # student_sessions.
    signals["student_message"] = str(user_text or "").strip()
    signals["problem_text"] = str(
        st.session_state.get("current_problem_text") or user_text or ""
    ).strip()
    signals["student_intent"] = str(
        response_payload.get("student_intent") or ""
    ).strip()
    signals["turn_type"] = str(
        response_payload.get("turn_type") or ""
    ).strip()

    # Carry the Tutor's committed decision into the same durable turn as the
    # problem and learning signals. Later views must not grade it a second time.
    outcome = response_payload.get("free_grade_outcome")
    if outcome:
        signals["grading_outcome"] = outcome
        parts = (response_payload.get("free_grade_state") or {}).get("parts") or []
        signals["part_statuses"] = [p["status"] for p in parts if isinstance(p, dict) and p.get("status")]
    elif approved_validation.get("handled") and approved_validation.get("is_answer_attempt"):
        if approved_validation.get("task_complete") is True:
            signals["grading_outcome"] = "complete"
        elif approved_validation.get("is_correct") is not None:
            signals["grading_outcome"] = "incomplete"

    st.session_state.signals = signals

    if signals.get("concept"):
        st.session_state.current_topic = signals["concept"]

    guest = _proposal_guest_record(student_id)
    if guest is not None:
        # Proposal visitors share views within one browser session only. Do not
        # put anonymous work into the roster, student memory or assessment tables.
        # Capture the prompt actually displayed with this turn's evidence.
        _, _, next_step = _split_instruction_for_visual(assistant_message.get("content", ""))
        if not next_step and outcome in {"incomplete", "step", "clarify"}:
            feedback = assistant_message.get("content") or ""
            english = re.split(r"\n+(?:中文|Español):", feedback, maxsplit=1)[0].strip()
            if english.endswith(("?", "？")):
                next_step = english
        signals["displayed_prompt"] = next_step
        signals["example_interest"] = next(iter(guest.get("context_profile", {}).get("interests") or []), "")
        guest["current_signals"] = signals
        guest["signals_history"].append({
            **signals, "turn_type": turn_type, "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds")
        })
        _reply_turn_stage("complete")
        st.rerun()
        return

    update_signals(student_id, signals)
    if (
        active_source_task
        and approved_validation.get("handled")
        and approved_validation.get("is_answer_attempt")
    ):
        if is_practice_template_task(active_source_task):
            record_practice_template_attempt(
                student_id=student_id,
                task=active_source_task,
                response=user_text,
                validation=approved_validation.get(
                    "raw_result",
                    {},
                ),
                hint_level=current_hint_level,
            )

        elif approved_validation.get("is_correct") is not None:
            record_source_task_answer_evidence(
                student_id=student_id,
                source_task=active_source_task,
                is_correct=bool(
                    approved_validation.get("is_correct")
                ),
                hint_level=current_hint_level,
                strategy=student_intent or turn_type,
                answer_status=approved_validation.get("answer_status", "not_yet_validated"),
                matched_relationship_ids=approved_validation.get("raw_result", {}).get("matched_relationship_ids"),
                explanation_quality=approved_validation.get("raw_result", {}).get("explanation_quality", "not_yet_validated"),
                gap_summary=approved_validation.get("gap_summary"),
            )

    # A Random Mode exact-task bridge may persist the same auditable evidence
    # because the tutor actually ran that approved task's validator. A
    # micro-skill-only match is deliberately NOT written as source-task
    # evidence because it is not the same approved problem.
    random_bridge_for_evidence = dict(
        st.session_state.get("random_curriculum_bridge", {}) or {}
    )
    if (
        not active_source_task
        and random_bridge_for_evidence.get("matched")
        and random_bridge_for_evidence.get("match_type") == "exact_task"
        and response_payload.get("curriculum_exact_validation_handled")
        and response_payload.get("is_answer_attempt")
        and isinstance(random_bridge_for_evidence.get("task"), dict)
        and random_bridge_for_evidence.get("task")
    ):
        record_source_task_answer_evidence(
            student_id=student_id,
            source_task=dict(random_bridge_for_evidence.get("task") or {}),
            is_correct=bool(response_payload.get("is_correct_answer")),
            hint_level=current_hint_level,
            strategy=f"random_mode::{student_intent or turn_type}",
        )

    _auto_update_learning_record(
        student_id,
        signals,
        is_answer_attempt=is_answer_attempt_turn,
    )

    timings["signal_extraction"] = time.perf_counter() - t0

    # -----------------------------
    # Save state
    # -----------------------------
    t0 = time.perf_counter()

    _reply_turn_stage("save_session")
    _save_student_session_state(student_id)

    timings["save_state"] = time.perf_counter() - t0

    timings["total"] = time.perf_counter() - total_start

    timed_sum = sum(
        value
        for key, value in timings.items()
        if key != "total"
    )

    timings["unaccounted"] = max(
        0.0,
        timings["total"] - timed_sum,
    )

    timings["is_answer_attempt"] = 1.0 if response_payload.get("is_answer_attempt") else 0.0
    timings["is_correct_answer"] = 1.0 if response_payload.get("is_correct_answer") else 0.0
    st.session_state.last_timings = dict(timings)
    print("TIMINGS:", timings)

    _reply_turn_stage("complete")
    st.rerun()


def _stable_turn_fingerprint(student_id: str, signals: dict) -> str:
    payload = {
        "student_id": student_id,
        "chat_tail": st.session_state.get("chat_history", [])[-4:],
        "signals": signals or {},
        "current_problem_text": st.session_state.get("current_problem_text", ""),
    }
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)


def _auto_update_learning_record(
    student_id: str,
    signals: dict,
    *,
    is_answer_attempt: bool = False,
) -> None:
    """Update durable learning reports after one tutor turn.

    Mastery is evidence-driven:
    - asking a new question is not mastery evidence;
    - hint / visual / explanation requests are support evidence, not mastery;
    - only an actual answer attempt may enter the generic Random Mode mastery
      updater;
    - approved Course Mode tasks continue to use their released validator /
      evidence path instead of the generic mastery updater.

    Weekly summary persistence remains unchanged.
    """
    chat_history = st.session_state.get("chat_history", []) or []

    if not chat_history or not isinstance(signals, dict) or not signals:
        return

    fingerprint = _stable_turn_fingerprint(student_id, signals)
    if st.session_state.get("last_auto_saved_fingerprint") == fingerprint:
        return

    try:
        if (
            is_answer_attempt
            and not st.session_state.get("active_source_task_id")
        ):
            update_mastery(student_id, signals)

        update_weekly_summary(student_id)

        st.session_state.session_saved = True
        st.session_state.last_auto_saved_fingerprint = fingerprint
        st.session_state.autosave_status = ""
        st.session_state.autosave_error = ""

    except Exception as exc:
        st.session_state.autosave_status = ""
        st.session_state.autosave_error = repr(exc)
        print("LEARNING STATE UPDATE ERROR:", repr(exc), flush=True)

def _record_student_page_session_start(student_id: str) -> None:
    """Record one lightweight session/login event per browser session.

    This intentionally does not store chat history, signals, answers, or tutor content.
    For exact authentication-login logging, move this call into ui/login.py later.
    """
    sid = str(student_id or "").strip()
    if not sid:
        return

    key = f"student_login_event_recorded::{sid}"
    if st.session_state.get(key):
        return

    try:
        save_session(
            sid,
            {
                "event_type": "student_login",
                "login_time_utc": datetime.now(timezone.utc).isoformat(),
                "role": st.session_state.get("role", "Student"),
                "username": st.session_state.get("username") or sid,
                "source": "student_page",
            },
        )
        st.session_state[key] = True
    except Exception as exc:
        print("SESSION LOGIN LOG ERROR:", repr(exc), flush=True)

def _end_session():
    student_id = st.session_state.active_student_id

    chat_history = st.session_state.get(
        "chat_history",
        [],
    )
    signals = st.session_state.get(
        "signals",
        {},
    )
    if os.getenv("MATHBRIDGE_FAST_SIGNALS", "1") == "1":
        student_record = load_student(student_id)

        signals = extract_signals(
            chat_history,
            curriculum_context=st.session_state.get(
                "curriculum_evidence",
                {},
            ).get("context", ""),
            prior_signals_history=student_record.get(
                "signals_history",
                [],
            ),
            current_problem=st.session_state.get("current_problem_text", ""),
            context_profile=get_context_profile(student_record),
        )

    st.session_state.signals = signals
    update_signals(student_id, signals)

    if not chat_history:
        st.warning(
            "There is no conversation to save yet."
        )
        return

    if not signals:
        st.warning(
            "No learning signals are available yet. "
            "Please complete at least one tutoring interaction."
        )
        return

    if st.session_state.get("session_saved"):
        st.info(
            "This session has already been saved."
        )
        return

    mastery_update = update_mastery(
        student_id,
        signals,
    )

    save_session(
        student_id,
        {
            "topic": signals.get(
                "concept",
                "Not recorded",
            ),
            "engagement": signals.get(
                "engagement",
                "Not recorded",
            ),
            "signals": signals,
            "chat_history": chat_history,
            "mastery_update": mastery_update,
        },
    )

    update_weekly_summary(student_id)

    st.session_state.session_saved = True

    _save_student_session_state(student_id)

    if mastery_update.get("updated"):
        st.success(
            f"Session saved for {student_id.capitalize()}. "
            f"{mastery_update['skill']}: "
            f"{mastery_update['old_score']}% → "
            f"{mastery_update['new_score']}% "
            f"({float(mastery_update['delta']):+g})"
        )
    else:
        st.success(
            f"Session saved for {student_id.capitalize()}. "
            "No mastery category matched the detected concept."
        )


def _start_new_session():
    student_id = st.session_state.active_student_id

    # An explicit new session must not resurrect a stopped turn from the old one.
    st.session_state.pop("_submitted_chat_turn", None)
    st.session_state.pop("_reply_turn", None)
    st.session_state.pop("_reply_interruption", None)

    st.session_state.chat_history = []
    st.session_state.signals = {}
    st.session_state.curriculum_evidence = {}
    st.session_state.session_saved = False
    st.session_state.hint_level = 0
    st.session_state.current_problem_text = ""
    st.session_state.problem_solved = False
    st.session_state.context_used = {}
    st.session_state.support_request_count = 0
    st.session_state.active_source_task_id = ""
    st.session_state.active_source_task_micro_skill_id = ""
    st.session_state.active_source_task_payload = {}
    st.session_state.seen_source_task_ids = []
    st.session_state.personalized_problem_active = False
    st.session_state.personalized_problem_text = ""
    st.session_state.personalized_problem_source_task_id = ""
    st.session_state.personalized_problem_context = ""
    st.session_state.prerequisite_remediation_active = False
    st.session_state.prerequisite_remediation_micro_skill_id = ""
    st.session_state.prerequisite_remediation_task_payload = {}
    st.session_state.prerequisite_return_target_micro_skill_id = ""
    st.session_state.prerequisite_runtime_directive = {}
    st.session_state.prerequisite_return_anchor = {}
    st.session_state.prerequisite_remediation_phase = ""
    st.session_state.prerequisite_remediation_stack = []
    st.session_state.prerequisite_pending_lower_probe = {}
    st.session_state.task_learning_states = {}
    st.session_state.voice_auto_read_seen = {}
    st.session_state.voice_accessibility_events = []
    st.session_state.voice_use_count = 0
    st.session_state.voice_used = False
    _save_student_session_state(student_id)

    st.rerun()



def _render_context_used():
    student_id = st.session_state.get("active_student_id", "alex")

    try:
        student = load_student(student_id)
    except Exception:
        student = {}

    context_used = st.session_state.get("context_used") or summarize_context_used(
        student,
        current_problem=st.session_state.get("current_problem_text", ""),
    )

    st.markdown("**Context Used**")

    rows = [
        ("Learner context", context_used.get("learner_context", "—")),
        ("Problem context", context_used.get("problem_context", "—")),
        ("Context source", context_used.get("context_source", "—")),
        ("Real-life context", context_used.get("real_life_context", "—")),
        (
            "Learner preferences available",
            context_used.get("learner_preferences_available", "—"),
        ),
        ("Curriculum context", context_used.get("curriculum_context", "—")),
        ("Learning needs", context_used.get("learning_needs", "—")),
        ("Learning state", context_used.get("learning_state", "—")),
        ("Visual context", context_used.get("visual_context", "—")),
        (
            "Personalization decision",
            context_used.get("personalization_decision", "—"),
        ),
    ]

    for label, value in rows:
        st.caption(f"{label}: {value}")

    st.divider()

def _format_hint_usage(value) -> str:
    text = str(value or "")
    match = re.search(r"\d+", text)

    count = int(match.group(0)) if match else 0

    if count == 1:
        return "1 time used"

    return f"{count} times used"



def _render_skill_diagnosis(signals: dict) -> None:
    diagnosis = signals.get("skill_diagnosis") or {}

    if not isinstance(diagnosis, dict) or not diagnosis:
        return

    if diagnosis.get("diagnosis_source") == "approved_runtime":
        st.markdown("**Structured Learning State**")

        rows = [
            ("Target micro-skill", diagnosis.get("target_skill")),
            ("Evidence state", diagnosis.get("evidence_state")),
            ("Answer status", diagnosis.get("answer_status")),
            ("Learning outcome", diagnosis.get("learning_outcome")),
            ("Possible misconception", diagnosis.get("possible_misconception_id")),
            ("Confirmed misconception", diagnosis.get("confirmed_misconception_id")),
        ]

        for label, value in rows:
            if value:
                st.caption(f"{label}: {value}")

        evidence = diagnosis.get("evidence") or []
        if evidence:
            with st.expander("Runtime evidence", expanded=False):
                for item in evidence[:4]:
                    st.caption(str(item))

        st.divider()
        return

    st.markdown("**Skill Diagnosis**")

    display_rows = [
        ("Target skill", diagnosis.get("target_skill")),
        ("Mastery judgment", diagnosis.get("mastery_judgment")),
        ("Confidence", diagnosis.get("confidence")),
        ("Next diagnostic question", diagnosis.get("next_diagnostic_question")),
        ("Teacher note", diagnosis.get("teacher_note")),
    ]

    for label, value in display_rows:
        if value:
            st.caption(f"{label}: {value}")

    missing = diagnosis.get("missing_prerequisite_skills") or []
    if missing:
        st.caption("Missing prerequisite skills: " + "; ".join(str(item) for item in missing[:4]))

    misconceptions = diagnosis.get("possible_misconceptions") or []
    if misconceptions:
        st.caption("Possible misconceptions: " + "; ".join(str(item) for item in misconceptions[:4]))

    evidence = diagnosis.get("evidence") or []
    if evidence:
        with st.expander("Diagnosis evidence", expanded=False):
            for item in evidence[:4]:
                st.caption(str(item))

    st.divider()



def _free_mode_welcome_copy(language: str) -> tuple[str, str]:
    """UI-only welcome copy for an empty Free Mode chat."""
    mode = str(language or "English").strip()

    english_title = "How can I help with math today?"
    english_body = (
        "You can ask me to explain something from class, review a math concept, "
        "work through a problem with you, or answer any math question."
    )

    chinese_title = "今天数学上有什么需要我帮忙的吗？"
    chinese_body = (
        "你可以让我讲一个课堂知识点、复习一个数学概念、陪你一起做题，"
        "或者直接问任何数学问题。"
    )

    spanish_title = "¿Cómo puedo ayudarte con matemáticas hoy?"
    spanish_body = (
        "Puedes pedirme que explique algo de clase, repasar un concepto, "
        "resolver un problema contigo o responder cualquier pregunta de matemáticas."
    )

    if mode == "Chinese":
        return chinese_title, chinese_body
    if mode == "Spanish":
        return spanish_title, spanish_body
    if mode == "English/Chinese":
        return (
            english_title,
            english_body + "\n\n" + f"**中文：** {chinese_title} {chinese_body}",
        )
    if mode == "English/Spanish":
        return (
            english_title,
            english_body + "\n\n" + f"**Español:** {spanish_title} {spanish_body}",
        )

    return english_title, english_body


def _render_signals():
    signals = st.session_state.get(
        "signals",
        {},
    )

    st.caption(
        "Signals captured from the session:"
    )

    rows = [
        (
            "Concept",
            signals.get(
                "concept",
                "No current session",
            ),
        ),
        (
            "Possible misconception",
            signals.get("misconception") or "—",
        ),
        (
            "Hint usage",
            _format_hint_usage(
                signals.get(
                    "hints_used",
                    "0 ",
                ),
            ),
        ),
       
    
        (
            "Engagement",
            signals.get(
                "engagement",
                "Starting session",
            ),
        ),
        (
            "Next support",
            signals.get("next_support") or "—",
        ),
    ]

    for label, value in rows:
        st.markdown(f"**{label}**")
        st.caption(str(value))
        st.divider()

    _render_skill_diagnosis(signals)


    _render_context_used()

    if os.getenv("DEBUG_TIMING", "0") == "1":

        timings = st.session_state.get("last_timings", {})

        if not timings:
            st.caption("No timing data yet. Send one student message first.")
        else:
            ordered_names = [
                "total",
                "tutor_chain",
                "tutor_total",
                "tutor_retrieval",
                "tutor_answer_evaluator",
                "tutor_answer_evaluator_skipped",
                "tutor_answer_evaluator_llm_fallback",
                "tutor_hint_agent",
                "tutor_tutor_llm",
                "visual_plan",
                "visual_validate",
                "signal_extraction",
                "save_state",
                "preprocess",
                "unaccounted",
                "similar_problem",
                "solved_guard",
                "is_answer_attempt",
                "is_correct_answer",
                "tutor_has_current_problem",
                "tutor_force_answer_attempt",
                "tutor_answer_evaluator_not_answer",
            ]

            for name in ordered_names:
                if name in timings:
                    st.caption(f"{name}: {timings[name]:.2f}s")

        st.divider()
def _shorten_text(text: str, max_chars: int = 260) -> str:
    text = " ".join(str(text or "").split())

    if len(text) <= max_chars:
        return text

    return text[:max_chars].rstrip() + "..."

def _clean_grounding_excerpt(text: str, max_chars: int = 220) -> str:
    """
    Clean raw curriculum excerpts before showing them in the right panel.

    This only cleans display artifacts:
    - bullet-list hyphens like "- 180 is..."
    - LaTeX fragments like \\underline{\\hspace{1in}}
    - repeated separators
    - very noisy symbol-heavy fragments

    It does NOT change retrieval, scoring, or matching.
    """
    cleaned = " ".join(str(text or "").split())

    if not cleaned:
        return ""

    # Drop separator clutter from extracted curriculum files.
    cleaned = re.sub(r"=+", " ", cleaned)

    # Remove common LaTeX commands but keep readable words/numbers.
    cleaned = re.sub(
        r"\\[a-zA-Z]+\*?(?:\[[^\]]*\])?(?:\{[^{}]*\})?",
        " ",
        cleaned,
    )

    # Remove leftover braces from LaTeX fragments.
    cleaned = cleaned.replace("{", " ").replace("}", " ")

    # Remove image-description fragments if they appear in raw curriculum text.
    cleaned = re.sub(
        r"\[image description:[^\]]*\]",
        " ",
        cleaned,
        flags=re.IGNORECASE,
    )

    # Remove bullet hyphens like "- 180 is..." but keep real negatives like "-2".
    cleaned = re.sub(
        r"(^|\s)-\s+(?=[A-Za-z0-9])",
        r"\1",
        cleaned,
    )

    # Remove bullet dots if extracted as "• text".
    cleaned = re.sub(
        r"(^|\s)[•]\s+",
        r"\1",
        cleaned,
    )

    cleaned = re.sub(r"\s+", " ", cleaned).strip(" -;:,.")

    if not cleaned:
        return ""

    # If the excerpt is mostly symbols/numbers, it is not readable enough
    # for the right-side curriculum panel.
    letters = len(re.findall(r"[A-Za-z]", cleaned))
    symbols = len(re.findall(r"[^A-Za-z0-9\s.,;:!?'-]", cleaned))

    if len(cleaned) >= 40:
        letter_ratio = letters / max(len(cleaned), 1)

        if letter_ratio < 0.35 or symbols > 18:
            return ""

    return _shorten_text(cleaned, max_chars=max_chars)


def _current_detected_concept() -> str:
    signals = st.session_state.get("signals", {}) or {}
    return str(signals.get("concept") or "").lower()






def _is_relevant_grounding(match: dict) -> bool:
    """
    UI-level quality gate.

    Hide weak or pedagogically mismatched curriculum references.
    The grounding panel should not force a lesson if retrieval confidence is low.
    """
    concept = _current_detected_concept()

    score = match.get(
        "similarity",
        match.get("score", None),
    )

    # Do not show low-confidence grounding as if it were useful.
    if isinstance(score, (int, float)) and score < 0.28:
        return False

    source = str(match.get("source", "")).lower()
    excerpt = str(match.get("excerpt", "")).lower()
    text = f"{source} {excerpt}"
    text = text.replace("_", " ").replace("-", " ")
    # If the current problem is not about fractions, do not show fraction-only
# curriculum lessons in the main grounding panel.
    if not _problem_mentions_fraction():
        fraction_only_terms = (
            "unit fraction",
            "unit fractions",
            "non unit fraction",
            "non unit fractions",
            "fraction of a group",
            "fractional length",
            "dividing by unit and non unit fractions",
            "dividing fractions",
            "divide fractions",
            "fraction division",
            "multiply by reciprocal",
            "reciprocal",
        )
        
        if any(term in text for term in fraction_only_terms):
            return False


    # Whole-number division / equal-sharing / measurement-division.
    if "division with whole numbers" in concept or "whole number" in concept:
        allowed_terms = (
            "meaning of division",
            "meanings of division",
            "division situation",
            "division situations",
            "how many groups",
            "how much in each group",
            "equal group",
            "equal groups",
            "each group",
            "shared equally",
            "quotient",
            "groups of",
            "size of each group",
        )

        blocked_terms = (
            "fraction of a group",
            "unit fraction",
            "unit fractions",
            "non unit fraction",
            "non unit fractions",
            "dividing by unit and non unit fractions",
            "dividing fractions",
            "divide fractions",
            "fraction division",
            "multiply by reciprocal",
            "reciprocal",
            "fractional length",
            "triangle",
            "prism",
            "volume",
            "decimal",
        )

        if any(term in text for term in blocked_terms):
            return False

        return any(term in text for term in allowed_terms)

    if "unit rate" in concept:
        allowed_terms = (
            "unit rate",
            "rate",
            "per one",
            "per hour",
            "per item",
            "for each",
            "how much in each",
        )
        return any(term in text for term in allowed_terms)

    if "fraction" in concept and "division" in concept:
        blocked_terms = (
            "volume",
            "prism",
            "triangle",
        )
        return not any(term in text for term in blocked_terms)

    return True


def _infer_grounding_focus(source: str, excerpt: str) -> str:
    text = f"{source} {excerpt}".lower()
    concept = _current_detected_concept()

    if _problem_is_measurement_division():
        if "how many groups" in text or "number of groups" in text:
            return (
                "Understanding measurement division: finding how many groups "
                "can be made when the group size is known."
            )

        return (
            "Supporting measurement-division reasoning: the total amount and "
            "group size are known, and the unknown is the number of groups."
        )

    if "division with whole numbers" in concept or "whole number" in concept:
        if "how much in each group" in text or "each group" in text:
            return "Understanding equal sharing: finding how many items go in one group."

        if "meaning" in text and "division" in text:
            return "Interpreting the division situation before calculating."

        if "how many groups" in text or "number of groups" in text:
            return (
                "Related division model: reasoning about groups. "
                "This is supporting context, but the current problem asks for the amount in each group."
            )

        return "Supporting whole-number division reasoning."

    if "unit rate" in concept:
        return "Finding an amount per one unit."

    if "fraction" in concept and "division" in concept:
        return "Connecting division reasoning with fraction models."

    if "ratio" in concept:
        return "Using ratios to compare two quantities."

    return "Closest available curriculum context for the current math question."


def _clean_source_name(source: str) -> str:
    source = str(source or "Unknown source")
    source = source.replace(".txt", "")
    source = source.replace("grade6_unit4_", "")
    source = source.replace("grade6_", "")
    source = source.replace("lesson", "Lesson ")
    source = source.replace("_", " ")
    source = source.replace("-", " ")
    source = " ".join(source.split())
    return source.title()

def _stable_json(data: dict) -> str:
    return json.dumps(
        data or {},
        sort_keys=True,
        ensure_ascii=False,
        default=str,
    )


@st.cache_data(ttl=600, show_spinner=False)
def _cached_grounding_panel(
    current_problem: str,
    detected_concept: str,
    evidence_json: str,
) -> dict:
    evidence = json.loads(evidence_json)

    return generate_grounding_panel(
        current_problem=current_problem,
        detected_concept=detected_concept,
        retrieval_evidence=evidence,
    )

def _confidence_from_score(score) -> str:
    if not isinstance(score, (int, float)):
        return "moderate"

    if score < 0.28:
        return "low"

    if score < 0.45:
        return "moderate"

    return "high"


def _direct_grounding_panel(evidence: dict) -> dict:
    matches = evidence.get("matches", []) or []
    selected = []

    for match in matches:
        if not _is_relevant_grounding(match):
            continue

        source = match.get("source", "Unknown source")
        excerpt = match.get("excerpt", "")
        score = match.get(
            "dense_similarity",
            match.get(
                "similarity",
                match.get("score", None),
            ),
        )
        if isinstance(score, (int, float)) and score < 0.45:
            continue


        selected.append(
            {
                "source": source,
                "score": score,
                "confidence": _confidence_from_score(score),
                "focus": _infer_grounding_focus(
                    source=source,
                    excerpt=excerpt,
                ),
                "why_this_matches": _clean_grounding_excerpt(
                    excerpt,
                    max_chars=220,
                ),
            }
        )

        if len(selected) >= 2:
            break

    if not selected:
        return {
            "generated_by": "Direct Retrieval Display",
            "overall_status": "no_alignment",
            "message": (
                "No high-confidence curriculum reference matched this turn. "
                "Raw retrieved candidates are available below."
            ),
            "selected_references": [],
            "retrieval_method": evidence.get(
                "retrieval_method",
                "unknown",
            ),
        }

    return {
        "generated_by": "Direct Retrieval Display",
        "overall_status": "strong_alignment",
        "message": (
            "Here are curriculum references selected directly from retrieval "
            "for faster demo performance."
        ),
        "selected_references": selected,
        "retrieval_method": evidence.get(
            "retrieval_method",
            "unknown",
        ),
    }



def _render_curriculum_evidence():
    evidence = st.session_state.get("curriculum_evidence", {}) or {}
    matches = evidence.get("matches", [])

    st.subheader("Curriculum Grounding")
    source_task = evidence.get("source_task")
    if isinstance(source_task, dict):
        # This branch is intentionally independent of free-text retrieval.
        # The selected task is already an approved curriculum source, so a
        # multilingual follow-up must never display "no source matched."
        st.caption("Using the selected teacher-approved task for this conversation.")
        st.markdown(
            f"**{source_task.get('canonical_title') or 'Reviewed class task'}**"
        )
        micro_skill = str(source_task.get("micro_skill_id") or "").strip()
        if micro_skill:
            st.caption(f"Micro-skill: {micro_skill}")
        return

    st.caption("Curriculum references selected from retrieval evidence.")

    if not matches:
        st.info("No curriculum source matched the latest message yet.")
        return

    signals = st.session_state.get("signals", {}) or {}
    detected_concept = str(signals.get("concept") or "")

    current_problem = str(
        st.session_state.get("current_problem_text", "")
    )

    use_grounding_agent = os.getenv(
        "MATHBRIDGE_USE_GROUNDING_AGENT",
        "0",
    ) == "1"

    if use_grounding_agent:
        evidence_json = _stable_json(evidence)

        grounding = _cached_grounding_panel(
            current_problem=current_problem,
            detected_concept=detected_concept,
            evidence_json=evidence_json,
        )
    else:
        grounding = _direct_grounding_panel(evidence)

    method = (
        evidence.get("retrieval_method")
        or evidence.get("method")
        or grounding.get("retrieval_method")
        or "unknown"
    )

    st.markdown(f"**Retrieval method:** {method}")
    st.caption(
        f"Grounding generated by: "
        f"{grounding.get('generated_by', 'Direct Retrieval Display')}"
    )

    status = grounding.get("overall_status", "weak_alignment")
    message = grounding.get("message", "")

    if status == "no_alignment":
        st.warning(message)

        with st.expander("Show raw retrieved candidates", expanded=False):
            for index, match in enumerate(matches[:3], start=1):
                source = _clean_source_name(
                    match.get("source", "Unknown source")
                )
                score = match.get(
                    "dense_similarity",
                    match.get(
                        "similarity",
                        match.get("score", None),
                    ),
                )

                if isinstance(score, (int, float)):
                    score_text = f"{score:.3f}"
                else:
                    score_text = "—"

                st.markdown(f"**{index}. {source}**")
                st.caption(f"Raw retrieval score: {score_text}")

        return

    if status == "weak_alignment":
        st.info(message)
    else:
        st.success(message)

    selected = grounding.get("selected_references", [])

    for index, item in enumerate(selected[:2], start=1):
        source = _clean_source_name(
            item.get("source", "Unknown source")
        )
        confidence = item.get("confidence", "moderate")
        focus = item.get("focus", "")
        why = item.get("why_this_matches", "")
        score = item.get("score", None)

        with st.container(border=True):
            st.markdown(f"**{index}. {source}**")

            if isinstance(score, (int, float)):
                st.caption(
                    f"Confidence: {confidence} · score {score:.3f}"
                )
            else:
                st.caption(f"Confidence: {confidence}")

            st.markdown("**Focus**")
            st.write(focus)

            if why:
                st.markdown("**Why this matches**")
                st.write(why)

    st.caption(
        "Note: curriculum grounding is selected from retrieved curriculum "
        "context; it is not the final answer source."
    )
