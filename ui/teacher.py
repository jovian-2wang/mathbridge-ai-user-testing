import json
import re
from pathlib import Path

import streamlit as st

from ai.insights import generate_teacher_insights, teacher_report_plain_text
from ai.diagnostic_agent import classify_persisted_skill_state
from ai.contextualization import get_context_profile
from ai.staar_question_matcher import (
    StaarMatcherError,
    official_practice_form,
    recommend_staar_for_learning_state,
)
from ai.curriculum_repository import CurriculumRepositoryError
from ai.source_task_repository import (
    get_runtime_micro_skills,
    get_runtime_student_learning_evidence,
)
from memory.student_memory import load_student, list_student_ids


EXCLUDED_STUDENT_IDS = {"demo_users", "skill_buckets"}


def _format_delta(value) -> str:
    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return str(value or "0")

    if numeric.is_integer():
        return f"{int(numeric):+d}"

    return f"{numeric:+.1f}"


def _fallback_student_display_name(student_id: str) -> str:
    """Readable fallback without loading the student's full memory."""
    sid = str(student_id or "").strip()
    match = re.fullmatch(r"student(\d+)", sid, flags=re.IGNORECASE)
    if match:
        return f"Student {int(match.group(1)):02d}"
    return sid.replace("_", " ").replace("-", " ").title() or "Student"


@st.cache_data(show_spinner=False, ttl=60)
def _cached_teacher_student_directory() -> list[dict]:
    """Return lightweight roster metadata for the Teacher selector.

    Important concurrency boundary:
    - list_student_ids() gets the roster IDs.
    - demo_users.json is used only as lightweight account metadata when present.
    - load_student() is intentionally NOT called here.

    The full student record is loaded only after one student is selected.
    """
    visible_ids = [
        str(student_id).strip()
        for student_id in list_student_ids()
        if str(student_id).strip()
        and str(student_id).strip() not in EXCLUDED_STUDENT_IDS
    ]

    display_by_student_id: dict[str, str] = {}

    # Lightweight account metadata only. Do not read every student memory row
    # just to show names in the dropdown.
    candidate_paths = [
        Path("data/memory/demo_users.json"),
        Path(__file__).resolve().parents[1] / "data" / "memory" / "demo_users.json",
    ]

    for path in candidate_paths:
        try:
            if not path.exists():
                continue
            raw = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:
            print("TEACHER ROSTER METADATA READ ERROR:", repr(exc), flush=True)
            continue

        users = raw.get("users") if isinstance(raw, dict) and isinstance(raw.get("users"), dict) else raw
        if not isinstance(users, dict):
            continue

        for username, record in users.items():
            if not isinstance(record, dict):
                continue

            role = str(record.get("role") or "").strip().casefold()
            if role and role != "student":
                continue

            memory_file = str(
                record.get("memory_file")
                or record.get("student_file")
                or ""
            ).strip()

            if memory_file.lower().endswith(".json"):
                student_id = memory_file[:-5]
            else:
                student_id = (
                    str(record.get("student_id") or "").strip()
                    or memory_file
                    or str(username or "").strip()
                )

            if not student_id:
                continue

            display_name = str(
                record.get("display_name")
                or record.get("name")
                or ""
            ).strip()

            if display_name:
                display_by_student_id[student_id] = display_name

        # Stop after the first valid account metadata file.
        break

    return [
        {
            "student_id": student_id,
            "display_name": (
                display_by_student_id.get(student_id)
                or _fallback_student_display_name(student_id)
            ),
        }
        for student_id in visible_ids
    ]


def get_visible_student_ids():
    """Compatibility helper for callers that still need only IDs."""
    return [
        item["student_id"]
        for item in _cached_teacher_student_directory()
    ]


@st.cache_data(show_spinner=False, ttl=600)
def _cached_teacher_insights(student_json: str) -> dict:
    return generate_teacher_insights(
        json.loads(student_json)
    )


def _student_json_for_agent(student: dict, plan_context: dict | None = None) -> str:
    """
    Cache key for the Teacher Insight Agent.

    Keep only fields needed for teacher-facing analysis so Streamlit reruns do
    not call the LLM unnecessarily.
    """
    compact = {
        "student_id": student.get("student_id"),
        "name": student.get("name"),
        "current_topic": student.get("current_topic"),
        "current_signals": student.get("current_signals") or {},
        "signals_history": (student.get("signals_history") or [])[-5:],
        "mastery": student.get("mastery") or {},
        "mastery_history": (student.get("mastery_history") or [])[-5:],
        "sessions": (student.get("sessions") or [])[-3:],
        "weekly_summary": student.get("weekly_summary") or {},
        "context_profile": get_context_profile(student),
    }

    # Include selection and evidence in the existing cache key. No extra read.
    if isinstance(plan_context, dict):
        compact["teacher_plan_context"] = plan_context
    compact["teacher_memory_revision"] = student.get("_storage_version")
    # Change only this report's cache key so old bilingual cards are not reused.
    compact["teacher_presentation"] = "english_plain_text_v1"

    return json.dumps(
        compact,
        ensure_ascii=False,
        sort_keys=True,
    )


def _safe_join(values, fallback: str = "—") -> str:
    if isinstance(values, str):
        values = [
            item.strip()
            for item in values.split(",")
            if item.strip()
        ]
    elif not isinstance(values, list):
        values = []

    cleaned = [
        str(item).strip()
        for item in values
        if str(item).strip()
    ]

    return ", ".join(cleaned) if cleaned else fallback


def _as_clean_list(value) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, tuple):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str) and value.strip():
        return [item.strip() for item in value.split(";") if item.strip()]
    return []


def _first_text(*values) -> str:
    for value in values:
        text = str(value or "").strip()
        if text:
            return text
    return ""


def _current_diagnosis(signals: dict) -> dict:
    diagnosis = signals.get("skill_diagnosis") or {}
    return diagnosis if isinstance(diagnosis, dict) else {}



def _collect_staar_recommendations(
    student: dict,
    signals: dict,
    diagnosis: dict,
) -> list:
    """Collect attached records, then fill from the approved STAAR matcher.

    Existing attached recommendations remain supported for backward
    compatibility. The new backend path reads only approved/runtime-enabled
    micro-skill -> STAAR records from Supabase.
    """
    containers = [
        diagnosis,
        signals,
        student.get("current_signals") or {},
        student,
    ]
    keys = (
        "recommended_staar_questions",
        "recommended_staar_practice",
        "staar_recommendations",
        "staar_questions",
        "recommended_questions",
    )

    recommendations = []
    seen = set()

    def add_item(item) -> None:
        if isinstance(item, dict):
            fingerprint = json.dumps(
                item,
                ensure_ascii=False,
                sort_keys=True,
                default=str,
            )
        else:
            fingerprint = str(item)

        if not fingerprint or fingerprint in seen:
            return

        seen.add(fingerprint)
        recommendations.append(item)

    # 1) Preserve any recommendation records already written into student data.
    for container in containers:
        if not isinstance(container, dict):
            continue
        for key in keys:
            value = container.get(key)
            if not value:
                continue
            items = value if isinstance(value, list) else [value]
            for item in items:
                add_item(item)

    # 2) Fill remaining slots from exact micro-skill -> approved STAAR matches.
    if len(recommendations) < 6:
        try:
            matched = recommend_staar_for_learning_state(
                student=student,
                signals=signals,
                diagnosis=diagnosis,
                limit=6 - len(recommendations),
            )
        except (StaarMatcherError, Exception) as exc:
            # STAAR recommendations are supplemental teacher support.
            # A read failure must never break the rest of Teacher Dashboard.
            print("STAAR MATCHER READ ERROR:", repr(exc), flush=True)
            matched = []

        for item in matched:
            add_item(item)

    return recommendations[:6]

def _render_staar_recommendation(item, index: int) -> None:
    if not isinstance(item, dict):
        with st.container(border=True):
            st.markdown(f"#### {index}. STAAR Practice")
            st.write(str(item))
        return

    year = _first_text(
        item.get("year"),
        item.get("test_year"),
        item.get("staar_year"),
    )
    grade = _first_text(
        item.get("grade"),
        item.get("grade_level"),
    )
    question_number = _first_text(
        item.get("question_number"),
        item.get("question"),
        item.get("item_number"),
        item.get("item_id"),
    )
    title = _first_text(
        item.get("title"),
        item.get("canonical_title"),
        item.get("label"),
    )

    if not title:
        pieces = []
        if year:
            pieces.append(f"{year} STAAR")
        else:
            pieces.append("STAAR")
        if grade:
            pieces.append(f"Grade {grade}")
        if question_number:
            pieces.append(f"Question {question_number}")
        title = " — ".join(pieces)

    with st.container(border=True):
        st.markdown(f"#### {index}. {title}")

        meta = []
        teks = _first_text(
            item.get("teks"),
            item.get("standard"),
            item.get("student_expectation"),
        )
        skill_label = _first_text(
            item.get("micro_skill_label"),
            item.get("skill_label"),
            item.get("canonical_name"),
        )

        if teks:
            meta.append(f"TEKS: {teks}")
        if skill_label:
            meta.append(f"Skill: {skill_label}")

        if meta:
            st.caption(" · ".join(meta))

        reason = _first_text(
            item.get("reason"),
            item.get("rationale"),
            item.get("why_recommended"),
            item.get("recommendation_reason"),
        )
        question_text = _first_text(
            item.get("question_text"),
            item.get("prompt"),
        )
        task_summary = _first_text(item.get("task_summary"))

        if question_text:
            st.write(question_text)
            choices = item.get("choices") or item.get("options") or []
            if isinstance(choices, dict):
                for label, value in choices.items():
                    if isinstance(value, str):
                        st.write(f"{label}. {value}")
            elif isinstance(choices, list):
                for choice in choices:
                    if isinstance(choice, str):
                        st.write(choice)
                    elif isinstance(choice, dict) and choice.get("text"):
                        st.write(_first_text(choice.get("label")), choice["text"])

        source_url = _first_text(item.get("source_url"))
        form = official_practice_form(source_url)
        if form:
            if question_number:
                st.caption(f"Find question {question_number} in the official test form.")
            st.link_button("Open official practice questions", form)
        elif not question_text:
            st.caption("The question text and practice form are unavailable for this item.")

        if reason or task_summary or (source_url and source_url != form):
            with st.expander("Teacher reference", expanded=False):
                if task_summary:
                    st.write(task_summary)
                if reason:
                    st.write(reason)
                if source_url and source_url != form:
                    st.link_button("Open source reference", source_url)




def _progress_item_timestamp(item: dict) -> str:
    candidates = []

    evidence = item.get("evidence_summary")
    if isinstance(evidence, dict):
        value = str(evidence.get("latest_at") or "").strip()
        if value:
            candidates.append(value)

    source_signals = item.get("source_signals")
    if isinstance(source_signals, dict):
        value = str(source_signals.get("timestamp") or "").strip()
        if value:
            candidates.append(value)

    for record in item.get("structured_records") or []:
        if not isinstance(record, dict):
            continue
        value = str(record.get("timestamp") or "").strip()
        if value:
            candidates.append(value)

    for row in item.get("evidence_rows") or []:
        if not isinstance(row, dict):
            continue
        value = str(row.get("created_at") or "").strip()
        if value:
            candidates.append(value)

    return max(candidates) if candidates else ""


def _grounded_staar_progress_item(
    *,
    student_id: str,
    progress: list[dict],
) -> dict | None:
    """Choose a persisted micro-skill for STAAR without inventing one.

    Priority:
    1. the teacher's current Skill Progress dropdown selection;
    2. the most recently persisted structured micro-skill;
    3. the only available structured micro-skill, when there is exactly one.
    """
    if not progress:
        return None

    selector_key = f"teacher_database_micro_skill_selector_{student_id}"
    selected_id = str(st.session_state.get(selector_key) or "").strip()

    if selected_id:
        selected = next(
            (
                item
                for item in progress
                if item.get("micro_skill_id") == selected_id
            ),
            None,
        )
        if selected is not None:
            return selected

    timestamped = [
        item
        for item in progress
        if _progress_item_timestamp(item)
    ]
    if timestamped:
        return max(
            timestamped,
            key=_progress_item_timestamp,
        )

    if len(progress) == 1:
        return progress[0]

    return None


def _render_grounded_historical_staar(
    *,
    student_id: str,
    student: dict,
    progress: list[dict],
) -> None:
    """Keep STAAR visible even when the latest chat turn is unstructured."""
    staar_item = _grounded_staar_progress_item(
        student_id=student_id,
        progress=progress,
    )

    st.markdown("### Recommended STAAR Practice")

    if staar_item is None:
        st.info(
            "STAAR recommendations are still available in the Ratio STAAR Bank, "
            "but this student does not yet have a saved course skill selected "
            "for matching."
        )
        return

    label = str(staar_item.get("label") or "").strip()
    source_signals = staar_item.get("source_signals")
    source_signals = (
        source_signals
        if isinstance(source_signals, dict)
        else {}
    )
    diagnosis = staar_item.get("diagnosis")
    diagnosis = diagnosis if isinstance(diagnosis, dict) else {}

    st.caption(
        "Matched from the student's saved skill"
        + (f": {label}" if label else "")
        + "."
    )

    staar_items = _collect_staar_recommendations(
        student,
        source_signals,
        diagnosis,
    )

    if staar_items:
        for index, item in enumerate(staar_items, start=1):
            _render_staar_recommendation(item, index)
    else:
        st.info(
            "No approved STAAR items are currently mapped to this saved skill. "
            "The Ratio STAAR Bank itself is still available."
        )



def _select_teacher_plan_progress(
    *, student_id: str, signals: dict, progress: list[dict],
) -> dict | None:
    """Resolve one persisted skill for the plan, insights, and progress selector."""
    if not progress:
        return None
    key = f"teacher_database_micro_skill_selector_{student_id}"
    requested = str(st.session_state.get(key) or "").strip()
    by_id = {str(item.get("micro_skill_id") or ""): item for item in progress}
    if requested in by_id:
        return by_id[requested]
    current_id = _structured_micro_skill_id(signals)
    if current_id in by_id:
        return by_id[current_id]
    historical = _grounded_staar_progress_item(student_id=student_id, progress=progress)
    # All candidates are persisted records, never an inferred concept-to-skill map.
    return historical if historical is not None else progress[0]


def _teacher_plan_context(
    *, student_id: str, student: dict, signals: dict, selected: dict | None,
) -> dict:
    """Build read-only insight context from the already-collected progress row."""
    history = [item for item in student.get("signals_history") or [] if isinstance(item, dict)]
    latest = signals if signals else (history[-1] if history else {})
    latest_topic = _first_text(latest.get("concept"), student.get("current_topic"))
    context = {
        "student_id": student_id,
        "mode": "course" if selected is not None else "general",
        "latest_topic": latest_topic,
        "history_count": len(history),
        "has_learning_activity": bool(signals or history or student.get("sessions")),
        "selected_micro_skill_id": "",
        "learning_focus": latest_topic,
        "status": "Not linked to a reviewed course skill",
        "status_reason": "",
        "evidence_summary": {},
        "diagnosis": {},
        "prerequisite_grade": "",
        "source_signals": dict(latest),
        "recent_skill_records": history[-5:],
        "evidence_records": [],
        "historical_selection": False,
    }
    if selected is None:
        return context
    skill_id = str(selected.get("micro_skill_id") or "")
    focus = _first_text(selected.get("label"), "The selected course skill")
    if focus == skill_id:
        focus = "The selected course skill"
    context.update({
        "has_learning_activity": True,
        "selected_micro_skill_id": skill_id,
        "learning_focus": focus,
        "status": selected.get("status") or "",
        "status_reason": selected.get("status_reason") or "",
        "evidence_summary": dict(selected.get("evidence_summary") or {}),
        "diagnosis": dict(selected.get("diagnosis") or {}),
        "prerequisite_grade": selected.get("prerequisite_grade") or "",
        "source_signals": dict(selected.get("source_signals") or {}),
        "recent_skill_records": [
            dict(record) for record in (selected.get("structured_records") or [])[-5:]
            if isinstance(record, dict)
        ],
        "evidence_records": [
            {key: record.get(key) for key in (
                "id", "student_id", "micro_skill_id", "source_task_id",
                "created_at", "correctness", "hint_level", "vocabulary_support_needed",
            ) if key in record}
            for record in (selected.get("evidence_rows") or [])[-5:]
            if isinstance(record, dict)
        ],
        "historical_selection": skill_id != _structured_micro_skill_id(signals),
    })
    return context


def _render_general_teacher_plan(
    *, student_id: str, student: dict, signals: dict, teacher_insights: dict,
) -> None:
    """Keep dashboard sections visible without inventing course-skill evidence.

    Reuse the already-loaded student snapshot. A missing structured skill changes
    what can be reported, not whether the rest of the dashboard is rendered.
    """
    context = _teacher_plan_context(
        student_id=student_id, student=student, signals=signals, selected=None,
    )
    st.subheader("General Teacher Plan")
    if not context["has_learning_activity"]:
        st.info("No saved tutoring activity is available for this student yet.")
    st.caption(
        "Based on saved tutoring activity, not a reviewed course-skill assessment. "
        "No mastery, prerequisite-gap, or STAAR-alignment claim is made here."
    )
    st.write(f"**Latest saved topic:** {context['learning_focus'] or 'Not recorded'}")
    latest = context["source_signals"]
    message = _first_text(latest.get("student_message"))
    if message:
        st.write(f"**Latest saved student question or response:** {message}")
    support = _first_text(latest.get("next_support"))
    if support:
        st.write(f"**Latest recorded support:** {support}")

    # Preserve the course dashboard's section structure. Unknown is not a
    # negative diagnosis, and a topic label is not an approved skill mapping.
    st.markdown("### Skill Path")
    p1, p2, p3 = st.columns(3)
    with p1:
        with st.container(border=True):
            st.markdown("#### Course Skill")
            st.write("Not yet linked to a reviewed course skill.")
            st.caption("The saved topic above is not a validated course-skill assignment.")
    with p2:
        with st.container(border=True):
            st.markdown("#### Math 5 Prerequisite")
            st.write("Not established from the available course-skill evidence.")
    with p3:
        with st.container(border=True):
            st.markdown("#### Math 4 Foundation")
            st.write("Not established from the available course-skill evidence.")

    st.markdown("### Evidence")
    with st.container(border=True):
        st.metric("Saved tutoring records", context["history_count"])
        st.write("**Evidence source:** Saved tutoring activity")
        st.caption(
            "This count describes saved activity, not validated course-task "
            "attempts. Course-task correctness, independence, and mastery "
            "cannot be inferred from this count."
        )

        # Show persisted questions/support, not invented scores or diagnostic IDs.
        history = [
            item for item in student.get("signals_history") or []
            if isinstance(item, dict)
        ]
        recent = history[-5:] if history else ([latest] if latest else [])
        with st.expander("Recent Learning Activity", expanded=False):
            shown = False
            for record in reversed(recent):
                question = _first_text(record.get("student_message"))
                topic = _first_text(record.get("concept"))
                next_support = _first_text(record.get("next_support"))
                timestamp = _first_text(record.get("timestamp"))
                if not any((question, topic, next_support, timestamp)):
                    continue
                shown = True
                with st.container(border=True):
                    if timestamp:
                        st.caption(timestamp)
                    if topic:
                        st.write(f"**Saved topic:** {topic}")
                    if question:
                        st.write(f"**Student question or response:** {question}")
                    if next_support:
                        st.write(f"**Recorded support:** {next_support}")
            if not shown:
                st.caption("No readable question or support record has been saved yet.")

    _render_teacher_action_cards(teacher_insights)
    grouping = _first_text(teacher_insights.get("small_grouping"))
    watch = _first_text(teacher_insights.get("watch_for"))
    if grouping or watch:
        g1, g2 = st.columns(2)
        with g1:
            if grouping:
                with st.container(border=True):
                    st.markdown("#### Differentiation / Grouping")
                    st.text(teacher_report_plain_text(grouping))
        with g2:
            if watch:
                with st.container(border=True):
                    st.markdown("#### Watch Next")
                    st.text(teacher_report_plain_text(watch))

    st.markdown("### Recommended STAAR Practice")
    st.info(
        "Automatic STAAR matching is not available for this student yet because "
        "no reviewed course-skill link is saved. No match has been inferred from "
        "the topic alone."
    )


def _render_teacher_action_cards(teacher_insights: dict) -> None:
    st.markdown("### Recommended Teacher Action")

    recommendation_items = (
        teacher_insights.get("action_plan")
        if isinstance(teacher_insights.get("action_plan"), list)
        else []
    )
    recommendation_by_title = {
        str(item.get("title") or "").strip().casefold(): str(
            item.get("body") or ""
        ).strip()
        for item in recommendation_items
        if isinstance(item, dict)
    }

    teach_next = _first_text(
        recommendation_by_title.get("teach next"),
        "No next instructional content has been generated yet.",
    )
    ask_next = _first_text(
        recommendation_by_title.get("ask next"),
        "No aligned comprehension-check question has been generated yet.",
    )
    mini_practice = _first_text(
        recommendation_by_title.get("mini practice"),
        "No aligned mini-practice sequence has been generated yet.",
    )

    a1, a2, a3 = st.columns(3)

    with a1:
        with st.container(border=True):
            st.markdown("#### Teach Next")
            st.text(teacher_report_plain_text(teach_next))

    with a2:
        with st.container(border=True):
            st.markdown("#### Ask Next")
            st.text(teacher_report_plain_text(ask_next))

    with a3:
        with st.container(border=True):
            st.markdown("#### Mini Practice")
            st.text(teacher_report_plain_text(mini_practice))

    if teacher_insights.get("generated_by") == "Fallback teacher summary":
        st.caption(
            "AI recommendations are currently unavailable. These are provisional "
            "suggestions based on the displayed learning record."
        )


def _render_instructional_level_and_staar_plan(
    *,
    student_id: str,
    student: dict,
    signals: dict,
    teacher_insights: dict,
    progress: list[dict] | None = None,
    selected_progress: dict | None = None,
) -> None:
    if progress is None:
        progress = _collect_database_micro_skill_progress(
            student_id=student_id, student=student, signals=signals,
        )
    current = selected_progress
    if current is None:
        current = _select_teacher_plan_progress(
            student_id=student_id, signals=signals, progress=progress,
        )
    if current is None:
        _render_general_teacher_plan(
            student_id=student_id, student=student, signals=signals,
            teacher_insights=teacher_insights,
        )
        return

    latest_turn_has_structured_skill = (
        str(current.get("micro_skill_id") or "") == _structured_micro_skill_id(signals)
    )
    st.subheader("Current Learning Level & Teacher Plan")
    st.caption(
        "Uses the same selected course skill and recorded evidence as the "
        "Skill Progress Overview and teacher recommendations."
    )
    if not latest_turn_has_structured_skill:
        st.info(
            "This plan uses the selected saved course skill. The student's latest "
            "conversation may cover a different topic; it does not replace this skill's evidence."
        )

    # Use the persisted signals that belong to THIS displayed micro-skill.
    # This prevents the latest unstructured chat turn from overwriting Teacher
    # actions or STAAR matching for the selected/recent structured skill.
    signals_for_current = current.get("source_signals")
    signals_for_current = (
        dict(signals_for_current) if isinstance(signals_for_current, dict) else {}
    )
    signals_for_current.setdefault("micro_skill_id", current["micro_skill_id"])

    target_label = current["label"]
    status = current["status"]
    evidence_summary = current["evidence_summary"]
    current_diagnosis = current["diagnosis"]
    prerequisite_grade = current["prerequisite_grade"]

    # Human-readable target only. The internal ID remains available to the
    # matcher/runtime but is intentionally not shown as the teacher-facing name.
    c1, c2, c3, c4 = st.columns(4)

    with c1:
        with st.container(border=True):
            st.caption("Grade 6 Target Skill")
            st.markdown(f"### {target_label}")

    with c2:
        with st.container(border=True):
            st.caption("Current Diagnosis")
            status_reason = str(current.get("status_reason") or "").strip()
            st.markdown(
                f"### {status}"
                + (f" ({status_reason})" if status_reason else "")
            )

    with c3:
        with st.container(border=True):
            st.caption("Recorded Learning Evidence")

            if evidence_summary["attempts"] > 0:
                st.markdown(
                    f"### {evidence_summary['attempts']} attempt"
                    f"{'' if evidence_summary['attempts'] == 1 else 's'}"
                )
                st.caption(
                    f"{evidence_summary['correct']} correct · "
                    f"{evidence_summary['incorrect']} incorrect · "
                    f"{evidence_summary.get('partial', 0)} partial"
                )
            elif evidence_summary["tutoring_turns"] > 0:
                st.markdown(
                    f"### {evidence_summary['tutoring_turns']} tutoring turn"
                    f"{'' if evidence_summary['tutoring_turns'] == 1 else 's'}"
                )
                st.caption(
                    "Structured learning activity is saved; no validated "
                    "source-task attempt is recorded yet."
                )
            else:
                st.markdown("### No structured evidence yet")
                st.caption(
                    "No validated attempt or structured micro-skill turn has "
                    "been persisted for this skill."
                )

    with c4:
        with st.container(border=True):
            st.caption("Independent / Supported")

            if evidence_summary["attempts"] > 0:
                st.markdown(
                    f"### {evidence_summary['independent_correct']} "
                    "independent correct"
                )
                st.caption(
                    f"{evidence_summary['supported']} supported interaction"
                    f"{'' if evidence_summary['supported'] == 1 else 's'}"
                )
            elif evidence_summary["tutoring_turns"] > 0:
                st.markdown(
                    f"### {evidence_summary['supported']} supported interaction"
                    f"{'' if evidence_summary['supported'] == 1 else 's'}"
                )
                st.caption(
                    "Correct/incorrect counts are shown only when an explicit "
                    "answer outcome was persisted."
                )
            else:
                st.markdown("### —")
                st.caption("No independence evidence recorded yet.")

    # -----------------------------------------------------------------
    # Skill Path: no fixed "Prerequisite check / support" placeholders.
    # Display only what is actually recorded.
    # -----------------------------------------------------------------
    st.markdown("### Skill Path")
    p1, p2, p3 = st.columns(3)

    missing = _as_clean_list(
        current_diagnosis.get("missing_prerequisite_skills")
    )

    grade5_items = [
        item
        for item in missing
        if (
            "grade 5" in item.casefold()
            or "math 5" in item.casefold()
            or item.casefold().startswith("g5.")
        )
    ]
    grade4_items = [
        item
        for item in missing
        if (
            "grade 4" in item.casefold()
            or "math 4" in item.casefold()
            or item.casefold().startswith("g4.")
        )
    ]

    with p1:
        with st.container(border=True):
            st.markdown("#### Grade 6 Target")
            st.write(target_label)
            status_reason = str(current.get("status_reason") or "").strip()
            st.caption(
                status + (f" ({status_reason})" if status_reason else "")
            )

    with p2:
        with st.container(border=True):
            st.markdown("#### Math 5 Prerequisite")
            if prerequisite_grade == "5":
                if grade5_items:
                    for item in grade5_items[:3]:
                        st.write(item)
                else:
                    st.write(
                        "A Math 5 prerequisite gap is recorded, but the exact "
                        "skill name is not available in the saved diagnosis."
                    )
                st.caption("Prerequisite gap recorded")
            else:
                st.write("No Math 5 prerequisite gap is currently recorded.")
                st.caption("No confirmed Math 5 gap")

    with p3:
        with st.container(border=True):
            st.markdown("#### Math 4 Foundation")
            if prerequisite_grade == "4":
                if grade4_items:
                    for item in grade4_items[:3]:
                        st.write(item)
                else:
                    st.write(
                        "A Math 4 foundation gap is recorded, but the exact "
                        "skill name is not available in the saved diagnosis."
                    )
                st.caption("Foundation gap recorded")
            else:
                st.write("No Math 4 foundation gap is currently recorded.")
                st.caption("No confirmed Math 4 gap")

    # -----------------------------------------------------------------
    # Evidence: display actual persisted database evidence, not generic
    # fixed diagnosis labels.
    # -----------------------------------------------------------------
    st.markdown("### Evidence")
    with st.container(border=True):
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("Explicit attempts", evidence_summary["attempts"])
        e2.metric("Correct", evidence_summary["correct"])
        e3.metric("Incorrect", evidence_summary["incorrect"])
        e4.metric(
            "Structured tutoring turns",
            evidence_summary["tutoring_turns"],
        )

        st.write(
            f"**Independent correct:** "
            f"{evidence_summary['independent_correct']}"
        )
        st.write(
            f"**Supported interactions:** "
            f"{evidence_summary['supported']}"
        )

        source_label = {
            "validated_source_task": "Validated course-task attempts",
            "structured_runtime_memory": "Saved structured learning evidence",
            "structured_signal_history": "Saved tutoring history",
            "none": "No structured evidence yet",
        }.get(
            evidence_summary.get("source"),
            "Saved learning evidence",
        )

        st.write(f"**Evidence source:** {source_label}")

        if evidence_summary["latest_at"]:
            st.write(
                f"**Latest recorded evidence:** "
                f"{evidence_summary['latest_at']}"
            )

        status_reason = str(current.get("status_reason") or "").strip()
        st.write(f"**Current learning status:** {status}")
        if status_reason:
            st.write(f"**Why:** {status_reason}")

        if missing:
            st.markdown("**Recorded prerequisite evidence:**")
            for item in missing[:5]:
                st.markdown(f"- {item}")

    # -----------------------------------------------------------------
    # Teacher Recommendation layer:
    # diagnosis/evidence are inputs; these three cards are the resulting
    # instructional plan, not direct copies of diagnosis fields.
    # -----------------------------------------------------------------
    _render_teacher_action_cards(teacher_insights)

    small_grouping = (
        _first_text(teacher_insights.get("small_grouping"))
        if current is not None
        else ""
    )
    watch_for = (
        _first_text(teacher_insights.get("watch_for"))
        if current is not None
        else ""
    )
    if small_grouping or watch_for:
        x1, x2 = st.columns(2)
        with x1:
            if small_grouping:
                with st.container(border=True):
                    st.markdown("#### Differentiation / Grouping")
                    st.text(teacher_report_plain_text(small_grouping))
        with x2:
            if watch_for:
                with st.container(border=True):
                    st.markdown("#### Watch Next")
                    st.text(teacher_report_plain_text(watch_for))

    if missing:
        with st.container(border=True):
            st.markdown("#### Prerequisite Skills to Prioritize")
            for item in missing[:5]:
                st.markdown(f"- {item}")

    st.markdown("### Recommended STAAR Practice")
    staar_items = _collect_staar_recommendations(
        student,
        signals_for_current,
        current_diagnosis,
    )

    if staar_items:
        for index, item in enumerate(staar_items, start=1):
            _render_staar_recommendation(item, index)
    else:
        st.info(
            "No approved STAAR items are currently mapped to this student's "
            "structured Grade 6 micro-skill. The dashboard will not invent a "
            "STAAR year, item number, or skill match."
        )



def _structured_micro_skill_id(signals: dict) -> str:
    diagnosis = _current_diagnosis(signals)
    return _first_text(
        diagnosis.get("micro_skill_id"),
        diagnosis.get("target_micro_skill_id"),
        signals.get("micro_skill_id"),
        signals.get("target_micro_skill_id"),
    )


def _latest_diagnosis_records_by_micro_skill(
    student: dict,
    current_signals: dict,
) -> dict[str, dict]:
    """Use the latest persisted diagnosis for every observed micro-skill."""
    result: dict[str, dict] = {}

    candidates = []
    if isinstance(current_signals, dict) and current_signals:
        candidates.append(current_signals)

    # Newest first so the first record for a skill wins.
    history = student.get("signals_history") or []
    candidates.extend(
        reversed([item for item in history if isinstance(item, dict)])
    )

    for record in candidates:
        mid = _structured_micro_skill_id(record)
        if not mid or mid in result:
            continue
        diagnosis = _current_diagnosis(record)
        result[mid] = {
            "signals": record,
            "diagnosis": diagnosis,
        }

    return result


def _exact_prerequisite_grade(diagnosis: dict) -> str:
    """Return only an explicitly recorded Math 4 / Math 5 prerequisite grade.

    The Teacher UI must not guess a lower grade from generic support language.
    """
    explicit_values = [
        diagnosis.get("diagnosed_instructional_grade"),
        diagnosis.get("instructional_grade"),
        diagnosis.get("current_instructional_grade"),
        diagnosis.get("prerequisite_grade"),
        diagnosis.get("grade_level_of_gap"),
        diagnosis.get("prerequisite_micro_skill_id"),
        diagnosis.get("fallback_prerequisite_micro_skill_id"),
    ]

    for value in explicit_values:
        text = str(value or "").strip().casefold()
        if not text:
            continue
        if "grade 4" in text or "math 4" in text or text.startswith("g4."):
            return "4"
        if "grade 5" in text or "math 5" in text or text.startswith("g5."):
            return "5"

    # Existing diagnosis may store exact prerequisite IDs in the missing-skill
    # list.  Use them only when the grade is explicit in the persisted value.
    for value in _as_clean_list(
        diagnosis.get("missing_prerequisite_skills")
    ):
        text = str(value or "").strip().casefold()
        if "grade 4" in text or "math 4" in text or text.startswith("g4."):
            return "4"
        if "grade 5" in text or "math 5" in text or text.startswith("g5."):
            return "5"

    return ""


@st.cache_data(show_spinner=False, ttl=60)
def _cached_student_micro_skill_evidence(
    student_id: str,
) -> list[dict]:
    return get_runtime_student_learning_evidence(
        student_id=student_id,
        limit=500,
    )


@st.cache_data(show_spinner=False, ttl=600)
def _cached_micro_skill_catalog(
    micro_skill_ids: tuple[str, ...],
) -> list[dict]:
    return get_runtime_micro_skills(micro_skill_ids)


def _teacher_answer_outcome(record: dict, diagnosis: dict | None = None) -> str:
    """Read persisted answer evidence; never infer correctness from prose."""
    diagnosis = diagnosis or {}
    intent = str(record.get("student_intent") or record.get("turn_type") or "").casefold()
    if intent in {"request_hint", "concept_question", "visual_support", "language_support"}:
        return "none"
    gap = record.get("gap_summary") or diagnosis.get("gap_summary") or {}
    if isinstance(gap, dict) and gap:
        if gap.get("turn_has_evidence") is False:
            return "none"
        if gap.get("task_complete") is True and not gap.get("contradicted_actions"):
            return "correct"
        if gap.get("satisfied_actions"):
            return "partial"
        if gap.get("contradicted_actions"):
            return "incorrect"
        return "none"
    status = str(diagnosis.get("answer_status") or record.get("answer_status") or "").casefold()
    if status == "correct_partial":
        return "partial"
    if status in {"correct", "validated_correct", "complete_correct"}:
        return "correct"
    if status in {"incorrect", "validated_incorrect"}:
        return "incorrect"
    if status in {"no_evidence", "irrelevant"}:
        return "none"
    if record.get("correctness") is True:
        return "correct"
    if record.get("correctness") is False:
        return "incorrect"
    return "none"


def _evidence_summary(rows: list[dict]) -> dict:
    """Summarize source-task records without promoting partial evidence."""
    outcomes = [_teacher_answer_outcome(row) for row in rows]
    supported = [int(row.get("hint_level") or 0) > 0
                 or bool(row.get("vocabulary_support_needed")) for row in rows]
    return {
        "attempts": sum(outcome != "none" for outcome in outcomes),
        "correct": outcomes.count("correct"),
        "incorrect": outcomes.count("incorrect"),
        "partial": outcomes.count("partial"),
        "supported": sum(supported),
        "independent_correct": sum(outcome == "correct" and not support
                                   for outcome, support in zip(outcomes, supported)),
        "latest_at": max((str(row.get("created_at") or "") for row in rows), default=""),
        "tutoring_turns": 0,
        "source": "validated_source_task" if rows else "none",
    }


def _structured_signal_records_for_skill(
    *,
    student: dict,
    current_signals: dict,
    micro_skill_id: str,
) -> list[dict]:
    """Return persisted structured tutoring turns for one micro-skill.

    This does NOT map old generic concept strings into a micro-skill. A record
    is included only when the runtime actually persisted the same structured
    micro_skill_id / target_micro_skill_id.
    """
    target = str(micro_skill_id or "").strip()
    if not target:
        return []

    records: list[dict] = []
    seen = set()

    candidates = []
    if isinstance(current_signals, dict) and current_signals:
        candidates.append(current_signals)

    candidates.extend(
        item
        for item in (student.get("signals_history") or [])
        if isinstance(item, dict)
    )

    for record in candidates:
        if _structured_micro_skill_id(record) != target:
            continue

        fingerprint = (
            str(record.get("timestamp") or ""),
            str(record.get("student_message") or ""),
            str(record.get("turn_type") or ""),
            str(record.get("student_intent") or ""),
        )
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        records.append(record)

    return records


def _diagnosis_runtime_counts(diagnosis: dict) -> dict:
    """Read cumulative counts already persisted by the structured runtime."""
    if not isinstance(diagnosis, dict):
        return {
            "correct": 0,
            "incorrect": 0,
            "supported": 0,
            "independent_correct": 0,
            "has_runtime_counts": False,
        }

    independent = int(
        diagnosis.get("independent_correct_count") or 0
    )
    supported_correct = int(
        diagnosis.get("supported_correct_count") or 0
    )
    incorrect = int(
        diagnosis.get("incorrect_count") or 0
    )
    support_used = int(
        diagnosis.get("support_used_count") or 0
    )

    has_runtime_counts = any(
        value > 0
        for value in (
            independent,
            supported_correct,
            incorrect,
            support_used,
        )
    )

    return {
        "correct": independent + supported_correct,
        "incorrect": incorrect,
        "supported": support_used,
        "independent_correct": independent,
        "has_runtime_counts": has_runtime_counts,
    }


def _history_attempt_counts(records: list[dict]) -> dict:
    """Count explicit old/new outcomes, without counting a Hint as an answer."""
    result = dict(explicit_attempts=0, correct=0, incorrect=0, partial=0,
                  supported=0, independent_correct=0, latest_at="")
    for record in records:
        result["latest_at"] = max(result["latest_at"], str(record.get("timestamp") or ""))
        outcome = _teacher_answer_outcome(record, _current_diagnosis(record))
        try:
            hints = int(str(record.get("hints_used", "")).split()[0])
        except (ValueError, IndexError):
            hints = None
        support = bool((hints is not None and hints > 0) or record.get("vocabulary_support_needed"))
        result["supported"] += int(support)
        if outcome != "none":
            result["explicit_attempts"] += 1
            result[outcome] += 1
            if outcome == "correct" and hints == 0 and not support:
                result["independent_correct"] += 1
    return result


def _combined_evidence_summary(
    *,
    evidence_rows: list[dict],
    diagnosis: dict,
    structured_records: list[dict],
) -> dict:
    """Use the strongest persisted evidence available without inventing data.

    Priority:
    1. learning_evidence_events for exact validated/source-task attempts;
    2. structured runtime cumulative counts saved in student_memory;
    3. explicit answer outcomes in structured signals_history.

    ``tutoring_turns`` is always shown separately so Free Mode activity does not
    get falsely presented as a validated source-task attempt.
    """
    db_summary = _evidence_summary(evidence_rows)
    tutoring_turns = len(structured_records)

    if db_summary["attempts"] > 0:
        db_summary["tutoring_turns"] = tutoring_turns
        db_summary["source"] = "validated_source_task"
        return db_summary

    runtime = _diagnosis_runtime_counts(diagnosis)
    history = _history_attempt_counts(structured_records)

    if runtime["has_runtime_counts"]:
        attempts = (
            runtime["correct"]
            + runtime["incorrect"]
        )
        return {
            "attempts": attempts,
            "correct": runtime["correct"],
            "incorrect": runtime["incorrect"],
            "partial": 0,  # Runtime totals do not expose a separate partial count.
            "supported": runtime["supported"],
            "independent_correct": runtime["independent_correct"],
            "latest_at": history["latest_at"],
            "tutoring_turns": tutoring_turns,
            "source": "structured_runtime_memory",
        }

    return {
        "attempts": history["explicit_attempts"],
        "correct": history["correct"],
        "incorrect": history["incorrect"],
        "partial": history["partial"],
        "supported": history["supported"],
        "independent_correct": history["independent_correct"],
        "latest_at": history["latest_at"],
        "tutoring_turns": tutoring_turns,
        "source": (
            "structured_signal_history"
            if tutoring_turns
            else "none"
        ),
    }


def _collect_database_micro_skill_progress(
    *,
    student_id: str,
    student: dict,
    signals: dict,
) -> list[dict]:
    """Join three existing persisted sources without adding a new schema.

    1) learning_evidence_events -> actual student attempt evidence
    2) student_memory -> latest structured diagnosis per skill
    3) curriculum_micro_skills -> approved skill name/metadata
    """
    try:
        evidence_rows = _cached_student_micro_skill_evidence(student_id)
    except CurriculumRepositoryError as exc:
        print("MICRO-SKILL EVIDENCE READ ERROR:", repr(exc), flush=True)
        evidence_rows = []

    diagnosis_by_skill = _latest_diagnosis_records_by_micro_skill(
        student,
        signals,
    )

    evidence_by_skill: dict[str, list[dict]] = {}
    for row in evidence_rows:
        if not isinstance(row, dict):
            continue
        mid = str(row.get("micro_skill_id") or "").strip()
        if not mid:
            continue
        evidence_by_skill.setdefault(mid, []).append(row)

    micro_skill_ids = set(evidence_by_skill)
    micro_skill_ids.update(diagnosis_by_skill)

    if not micro_skill_ids:
        return []

    ordered_ids = tuple(sorted(micro_skill_ids))

    try:
        catalog_rows = _cached_micro_skill_catalog(ordered_ids)
    except CurriculumRepositoryError as exc:
        print("MICRO-SKILL CATALOG READ ERROR:", repr(exc), flush=True)
        catalog_rows = []

    catalog = {
        str(row.get("micro_skill_id") or "").strip(): row
        for row in catalog_rows
        if isinstance(row, dict)
        and str(row.get("micro_skill_id") or "").strip()
    }

    progress: list[dict] = []
    for mid in ordered_ids:
        diagnosis_record = diagnosis_by_skill.get(mid) or {}
        diagnosis = diagnosis_record.get("diagnosis")
        diagnosis = diagnosis if isinstance(diagnosis, dict) else {}
        rows = evidence_by_skill.get(mid, [])
        skill_record = catalog.get(mid) or {}

        label = _first_text(
            skill_record.get("micro_skill_label"),
            skill_record.get("label"),
            skill_record.get("canonical_name"),
            diagnosis.get("target_skill"),
            mid,
        )

        structured_records = _structured_signal_records_for_skill(
            student=student,
            current_signals=signals,
            micro_skill_id=mid,
        )

        evidence_summary = _combined_evidence_summary(
            evidence_rows=rows,
            diagnosis=diagnosis,
            structured_records=structured_records,
        )
        diagnosis_state = classify_persisted_skill_state(
            diagnosis,
            evidence_summary,
        )

        progress.append(
            {
                "micro_skill_id": mid,
                "label": label,
                "status": diagnosis_state["status"],
                "status_reason": diagnosis_state["reason"],
                "diagnosis": diagnosis,
                "source_signals": (
                    diagnosis_record.get("signals")
                    if isinstance(diagnosis_record.get("signals"), dict)
                    else {}
                ),
                "evidence_rows": rows,
                "structured_records": structured_records,
                "evidence_summary": evidence_summary,
                "prerequisite_grade": _exact_prerequisite_grade(diagnosis),
            }
        )

    # Presentation order only. This does NOT create or change status.
    # Explicit prerequisite gaps first; Mastered last as requested.
    status_rank = {
        "Missing Math 4 Foundation": 0,
        "Missing Math 5 Prerequisite": 1,
        "Needs Support": 2,
        "Needs More Evidence": 3,
        "Independent Evidence": 4,
        "Mastered": 9,
    }

    progress.sort(
        key=lambda item: (
            status_rank.get(item["status"], 5),
            item["micro_skill_id"],
        )
    )
    return progress


def _render_micro_skill_progress(
    *,
    student_id: str,
    student: dict,
    signals: dict,
    progress: list[dict] | None = None,
    selected_progress: dict | None = None,
) -> None:
    st.subheader("Skill Progress Overview")
    st.caption(
        "Skill progress is based on saved course evidence and the student's "
        "current learning status."
    )

    if progress is None:
        progress = _collect_database_micro_skill_progress(
            student_id=student_id, student=student, signals=signals,
        )

    if not progress:
        st.info(
            "No persisted curriculum micro-skill evidence is available for "
            "this student yet."
        )
        return

    # One dropdown only.  Its rows are actual student micro-skills from the DB,
    # sorted so Mastered is last rather than being the first fixed option.
    option_ids = [item["micro_skill_id"] for item in progress]
    display_lookup = {
        item["micro_skill_id"]: (
            f"{item['label']} — {item['status']}"
            + (
                f" ({item['status_reason']})"
                if str(item.get("status_reason") or "").strip()
                else ""
            )
        )
        for item in progress
    }

    selector_key = (
        f"teacher_database_micro_skill_selector_{student_id}"
    )

    # Defensive cleanup for a stale value from an earlier render of the same
    # student after their available micro-skill set changed.
    if (
        selector_key in st.session_state
        and st.session_state.get(selector_key) not in option_ids
    ):
        st.session_state.pop(selector_key, None)

    preferred = selected_progress or _select_teacher_plan_progress(
        student_id=student_id, signals=signals, progress=progress,
    )
    preferred_id = str((preferred or {}).get("micro_skill_id") or "")
    selected_id = st.selectbox(
        "Skill",
        options=option_ids,
        index=option_ids.index(preferred_id) if preferred_id in option_ids else 0,
        format_func=lambda mid: display_lookup.get(mid, mid),
        key=selector_key,
    )

    selected = next(
        (
            item
            for item in progress
            if item["micro_skill_id"] == selected_id
        ),
        None,
    )

    if selected is None:
        st.info(
            "This student's available skill records changed. "
            "Please choose a skill again."
        )
        return

    status_icon = {
        "Missing Math 4 Foundation": "🔴",
        "Missing Math 5 Prerequisite": "🟠",
        "Needs Support": "🟡",
        "Needs More Evidence": "🔎",
        "Independent Evidence": "🔵",
        "Mastered": "✅",
    }.get(selected["status"], "ℹ️")

    c1, c2 = st.columns(2)

    with c1:
        with st.container(border=True):
            st.caption("Skill")
            st.markdown(f"### {selected['label']}")

    with c2:
        with st.container(border=True):
            st.caption("Current learning status")
            selected_reason = str(
                selected.get("status_reason") or ""
            ).strip()
            st.markdown(
                f"### {status_icon} {selected['status']}"
                + (f" ({selected_reason})" if selected_reason else "")
            )

            grade = selected["prerequisite_grade"]
            if grade == "5":
                st.caption(
                    "Saved learning evidence identifies a Math 5 prerequisite gap."
                )
            elif grade == "4":
                st.caption(
                    "Saved learning evidence identifies a Math 4 foundation gap."
                )
            else:
                st.caption(
                    "No confirmed lower-grade prerequisite gap is currently recorded."
                )

    evidence = selected["evidence_summary"]

    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Explicit attempts", evidence["attempts"])
    e2.metric("Correct", evidence["correct"])
    e3.metric("Incorrect", evidence["incorrect"])
    e4.metric("Tutoring turns", evidence["tutoring_turns"])

    with st.expander("View learning evidence", expanded=False):
        st.write(
            f"**Independent correct:** {evidence['independent_correct']}"
        )
        st.write(
            f"**Supported interactions:** {evidence['supported']}"
        )
        evidence_source_label = {
            "validated_source_task": "Validated course-task attempts",
            "structured_runtime_memory": "Saved structured learning evidence",
            "structured_signal_history": "Saved tutoring history",
            "none": "No structured evidence yet",
        }.get(
            evidence.get("source"),
            "Saved learning evidence",
        )
        st.write(f"**Partial attempts:** {evidence.get('partial', 0)}")
        st.write(f"**Evidence source:** {evidence_source_label}")
        if evidence["latest_at"]:
            st.write(
                f"**Latest evidence:** {evidence['latest_at']}"
            )

        diagnosis = selected["diagnosis"]
        if diagnosis:
            current_judgment = _first_text(
                diagnosis.get("mastery_judgment"),
                diagnosis.get("evidence_state"),
                diagnosis.get("math_performance"),
                "Not yet classified",
            )
            st.write(
                f"**Saved diagnosis:** {current_judgment}"
            )

            missing = _as_clean_list(
                diagnosis.get("missing_prerequisite_skills")
            )
            if missing:
                st.markdown("**Recorded prerequisite evidence:**")
                for item in missing[:6]:
                    st.markdown(f"- {item}")



def _render_recent_learning_history(
    signals_history: list,
    mastery_history: list,
) -> None:
    with st.expander("Recent Learning History", expanded=False):
        st.caption(
            "Recent tutoring signals and mastery changes are grouped here so they do not "
            "repeat the current diagnosis on the main dashboard."
        )

        st.markdown("#### Recent Signals")
        if signals_history:
            for record in reversed(signals_history[-5:]):
                timestamp = record.get("timestamp", "Time not recorded")
                concept = record.get("concept", "Unknown concept")
                with st.container(border=True):
                    st.markdown(f"**{concept}**")
                    st.caption(timestamp)
                    misconception = record.get("misconception")
                    if misconception:
                        st.markdown(f"**Misconception:** {misconception}")
                    st.markdown(
                        f"**Hint usage:** {record.get('hints_used', 'Not recorded')}"
                    )
                    next_support = record.get("next_support")
                    if next_support:
                        st.markdown(f"**Next support:** {next_support}")
                    history_diagnosis = record.get("skill_diagnosis") or {}
                    if isinstance(history_diagnosis, dict) and history_diagnosis:
                        diagnosed_skill = history_diagnosis.get("target_skill")
                        if diagnosed_skill:
                            st.markdown(f"**Diagnosed skill:** {diagnosed_skill}")
        else:
            st.caption("No historical signals have been saved yet.")

        st.markdown("#### Recent Mastery Changes")
        if mastery_history:
            for update in reversed(mastery_history[-5:]):
                skill = update.get("skill", "Unknown skill")
                old_score = update.get("old_score", "—")
                new_score = update.get("new_score", "—")
                delta = update.get("delta", 0)
                timestamp = update.get("timestamp", "Time not recorded")
                evidence = update.get("evidence", [])

                with st.container(border=True):
                    st.markdown(
                        f"**{skill}: {old_score}% → {new_score}% "
                        f"({_format_delta(delta)})**"
                    )
                    st.caption(timestamp)
                    if evidence:
                        st.markdown("**Evidence used:**")
                        for item in evidence[:5]:
                            st.markdown(f"- {item}")
        else:
            st.caption("No mastery updates have been recorded yet.")


def render():
    student_directory = _cached_teacher_student_directory()

    if not student_directory:
        student_directory = [{
            "student_id": "alex",
            "display_name": "Alex",
        }]

    student_ids = [
        item["student_id"]
        for item in student_directory
    ]
    display_name_by_id = {
        item["student_id"]: item["display_name"]
        for item in student_directory
    }

    active_student_id = st.session_state.get("student_id", "alex")
    default_index = (
        student_ids.index(active_student_id)
        if active_student_id in student_ids
        else 0
    )

    selected_student_id = st.selectbox(
        "Select a student",
        options=student_ids,
        index=default_index,
        format_func=lambda student_id: (
            display_name_by_id.get(
                student_id,
                _fallback_student_display_name(student_id),
            )
        ),
        key="teacher_student_id",
    )

    # Concurrency boundary:
    # load exactly ONE full student record for this Teacher session.
    student_id = selected_student_id
    student = load_student(student_id)

    # Production/multi-instance rule: persisted student memory is the
    # authoritative source for Teacher views. A teacher may be connected to a
    # different Streamlit/Cloud Run instance than the student, so never prefer
    # this browser session's temporary st.session_state["signals"].
    signals = student.get("current_signals") or {}
    signals_history = student.get("signals_history", [])
    mastery = student.get("mastery", {})
    mastery_history = student.get("mastery_history", [])
    student_name = student.get("name", student_id.capitalize())

    # Collect once, resolve once, then generate the recommendations for that snapshot.
    progress = _collect_database_micro_skill_progress(
        student_id=student_id, student=student, signals=signals,
    )
    selected_progress = _select_teacher_plan_progress(
        student_id=student_id, signals=signals, progress=progress,
    )
    plan_context = _teacher_plan_context(
        student_id=student_id, student=student, signals=signals,
        selected=selected_progress,
    )
    teacher_insights = (
        _cached_teacher_insights(_student_json_for_agent(student, plan_context))
        if plan_context["has_learning_activity"] else {}
    )

    st.subheader(f"Teacher View: {student_name}")
    st.caption(
        "Live and saved learning signals from the student's tutoring activity."
    )

    _render_instructional_level_and_staar_plan(
        student_id=student_id,
        student=student,
        signals=signals,
        teacher_insights=teacher_insights,
        progress=progress,
        selected_progress=selected_progress,
    )

    # Render the section even without a mapped skill. Its existing empty-state
    # message explains the limit without hiding the rest of the dashboard.
    st.divider()
    _render_micro_skill_progress(
        student_id=student_id,
        student=student,
        signals=signals,
        progress=progress,
        selected_progress=selected_progress,
    )

