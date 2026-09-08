import json

import streamlit as st

from ai.insights import generate_teacher_insights
from ai.contextualization import get_context_profile
from ai.staar_question_matcher import (
    StaarMatcherError,
    recommend_staar_for_learning_state,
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


def get_visible_student_ids():
    """Return real student memory ids only, excluding account/config files."""
    return [
        student_id
        for student_id in list_student_ids()
        if student_id not in EXCLUDED_STUDENT_IDS
    ]


@st.cache_data(show_spinner=False, ttl=600)
def _cached_teacher_insights(student_json: str) -> dict:
    return generate_teacher_insights(
        json.loads(student_json)
    )


def _student_json_for_agent(student: dict) -> str:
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


def _diagnosed_instructional_level(diagnosis: dict) -> str:
    """Return the strongest grade-level statement actually supported by data.

    The UI must not turn a broad "Grade 4/5 prerequisite" signal into a fake
    exact Grade 4 or Grade 5 diagnosis. Exact levels are used only when an
    explicit structured field or recorded prerequisite text supports them.
    """
    explicit = _first_text(
        diagnosis.get("diagnosed_instructional_grade"),
        diagnosis.get("instructional_grade"),
        diagnosis.get("current_instructional_grade"),
        diagnosis.get("prerequisite_grade"),
    )
    if explicit:
        return explicit

    grade_gap = _first_text(diagnosis.get("grade_level_of_gap"))
    prereq_text = " ".join(
        _as_clean_list(diagnosis.get("missing_prerequisite_skills"))
    ).casefold()

    has_g4 = "grade 4" in prereq_text or "g4" in prereq_text
    has_g5 = "grade 5" in prereq_text or "g5" in prereq_text

    if has_g4 and not has_g5:
        return "Grade 4 support"
    if has_g5 and not has_g4:
        return "Grade 5 support"

    normalized_gap = grade_gap.casefold()
    if "grade 4" in normalized_gap and "grade 5" not in normalized_gap:
        return "Grade 4 support"
    if "grade 5" in normalized_gap and "grade 4" not in normalized_gap:
        return "Grade 5 support"
    if "grade 4/5" in normalized_gap or "grade 4 / 5" in normalized_gap:
        return "Grade 4/5 prerequisite — exact level needs confirmation"

    mastery = _first_text(
        diagnosis.get("mastery_judgment"),
        diagnosis.get("evidence_state"),
        diagnosis.get("math_performance"),
    ).casefold()

    if (
        "mastered" in mastery
        or "independent success" in mastery
        or "independent_success" in mastery
    ):
        return "Grade 6 ready"

    if "grade 6" in normalized_gap:
        return "Grade 6 target support"

    return "Needs more evidence"


def _skill_path_statuses(level: str) -> tuple[str, str, str]:
    normalized = str(level or "").casefold()

    if "grade 6 ready" in normalized:
        return (
            "✅ Independent evidence",
            "Not currently indicated",
            "Not currently indicated",
        )

    if "grade 4 support" in normalized:
        return (
            "⚠️ Current Grade 6 target needs support",
            "↘ Prerequisite chain continues",
            "❌ Teach / diagnose here",
        )

    if "grade 5 support" in normalized:
        return (
            "⚠️ Current Grade 6 target needs support",
            "❌ Teach / diagnose here",
            "Check only if Grade 5 evidence points lower",
        )

    if "grade 4/5" in normalized:
        return (
            "⚠️ Current Grade 6 target needs support",
            "🔎 Check Grade 5 prerequisite",
            "🔎 Check Grade 4 only if needed",
        )

    if "grade 6 target support" in normalized:
        return (
            "❌ Teach / diagnose at Grade 6 target",
            "Not yet indicated",
            "Not yet indicated",
        )

    return (
        "Needs more evidence",
        "Needs more evidence",
        "Needs more evidence",
    )


def _diagnosis_evidence(signals: dict, diagnosis: dict) -> list[str]:
    evidence = _as_clean_list(diagnosis.get("evidence"))

    answer_status = _first_text(
        diagnosis.get("answer_status"),
        diagnosis.get("evidence_state"),
    )
    if answer_status:
        evidence.append(f"Current evidence state: {answer_status}")

    learning_outcome = _first_text(diagnosis.get("learning_outcome"))
    if learning_outcome:
        evidence.append(f"Learning outcome: {learning_outcome}")

    hints_used = _first_text(signals.get("hints_used"))
    if hints_used:
        evidence.append(f"Hint/support usage: {hints_used}")

    possible = _as_clean_list(diagnosis.get("possible_misconceptions"))
    if possible:
        evidence.append("Possible misconception: " + "; ".join(possible[:2]))

    possible_id = _first_text(
        diagnosis.get("confirmed_misconception_id"),
        diagnosis.get("possible_misconception_id"),
    )
    if possible_id:
        evidence.append(f"Misconception evidence ID: {possible_id}")

    cleaned = []
    seen = set()
    for item in evidence:
        item = str(item or "").strip()
        if item and item not in seen:
            cleaned.append(item)
            seen.add(item)
    return cleaned[:8]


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
        micro_skill = _first_text(
            item.get("micro_skill"),
            item.get("micro_skill_id"),
            item.get("skill"),
        )
        source = _first_text(
            item.get("source"),
            item.get("source_id"),
            item.get("source_task_id"),
        )

        if teks:
            meta.append(f"TEKS: {teks}")
        if micro_skill:
            meta.append(f"Skill: {micro_skill}")
        if source:
            meta.append(f"Source: {source}")

        if meta:
            st.caption(" · ".join(meta))

        reason = _first_text(
            item.get("reason"),
            item.get("rationale"),
            item.get("why_recommended"),
            item.get("recommendation_reason"),
        )
        if reason:
            st.info(reason)

        question_text = _first_text(
            item.get("question_text"),
            item.get("prompt"),
        )
        task_summary = _first_text(item.get("task_summary"))

        if question_text:
            with st.expander("View question", expanded=False):
                st.write(question_text)
        elif task_summary:
            with st.expander("View item summary", expanded=False):
                st.write(task_summary)

        source_url = _first_text(item.get("source_url"))
        if source_url:
            st.link_button("Open official source", source_url)


def _render_instructional_level_and_staar_plan(
    *,
    student: dict,
    signals: dict,
    teacher_insights: dict,
) -> None:
    diagnosis = _current_diagnosis(signals)

    st.subheader("Current Learning Level & Teacher Plan")
    st.caption(
        "Shows the student's current Grade 6 target, the strongest supported "
        "prerequisite level, the evidence behind that judgment, and approved "
        "STAAR practice when recommendation records are available."
    )

    if not diagnosis:
        st.info(
            "No skill-level diagnosis has been recorded yet. "
            "Complete a student tutoring interaction before assigning a Grade 6, "
            "Grade 5, or Grade 4 instructional level."
        )
        return

    target_skill = _first_text(
        diagnosis.get("target_skill"),
        signals.get("concept"),
        student.get("current_topic"),
        "Current math skill",
    )
    mastery = _first_text(
        diagnosis.get("mastery_judgment"),
        diagnosis.get("evidence_state"),
        diagnosis.get("math_performance"),
        "Needs more evidence",
    )
    level = _diagnosed_instructional_level(diagnosis)
    confidence = _first_text(diagnosis.get("confidence"), "Not recorded")

    c1, c2, c3, c4 = st.columns(4)

    with c1:
        with st.container(border=True):
            st.caption("Grade 6 Target")
            st.markdown(f"### {target_skill}")

    with c2:
        with st.container(border=True):
            st.caption("Current Judgment")
            st.markdown(f"### {mastery}")

    with c3:
        with st.container(border=True):
            st.caption("Instructional Level")
            st.markdown(f"### {level}")

    with c4:
        with st.container(border=True):
            st.caption("Confidence")
            st.markdown(f"### {confidence}")

    diagnosis_source = _first_text(diagnosis.get("diagnosis_source"))
    if diagnosis_source:
        if diagnosis_source == "approved_runtime":
            st.success("Diagnosis source: approved curriculum runtime evidence.")
        else:
            st.caption(f"Diagnosis source: {diagnosis_source}")

    st.markdown("### Skill Path")
    g6_status, g5_status, g4_status = _skill_path_statuses(level)
    p1, p2, p3 = st.columns(3)
    missing = _as_clean_list(diagnosis.get("missing_prerequisite_skills"))

    with p1:
        with st.container(border=True):
            st.markdown("#### Grade 6")
            st.write(target_skill)
            st.caption(g6_status)

    with p2:
        with st.container(border=True):
            st.markdown("#### Grade 5")
            grade5_items = [
                item for item in missing
                if "grade 5" in item.casefold() or "g5" in item.casefold()
            ]
            st.write(
                grade5_items[0]
                if grade5_items
                else "Prerequisite check / support"
            )
            st.caption(g5_status)

    with p3:
        with st.container(border=True):
            st.markdown("#### Grade 4")
            grade4_items = [
                item for item in missing
                if "grade 4" in item.casefold() or "g4" in item.casefold()
            ]
            st.write(
                grade4_items[0]
                if grade4_items
                else "Foundation check if needed"
            )
            st.caption(g4_status)

    if "exact level needs confirmation" in level.casefold():
        st.warning(
            "The current record supports a Grade 4/5 prerequisite concern, "
            "but it does not yet justify choosing Grade 4 or Grade 5 exactly. "
            "Use the next prerequisite diagnostic before assigning the level."
        )

    st.markdown("### Evidence")
    evidence = _diagnosis_evidence(signals, diagnosis)
    with st.container(border=True):
        if evidence:
            for item in evidence:
                st.markdown(f"- {item}")
        else:
            st.write("No supporting evidence has been recorded yet.")

    st.markdown("### Recommended Teacher Action")
    a1, a2, a3 = st.columns(3)

    with a1:
        with st.container(border=True):
            st.markdown("#### Teach Next")
            st.write(
                _first_text(
                    diagnosis.get("specific_teacher_action"),
                    diagnosis.get("teacher_note"),
                    signals.get("next_support"),
                    "Collect one more diagnostic response before selecting instruction.",
                )
            )

    with a2:
        with st.container(border=True):
            st.markdown("#### Ask Next")
            st.write(
                _first_text(
                    diagnosis.get("next_diagnostic_question"),
                    signals.get("next_support"),
                    "Ask one focused prerequisite question.",
                )
            )

    with a3:
        with st.container(border=True):
            st.markdown("#### Mini Practice")
            st.write(
                _first_text(
                    diagnosis.get("practice_task"),
                    "Use one parallel problem after the diagnostic check.",
                )
            )

    # Keep only grouping and watch-next guidance that is not duplicated above.
    small_grouping = _first_text(teacher_insights.get("small_grouping"))
    watch_for = _first_text(teacher_insights.get("watch_for"))
    if small_grouping or watch_for:
        x1, x2 = st.columns(2)
        with x1:
            if small_grouping:
                with st.container(border=True):
                    st.markdown("#### Differentiation / Grouping")
                    st.write(small_grouping)
        with x2:
            if watch_for:
                with st.container(border=True):
                    st.markdown("#### Watch Next")
                    st.write(watch_for)

    if missing:
        with st.container(border=True):
            st.markdown("#### Prerequisite Skills to Prioritize")
            for item in missing[:5]:
                st.markdown(f"- {item}")

    st.markdown("### Recommended STAAR Practice")
    staar_items = _collect_staar_recommendations(
        student,
        signals,
        diagnosis,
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


def _render_personalize_instruction(
    student: dict,
    teacher_insights: dict,
) -> None:
    profile = get_context_profile(student)
    learner = profile.get("learner", {})
    strategy = profile.get("contextualization_strategy", {})
    insight = teacher_insights.get("contextualized_teaching_insight") or {}

    preferred_contexts = (
        insight.get("recommended_contexts")
        or profile.get("real_world_contexts")
        or []
    )
    support_style = _first_text(
        insight.get("support_style"),
        strategy.get("visual_style"),
        _safe_join(learner.get("learning_style")),
        "Use clear, step-by-step support.",
    )
    teaching_move = _first_text(
        insight.get("next_teacher_move"),
        insight.get("summary"),
        "Use a familiar context while keeping the original curriculum objective.",
    )

    st.subheader("How to Personalize Instruction")
    st.caption(
        "A short, actionable view of the student's preferred context and support style."
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        with st.container(border=True):
            st.markdown("#### Preferred Context")
            st.write(_safe_join(preferred_contexts))

    with c2:
        with st.container(border=True):
            st.markdown("#### Support Style")
            st.write(support_style)

    with c3:
        with st.container(border=True):
            st.markdown("#### Teaching Move")
            st.write(teaching_move)


def _structured_micro_skill_id(signals: dict) -> str:
    diagnosis = _current_diagnosis(signals)
    return _first_text(
        diagnosis.get("micro_skill_id"),
        diagnosis.get("target_micro_skill_id"),
        signals.get("micro_skill_id"),
        signals.get("target_micro_skill_id"),
    )


def _micro_skill_progress_status(diagnosis: dict) -> str:
    """Map existing diagnosis evidence into the Teacher UI categories.

    No new diagnosis classification is created here.  The UI simply translates
    the already-supported instructional level into a compact teacher-facing
    status.
    """
    level = _diagnosed_instructional_level(diagnosis)
    normalized = str(level or "").casefold()

    if "grade 6 ready" in normalized:
        return "Mastered"

    if "grade 5 support" in normalized:
        return "Not Yet Mastered — Missing Math 5 Prerequisite"

    if "grade 4 support" in normalized:
        return "Not Yet Mastered — Missing Math 4 Foundation"

    # If the diagnosis only says Grade 4/5 but does not justify choosing one,
    # do not fabricate an exact prerequisite level.
    return "Needs Support"


def _collect_micro_skill_progress(
    student: dict,
    signals: dict,
) -> list[dict]:
    """Collect the latest structured record for each observed micro-skill."""
    records: list[dict] = []
    seen: set[str] = set()

    # Current signals are authoritative for the latest active skill.
    candidates = [signals]
    candidates.extend(
        reversed(student.get("signals_history") or [])
    )

    for record in candidates:
        if not isinstance(record, dict):
            continue

        micro_skill_id = _structured_micro_skill_id(record)
        if not micro_skill_id or micro_skill_id in seen:
            continue

        diagnosis = _current_diagnosis(record)
        if not diagnosis:
            continue

        seen.add(micro_skill_id)
        target_skill = _first_text(
            diagnosis.get("target_skill"),
            record.get("concept"),
            micro_skill_id,
        )
        level = _diagnosed_instructional_level(diagnosis)
        status = _micro_skill_progress_status(diagnosis)
        evidence_state = _first_text(
            diagnosis.get("mastery_judgment"),
            diagnosis.get("evidence_state"),
            diagnosis.get("math_performance"),
            "Needs more evidence",
        )
        missing = _as_clean_list(
            diagnosis.get("missing_prerequisite_skills")
        )

        records.append(
            {
                "micro_skill_id": micro_skill_id,
                "target_skill": target_skill,
                "status": status,
                "instructional_level": level,
                "evidence_state": evidence_state,
                "missing_prerequisites": missing,
                "confidence": _first_text(
                    diagnosis.get("confidence"),
                    "Not recorded",
                ),
            }
        )

    return records


def _render_micro_skill_progress(
    student: dict,
    signals: dict,
) -> None:
    st.subheader("Skill Progress Overview")
    st.caption(
        "View the student's curriculum micro-skills by current learning status."
    )

    progress = _collect_micro_skill_progress(student, signals)
    if not progress:
        st.info(
            "No structured micro-skill progress has been recorded yet. "
            "Complete a curriculum-grounded tutoring interaction first."
        )
        return

    status_order = [
        "All",
        "Mastered",
        "Needs Support",
        "Not Yet Mastered — Missing Math 5 Prerequisite",
        "Not Yet Mastered — Missing Math 4 Foundation",
    ]

    status_filter = st.selectbox(
        "Learning status",
        options=status_order,
        key="teacher_micro_skill_status_filter",
    )

    if status_filter == "All":
        filtered = progress
    else:
        filtered = [
            item
            for item in progress
            if item["status"] == status_filter
        ]

    if not filtered:
        st.caption(
            "No recorded micro-skills currently match this status."
        )
        return

    selected_id = st.selectbox(
        "Micro-skill",
        options=[item["micro_skill_id"] for item in filtered],
        format_func=lambda micro_id: next(
            (
                f"{item['micro_skill_id']} — {item['target_skill']}"
                for item in filtered
                if item["micro_skill_id"] == micro_id
            ),
            micro_id,
        ),
        key="teacher_micro_skill_selector",
    )

    selected = next(
        item
        for item in filtered
        if item["micro_skill_id"] == selected_id
    )

    status_icon = {
        "Mastered": "✅",
        "Needs Support": "🟡",
        "Not Yet Mastered — Missing Math 5 Prerequisite": "🟠",
        "Not Yet Mastered — Missing Math 4 Foundation": "🔴",
    }.get(selected["status"], "🟡")

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.caption("Micro-skill")
            st.markdown(f"### {selected['micro_skill_id']}")
            st.write(selected["target_skill"])

    with c2:
        with st.container(border=True):
            st.caption("Learning status")
            st.markdown(
                f"### {status_icon} {selected['status']}"
            )
            st.caption(
                f"Instructional level: "
                f"{selected['instructional_level']}"
            )

    with st.expander("View supporting diagnosis", expanded=False):
        st.write(
            f"**Current evidence:** "
            f"{selected['evidence_state']}"
        )
        st.write(
            f"**Confidence:** {selected['confidence']}"
        )

        missing = selected["missing_prerequisites"]
        if missing:
            st.markdown("**Missing prerequisite skills:**")
            for item in missing[:6]:
                st.markdown(f"- {item}")
        else:
            st.caption(
                "No exact Math 4/Math 5 prerequisite gap is currently "
                "recorded for this micro-skill."
            )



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
    student_ids = get_visible_student_ids()

    if not student_ids:
        load_student("alex")
        student_ids = ["alex"]

    student_records = {
        student_id: load_student(student_id)
        for student_id in student_ids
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
            student_records[student_id].get(
                "name",
                student_id.capitalize(),
            )
        ),
        key="teacher_student_id",
    )

    student_id = selected_student_id
    student = student_records[student_id]

    if student_id == active_student_id:
        live_signals = st.session_state.get("signals") or {}
    else:
        live_signals = {}

    saved_signals = student.get("current_signals") or {}
    signals = live_signals or saved_signals
    signals_history = student.get("signals_history", [])
    mastery = student.get("mastery", {})
    mastery_history = student.get("mastery_history", [])
    student_name = student.get("name", student_id.capitalize())

    teacher_insights = _cached_teacher_insights(
        _student_json_for_agent(student)
    )

    st.subheader(f"Teacher View: {student_name}")
    st.caption(
        "Live and saved learning signals from the student's tutoring activity."
    )

    _render_instructional_level_and_staar_plan(
        student=student,
        signals=signals,
        teacher_insights=teacher_insights,
    )

    st.divider()
    _render_micro_skill_progress(
        student=student,
        signals=signals,
    )

