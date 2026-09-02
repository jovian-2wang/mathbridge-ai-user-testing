import json

import streamlit as st

from ai.insights import generate_teacher_insights
from ai.contextualization import get_context_profile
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


def _render_delta_badge(delta_text: str, delta_value) -> None:
    try:
        numeric = float(delta_value)
    except (TypeError, ValueError):
        st.info(delta_text)
        return

    if numeric > 0:
        st.success(delta_text)
    elif numeric < 0:
        st.error(delta_text)
    else:
        st.info(delta_text)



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
    """Read STAAR recommendations only from records already attached to data.

    Supported keys are intentionally broad so the UI can consume the existing
    STAAR indexing/recommendation backend without another UI rewrite.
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

    for container in containers:
        if not isinstance(container, dict):
            continue

        for key in keys:
            value = container.get(key)
            if not value:
                continue

            items = value if isinstance(value, list) else [value]
            for item in items:
                if isinstance(item, dict):
                    fingerprint = json.dumps(
                        item,
                        ensure_ascii=False,
                        sort_keys=True,
                        default=str,
                    )
                else:
                    fingerprint = str(item)

                if fingerprint in seen:
                    continue

                seen.add(fingerprint)
                recommendations.append(item)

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

        prompt = _first_text(
            item.get("question_text"),
            item.get("prompt"),
            item.get("task_summary"),
        )
        if prompt:
            with st.expander("View question", expanded=False):
                st.write(prompt)


def _render_instructional_level_and_staar_plan(
    *,
    student: dict,
    signals: dict,
    student_name: str,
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

    with p1:
        with st.container(border=True):
            st.markdown("#### Grade 6")
            st.write(target_skill)
            st.caption(g6_status)

    with p2:
        with st.container(border=True):
            st.markdown("#### Grade 5")
            missing = _as_clean_list(
                diagnosis.get("missing_prerequisite_skills")
            )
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
            missing = _as_clean_list(
                diagnosis.get("missing_prerequisite_skills")
            )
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

    missing = _as_clean_list(diagnosis.get("missing_prerequisite_skills"))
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
            "No approved STAAR question recommendations are attached to this "
            "student diagnosis yet. The dashboard will not invent a STAAR year "
            "or question number. Once the STAAR question-bank matcher writes "
            "approved recommendation records, they will appear here automatically."
        )


def _render_skill_diagnosis_card(signals: dict) -> None:
    diagnosis = signals.get("skill_diagnosis") or {}

    st.subheader("Skill Diagnosis")
    st.caption(
        "Skill-level evidence inferred from the latest tutoring interaction. These are tutoring signals, not a formal assessment."
    )

    if not isinstance(diagnosis, dict) or not diagnosis:
        st.info("No skill diagnosis has been recorded yet. Ask the student to complete one tutoring interaction first.")
        return

    top1, top2, top3, top4 = st.columns(4)

    with top1:
        with st.container(border=True):
            st.caption("Target Skill")
            st.markdown(f"### {diagnosis.get('target_skill') or '—'}")

    with top2:
        with st.container(border=True):
            st.caption("Mastery Judgment")
            st.markdown(f"### {diagnosis.get('mastery_judgment') or '—'}")

    with top3:
        with st.container(border=True):
            st.caption("Likely Gap Level")
            st.markdown(f"### {diagnosis.get('grade_level_of_gap') or '—'}")

    with top4:
        with st.container(border=True):
            st.caption("Confidence")
            st.markdown(f"### {diagnosis.get('confidence') or '—'}")

    focus = diagnosis.get("diagnostic_focus")
    if focus:
        st.caption(f"Diagnostic focus: {focus}")

    q_col, action_col = st.columns([1, 1])
    with q_col:
        with st.container(border=True):
            st.markdown("#### Next Diagnostic Question")
            st.write(diagnosis.get("next_diagnostic_question") or "—")

    with action_col:
        with st.container(border=True):
            st.markdown("#### Specific Teacher Action")
            st.write(
                diagnosis.get("specific_teacher_action")
                or diagnosis.get("teacher_note")
                or "Ask the diagnostic question before giving a procedure."
            )

    practice_task = diagnosis.get("practice_task")
    if practice_task:
        with st.container(border=True):
            st.markdown("#### Mini Practice Task")
            st.write(practice_task)

    detail1, detail2 = st.columns(2)

    with detail1:
        with st.container(border=True):
            st.markdown("#### Missing Prerequisite Skills")
            missing = diagnosis.get("missing_prerequisite_skills") or []
            if missing:
                for item in missing[:5]:
                    st.markdown(f"- {item}")
            else:
                st.write("No prerequisite gap recorded yet.")

    with detail2:
        with st.container(border=True):
            st.markdown("#### Possible Misconceptions")
            misconceptions = diagnosis.get("possible_misconceptions") or []
            if misconceptions:
                for item in misconceptions[:5]:
                    st.markdown(f"- {item}")
            else:
                st.write("No clear misconception recorded yet.")

    evidence = diagnosis.get("evidence") or []
    if evidence:
        with st.expander("Evidence used", expanded=False):
            for item in evidence[:5]:
                st.markdown(f"- {item}")

    teacher_note = diagnosis.get("teacher_note")
    if teacher_note:
        st.info(teacher_note)



def _render_contextualized_teaching_insight(
    student: dict,
    teacher_insights: dict,
) -> None:
    profile = get_context_profile(student)
    learner = profile.get("learner", {})
    strategy = profile.get("contextualization_strategy", {})

    insight = teacher_insights.get("contextualized_teaching_insight") or {}

    st.subheader("Contextualized Teaching Insight")
    st.caption(
        "How the learner context can shape the next explanation, example, or support move."
    )

    top1, top2, top3 = st.columns(3)

    with top1:
        with st.container(border=True):
            st.caption("Learner Context")
            st.markdown(
                f"**Grade {learner.get('grade_level', '6')} · "
                f"{learner.get('math_confidence', 'medium')} confidence**"
            )
            st.write(_safe_join(learner.get("learning_style")))

    with top2:
        with st.container(border=True):
            st.caption("Real-Life Contexts")
            st.markdown("**Preferred examples**")
            st.write(_safe_join(profile.get("real_world_contexts")))

    with top3:
        with st.container(border=True):
            st.caption("Learning Needs")
            st.markdown("**Current support targets**")
            st.write(_safe_join(profile.get("learning_needs")))

    with st.container(border=True):
        st.markdown("#### Recommended Contextualization Move")

        summary = insight.get("summary") or (
            "Use the learner profile to choose familiar examples while keeping the original curriculum objective."
        )
        st.info(summary)

        recommended_contexts = insight.get("recommended_contexts") or profile.get("real_world_contexts", [])
        if recommended_contexts:
            st.markdown("**Recommended contexts**")
            st.write(_safe_join(recommended_contexts))

        support_style = insight.get("support_style") or strategy.get("visual_style")
        if support_style:
            st.markdown("**Support style**")
            st.write(support_style)

        next_teacher_move = insight.get("next_teacher_move")
        if next_teacher_move:
            st.markdown("**Next teacher move**")
            st.write(next_teacher_move)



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

    if active_student_id in student_ids:
        default_index = student_ids.index(active_student_id)
    else:
        default_index = 0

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

    topic = signals.get("concept") or student.get(
        "current_topic",
        "No topic recorded",
    )
    engagement = signals.get("engagement") or "No recent data"

    if mastery_history:
        latest_mastery = mastery_history[-1]
        latest_skill = latest_mastery.get(
            "skill",
            "Latest skill",
        )
        latest_score = latest_mastery.get(
            "new_score",
            "—",
        )
        latest_delta = latest_mastery.get("delta", 0)

        trend_status = f"{latest_skill}: {latest_score}%"
        trend_delta = f"{_format_delta(latest_delta)} points"
    else:
        trend_status = "No mastery updates yet"
        trend_delta = None

    if mastery:
        support_skill = min(mastery, key=mastery.get)
    else:
        support_skill = "No mastery data"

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
        student_name=student_name,
    )

    st.divider()
    st.subheader("Additional Learning Snapshot")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        with st.container(border=True):
            st.caption("Topic Focus")
            st.markdown(f"### {topic}")

    with col2:
        with st.container(border=True):
            st.caption("Mastery Trend")
            st.markdown(f"### {trend_status}")
            if trend_delta:
                _render_delta_badge(trend_delta, latest_delta)

    with col3:
        with st.container(border=True):
            st.caption("Support Needed")
            st.markdown(f"### {support_skill}")

    with col4:
        with st.container(border=True):
            st.caption("Engagement")
            st.markdown(f"### {engagement}")

    st.divider()

    st.subheader("Latest Learning Signal")

    if signals:
        misconception = signals.get("misconception")
        next_support = signals.get("next_support")
        hints_used = signals.get("hints_used", "Not recorded")

        signal_col1, signal_col2 = st.columns(2)

        with signal_col1:
            with st.container(border=True):
                st.markdown("#### Possible Misconception")
                if misconception:
                    st.warning(str(misconception))
                else:
                    st.success("No clear misconception detected.")

                st.markdown("#### Hint Usage")
                st.write(str(hints_used))

        with signal_col2:
            with st.container(border=True):
                st.markdown("#### Suggested Next Support")
                if next_support:
                    st.info(str(next_support))
                else:
                    st.write("No recommendation recorded yet.")

                st.markdown("#### Current Engagement")
                st.write(str(engagement))
    else:
        st.info(
            "No learning signals have been recorded yet. "
            "Ask the student to complete a tutoring interaction first."
        )

    st.divider()

    _render_skill_diagnosis_card(signals)

    st.divider()

    _render_contextualized_teaching_insight(student, teacher_insights)

    st.divider()

    left, right = st.columns([1, 1.2])

    with left:
        st.subheader("Student Mastery Map")

        if mastery:
            for skill, score in mastery.items():
                safe_score = max(0, min(int(score), 100))

                if safe_score >= 75:
                    status_icon = "🟢"
                    status_text = "Proficient"
                elif safe_score >= 50:
                    status_icon = "🟡"
                    status_text = "Developing"
                else:
                    status_icon = "🔴"
                    status_text = "Needs support"

                st.markdown(
                    f"**{status_icon} {skill} — {safe_score}%**"
                )
                st.progress(safe_score / 100)
                st.caption(status_text)
        else:
            st.info("No mastery scores are available.")

    with right:
        st.subheader("Specific Teacher Suggestions")

        generated_by = teacher_insights.get(
            "generated_by",
            "Teacher Insight Agent",
        )
        st.caption(generated_by)

        summary = teacher_insights.get("summary")
        priority = teacher_insights.get("priority")

        if summary:
            st.info(summary)

        if priority:
            with st.container(border=True):
                st.markdown("#### Priority Focus")
                st.write(priority)

        action_plan = teacher_insights.get("action_plan", [])

        if action_plan:
            for insight in action_plan:
                with st.container(border=True):
                    st.markdown(
                        f"**{insight.get('title', 'Suggested action')}**"
                    )
                    st.write(insight.get("body", "—"))
        else:
            st.info("No teacher insights are available yet.")

        small_grouping = teacher_insights.get("small_grouping")
        watch_for = teacher_insights.get("watch_for")

        if small_grouping:
            with st.container(border=True):
                st.markdown("#### Differentiation / Grouping")
                st.write(small_grouping)

        if watch_for:
            with st.container(border=True):
                st.markdown("#### Watch Next")
                st.write(watch_for)

    st.divider()
    st.subheader("Recent Signal History")

    if signals_history:
        recent_history = list(reversed(signals_history[-5:]))

        for index, record in enumerate(recent_history, start=1):
            timestamp = record.get("timestamp", "Time not recorded")
            concept = record.get("concept", "Unknown concept")

            with st.expander(
                f"{index}. {concept} — {timestamp}",
                expanded=index == 1,
            ):
                st.markdown(
                    f"**Misconception:** "
                    f"{record.get('misconception') or 'None detected'}"
                )
                st.markdown(
                    f"**Hint usage:** "
                    f"{record.get('hints_used', 'Not recorded')}"
                )
                st.markdown(
                    f"**Engagement:** "
                    f"{record.get('engagement', 'Not recorded')}"
                )
                st.markdown(
                    f"**Next support:** "
                    f"{record.get('next_support') or 'Not recorded'}"
                )

                history_diagnosis = record.get("skill_diagnosis") or {}
                if isinstance(history_diagnosis, dict) and history_diagnosis:
                    st.markdown(
                        f"**Diagnosed skill:** "
                        f"{history_diagnosis.get('target_skill') or 'Not recorded'}"
                    )
                    st.markdown(
                        f"**Diagnostic question:** "
                        f"{history_diagnosis.get('next_diagnostic_question') or 'Not recorded'}"
                    )
    else:
        st.caption("No historical signals have been saved yet.")

    st.divider()
    st.subheader("Recent Mastery Updates")

    st.caption(
        "These scores are preliminary estimates based on tutoring "
        "interactions, not formal assessment results."
    )

    if mastery_history:
        recent_mastery_updates = list(
            reversed(mastery_history[-5:])
        )

        for update in recent_mastery_updates:
            skill = update.get("skill", "Unknown skill")
            old_score = update.get("old_score", "—")
            new_score = update.get("new_score", "—")
            delta = update.get("delta", 0)
            timestamp = update.get(
                "timestamp",
                "Time not recorded",
            )
            concept = update.get(
                "concept",
                "Concept not recorded",
            )
            evidence = update.get("evidence", [])
            match_info = update.get("match_info", {})

            with st.container(border=True):
                st.markdown(
                    f"### {skill}: {old_score}% → "
                    f"{new_score}% ({_format_delta(delta)})"
                )

                st.caption(timestamp)
                st.markdown(f"**Detected concept:** {concept}")

                if match_info:
                    method = match_info.get("method", "unknown")
                    confidence = match_info.get("confidence")
                    if confidence is not None:
                        st.caption(
                            f"Skill match: {method}, confidence {confidence:.2f}"
                        )
                    else:
                        st.caption(f"Skill match: {method}")

                if evidence:
                    st.markdown("**Evidence used:**")

                    for item in evidence:
                        st.markdown(f"- {item}")
                else:
                    st.write("No supporting evidence recorded.")
    else:
        st.info(
            "No mastery score updates have been recorded yet. "
            "Complete and save a student session first."
        )
