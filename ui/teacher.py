import json

import streamlit as st

from ai.insights import generate_teacher_insights
from ai.contextualization import get_context_profile
from ai.staar_question_matcher import (
    StaarMatcherError,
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
    student_id: str,
    student: dict,
    signals: dict,
    teacher_insights: dict,
) -> None:
    diagnosis = _current_diagnosis(signals)

    st.subheader("Current Learning Level & Teacher Plan")
    st.caption(
        "Uses the student's persisted curriculum micro-skill, recorded learning "
        "evidence, and saved prerequisite diagnosis."
    )

    # Read the same DB-backed progress data used by Skill Progress Overview.
    progress = _collect_database_micro_skill_progress(
        student_id=student_id,
        student=student,
        signals=signals,
    )

    current_micro_skill_id = _structured_micro_skill_id(signals)
    current = next(
        (
            item
            for item in progress
            if item["micro_skill_id"] == current_micro_skill_id
        ),
        None,
    )

    # Do not substitute a historical skill for the current target. If the latest
    # persisted signals do not carry a structured micro-skill ID, say so.
    if current is None:
        st.info(
            "The latest saved tutoring record does not contain a structured "
            "micro-skill diagnosis. Historical micro-skill evidence is still "
            "available in Skill Progress Overview below."
        )

        # STAAR matching requires an explicit structured Grade 6 micro-skill.
        # Do not guess one from historical evidence.
        return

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
            st.caption("Current Diagnosis / Runtime State")
            st.markdown(f"### {_status_with_reason(current_diagnosis, status)}")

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
                    f"{evidence_summary['incorrect']} incorrect"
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
            st.caption(_status_with_reason(current_diagnosis, status))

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
            "validated_source_task": (
                "Validated source-task evidence "
                "(learning_evidence_events)"
            ),
            "structured_runtime_memory": (
                "Structured runtime evidence saved in student memory"
            ),
            "structured_signal_history": (
                "Structured micro-skill tutoring history saved in student memory"
            ),
            "none": "No structured evidence source yet",
        }.get(
            evidence_summary.get("source"),
            "Persisted learning evidence",
        )

        st.write(f"**Evidence source:** {source_label}")

        if evidence_summary["latest_at"]:
            st.write(
                f"**Latest recorded evidence:** "
                f"{evidence_summary['latest_at']}"
            )

        saved_judgment = _first_text(
            current_diagnosis.get("mastery_judgment"),
            current_diagnosis.get("evidence_state"),
            current_diagnosis.get("math_performance"),
        )
        if saved_judgment:
            st.write(f"**Saved diagnosis:** {saved_judgment}")

        if missing:
            st.markdown("**Recorded prerequisite evidence:**")
            for item in missing[:5]:
                st.markdown(f"- {item}")

    # -----------------------------------------------------------------
    # Existing teacher-action generation is preserved.
    # -----------------------------------------------------------------
    st.markdown("### Recommended Teacher Action")
    a1, a2, a3 = st.columns(3)

    with a1:
        with st.container(border=True):
            st.markdown("#### Teach Next")
            st.write(
                _first_text(
                    current_diagnosis.get("specific_teacher_action"),
                    current_diagnosis.get("teacher_note"),
                    signals.get("next_support"),
                    "Collect one more diagnostic response before selecting instruction.",
                )
            )

    with a2:
        with st.container(border=True):
            st.markdown("#### Ask Next")
            st.write(
                _first_text(
                    current_diagnosis.get("next_diagnostic_question"),
                    signals.get("next_support"),
                    "Ask one focused prerequisite question.",
                )
            )

    with a3:
        with st.container(border=True):
            st.markdown("#### Mini Practice")
            st.write(
                _first_text(
                    current_diagnosis.get("practice_task"),
                    "Use one parallel problem after the diagnostic check.",
                )
            )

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


def _diagnosis_display_status(
    diagnosis: dict,
) -> str:
    """Display saved diagnosis/runtime state without re-diagnosing mastery.

    For approved-runtime records, older rows may have accumulated counters but
    no persisted readiness field. In that case reconstruct ONLY the runtime
    evidence state using the runtime's existing semantics.

    This function never converts evidence volume into Mastered / Not Mastered.
    """
    if not isinstance(diagnosis, dict) or not diagnosis:
        return "Not classified"

    exact_grade = _exact_prerequisite_grade(diagnosis)
    if exact_grade == "4":
        return "Missing Math 4 Foundation"
    if exact_grade == "5":
        return "Missing Math 5 Prerequisite"

    diagnosis_source = str(
        diagnosis.get("diagnosis_source") or ""
    ).strip().casefold()

    # New records persist diagnosis_status explicitly.
    diagnostic_state = _first_text(
        diagnosis.get("diagnosis_status"),
    ).strip()

    readiness = _first_text(
        diagnosis.get("readiness"),
    ).strip()

    evidence_state = _first_text(
        diagnosis.get("evidence_state"),
        diagnosis.get("math_performance"),
    ).strip()

    # Existing approved-runtime rows can be reconstructed from their already
    # persisted counters. These are behavioral evidence states, NOT mastery.
    independent_correct = int(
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

    if diagnosis_source == "approved_runtime" or any(
        value > 0
        for value in (
            independent_correct,
            supported_correct,
            incorrect,
            support_used,
        )
    ):
        if diagnostic_state:
            return diagnostic_state.replace("_", " ").strip().title()

        if readiness:
            return readiness.replace("_", " ").strip().title()

        if independent_correct > 0:
            return "Independent Evidence"

        if supported_correct > 0:
            return "Supported Evidence"

        if incorrect > 0:
            return "Needs More Evidence"

        if support_used > 0:
            return "Support In Progress"

        if evidence_state:
            return evidence_state.replace("_", " ").strip().title()

        return "Collecting Evidence"

    # Diagnostic Agent / legacy structured diagnosis.
    mastery = _first_text(
        diagnosis.get("mastery_judgment"),
        diagnosis.get("mastery_status"),
    ).strip()

    placeholder_mastery = {
        "not_assigned",
        "not assigned",
        "unknown",
        "none",
        "not yet classified",
        "not classified",
        "",
    }

    if mastery.casefold() not in placeholder_mastery:
        return mastery.replace("_", " ").strip().title()

    if diagnostic_state:
        return diagnostic_state.replace("_", " ").strip().title()

    if readiness:
        return readiness.replace("_", " ").strip().title()

    if evidence_state:
        return evidence_state.replace("_", " ").strip().title()

    return "Not classified"



def _diagnosis_display_reason(
    diagnosis: dict,
    status: str,
) -> str:
    """Explain the persisted runtime/diagnosis state using its saved evidence."""
    diagnosis = diagnosis if isinstance(diagnosis, dict) else {}
    normalized = str(status or "").strip().casefold()

    independent_correct = int(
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

    if normalized == "independent evidence":
        count_text = (
            f"{independent_correct} independent correct answer"
            f"{'' if independent_correct == 1 else 's'}"
            if independent_correct > 0
            else "an independent correct answer"
        )
        return (
            f"{count_text} were recorded without instructional support"
            if independent_correct != 1
            else f"{count_text} was recorded without instructional support"
        )

    if normalized == "supported evidence":
        count_text = (
            f"{supported_correct} correct answer"
            f"{'' if supported_correct == 1 else 's'}"
            if supported_correct > 0
            else "a correct answer"
        )
        return (
            f"{count_text} were recorded after support was used"
            if supported_correct != 1
            else f"{count_text} was recorded after support was used"
        )

    if normalized == "needs more evidence":
        if incorrect > 0:
            return (
                f"{incorrect} incorrect answer attempt"
                f"{'' if incorrect == 1 else 's'} "
                "was recorded; more evidence is needed before mastery can be judged"
                if incorrect == 1
                else
                f"{incorrect} incorrect answer attempts were recorded; "
                "more evidence is needed before mastery can be judged"
            )
        return (
            "the runtime marked the current evidence as insufficient to judge mastery"
        )

    if normalized == "support in progress":
        if support_used > 0:
            return (
                f"{support_used} support interaction"
                f"{'' if support_used == 1 else 's'} "
                "was recorded, with no independent success recorded yet"
                if support_used == 1
                else
                f"{support_used} support interactions were recorded, "
                "with no independent success recorded yet"
            )
        return "the student is currently using instructional support"

    if normalized == "collecting evidence":
        return "no explicit correct or incorrect answer result has been saved yet"

    if normalized == "missing math 5 prerequisite":
        return "the saved diagnosis explicitly identifies a Math 5 prerequisite gap"

    if normalized == "missing math 4 foundation":
        return "the saved diagnosis explicitly identifies a Math 4 foundation gap"

    # For Diagnostic Agent mastery categories, use its own persisted evidence
    # when available rather than creating a new reason in the UI.
    evidence = diagnosis.get("evidence") or []
    if isinstance(evidence, list):
        for item in evidence:
            text = " ".join(str(item or "").strip().split())
            if text:
                return text

    return ""


def _status_with_reason(
    diagnosis: dict,
    status: str,
) -> str:
    reason = _diagnosis_display_reason(diagnosis, status)
    return f"{status} ({reason})" if reason else status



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


def _evidence_summary(rows: list[dict]) -> dict:
    """Summarize auditable source-task evidence from learning_evidence_events."""
    attempts = len(rows)
    correct = sum(
        1 for row in rows
        if row.get("correctness") is True
    )
    incorrect = sum(
        1 for row in rows
        if row.get("correctness") is False
    )
    supported = sum(
        1 for row in rows
        if int(row.get("hint_level") or 0) > 0
        or bool(row.get("vocabulary_support_needed"))
    )
    independent = sum(
        1 for row in rows
        if row.get("correctness") is True
        and int(row.get("hint_level") or 0) == 0
        and not bool(row.get("vocabulary_support_needed"))
    )

    latest = rows[-1] if rows else {}
    return {
        "attempts": attempts,
        "correct": correct,
        "incorrect": incorrect,
        "supported": supported,
        "independent_correct": independent,
        "latest_at": str(latest.get("created_at") or "").strip(),
        "tutoring_turns": 0,
        "source": "validated_source_task" if attempts else "none",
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
    """Count only explicitly persisted answer outcomes from structured turns."""
    correct = 0
    incorrect = 0
    supported = 0
    independent = 0
    explicit_attempts = 0
    latest_at = ""

    for record in records:
        if record.get("timestamp"):
            latest_at = str(record.get("timestamp") or "")

        diagnosis = _current_diagnosis(record)
        answer_status = _first_text(
            diagnosis.get("answer_status"),
            record.get("answer_status"),
        ).casefold()

        intent = _first_text(
            record.get("student_intent"),
            record.get("turn_type"),
        ).casefold()

        is_attempt = (
            "answer" in intent
            or answer_status
            in {
                "correct",
                "incorrect",
                "validated_correct",
                "validated_incorrect",
            }
        )

        if is_attempt:
            explicit_attempts += 1

        if answer_status in {"correct", "validated_correct"}:
            correct += 1

            hints_text = str(record.get("hints_used") or "")
            if hints_text.startswith("0 "):
                independent += 1
            else:
                supported += 1

        elif answer_status in {"incorrect", "validated_incorrect"}:
            incorrect += 1

        support_count = 0
        hints_text = str(record.get("hints_used") or "")
        if hints_text:
            try:
                support_count = int(hints_text.split()[0])
            except Exception:
                support_count = 0

        if support_count > 0 and not is_attempt:
            supported += 1

    return {
        "explicit_attempts": explicit_attempts,
        "correct": correct,
        "incorrect": incorrect,
        "supported": supported,
        "independent_correct": independent,
        "latest_at": latest_at,
    }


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

        status = _diagnosis_display_status(
            diagnosis,
        )

        progress.append(
            {
                "micro_skill_id": mid,
                "label": label,
                "status": status,
                "diagnosis": diagnosis,
                "evidence_rows": rows,
                "structured_records": structured_records,
                "evidence_summary": _combined_evidence_summary(
                    evidence_rows=rows,
                    diagnosis=diagnosis,
                    structured_records=structured_records,
                ),
                "prerequisite_grade": _exact_prerequisite_grade(diagnosis),
            }
        )

    # Presentation order only. This does NOT create or change status.
    # Explicit prerequisite gaps first; Mastered last as requested.
    status_rank = {
        "Missing Math 4 Foundation": 0,
        "Missing Math 5 Prerequisite": 1,
        "Not Yet Mastered": 2,
        "Developing": 3,
        "Needs More Evidence": 4,
        "Needs More Evidence": 4,
        "Support In Progress": 4,
        "Collecting Evidence": 4,
        "Supported Evidence": 5,
        "Independent Evidence": 6,
        "Independent Success Evidence": 6,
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
) -> None:
    st.subheader("Skill Progress Overview")
    st.caption(
        "Micro-skill progress is read from persisted curriculum evidence and "
        "the student's saved structured diagnosis."
    )

    progress = _collect_database_micro_skill_progress(
        student_id=student_id,
        student=student,
        signals=signals,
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
            f"{item['label']} — "
            f"{_status_with_reason(item['diagnosis'], item['status'])}"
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

    selected_id = st.selectbox(
        "Micro-skill",
        options=option_ids,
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
            "This student's available micro-skill records changed. "
            "Please choose a micro-skill again."
        )
        return

    status_icon = {
        "Missing Math 4 Foundation": "🔴",
        "Missing Math 5 Prerequisite": "🟠",
        "Mastered": "✅",
    }.get(selected["status"], "ℹ️")

    c1, c2 = st.columns(2)

    with c1:
        with st.container(border=True):
            st.caption("Micro-skill")
            st.markdown(f"### {selected['label']}")

    with c2:
        with st.container(border=True):
            st.caption("Current diagnosis / runtime state")
            st.markdown(
                f"### {status_icon} "
                f"{_status_with_reason(selected['diagnosis'], selected['status'])}"
            )

            grade = selected["prerequisite_grade"]
            if grade == "5":
                st.caption(
                    "Persisted diagnosis identifies a Math 5 prerequisite gap."
                )
            elif grade == "4":
                st.caption(
                    "Persisted diagnosis identifies a Math 4 foundation gap."
                )
            else:
                st.caption(
                    "No exact lower-grade prerequisite has been recorded."
                )

    evidence = selected["evidence_summary"]

    e1, e2, e3, e4 = st.columns(4)
    e1.metric("Explicit attempts", evidence["attempts"])
    e2.metric("Correct", evidence["correct"])
    e3.metric("Incorrect", evidence["incorrect"])
    e4.metric("Tutoring turns", evidence["tutoring_turns"])

    with st.expander("View database evidence", expanded=False):
        st.write(
            f"**Independent correct:** {evidence['independent_correct']}"
        )
        st.write(
            f"**Supported interactions:** {evidence['supported']}"
        )
        st.write(
            f"**Evidence source:** "
            f"{evidence.get('source', 'persisted learning evidence')}"
        )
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
        student_id=student_id,
        student=student,
        signals=signals,
        teacher_insights=teacher_insights,
    )

    st.divider()
    _render_micro_skill_progress(
        student_id=student_id,
        student=student,
        signals=signals,
    )

