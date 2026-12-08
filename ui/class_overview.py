import json
import re

import pandas as pd
import streamlit as st

from ai.class_insights import generate_class_overview_insights
from ai.contextualization import (
    summarize_class_context_patterns,
    summarize_context_profile_for_class,
)
from ai.curriculum_repository import CurriculumRepositoryError
from ai.source_task_repository import get_runtime_student_profiles
from memory.student_memory import list_student_ids, load_student
from ai.curriculum_labels import readable_topic
EXCLUDED_STUDENT_IDS = {"demo_users", "skill_buckets", "visual-test"}

def _has_misconception(value) -> bool:
    """Return True only when a meaningful misconception exists."""
    if value is None:
        return False

    text = str(value).strip().lower()

    no_misconception_values = {
        "",
        "none",
        "null",
        "n/a",
        "no",
        "—",
        "-",
        "none detected",
        "no misconception",
        "no clear misconception detected",
        "no clear misconception detected.",
    }

    if text in no_misconception_values:
        return False

    if text.startswith("no clear misconception"):
        return False

    return True


def _clean_text(value, fallback="—") -> str:
    text = str(value or "").strip()

    if not text:
        return fallback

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

def _safe_number(value, default=0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def _row_number(row, *keys, default=0):
    for key in keys:
        value = row.get(key)
        if value not in (None, "", "—", "-"):
            return _safe_number(value, default=default)
    return default


def _row_text(row, *keys, default=""):
    for key in keys:
        value = row.get(key)
        if value not in (None, "", "—", "-"):
            return str(value)
    return default

def _split_items(value) -> list[str]:
    text = str(value or "").strip()
    if not text or text in {"—", "-"}:
        return []
    return [
        item.strip()
        for item in text.replace(";", ",").split(",")
        if item.strip()
    ]


def _join_top_items(items: list[str], limit: int = 4) -> str:
    if not items:
        return "No pattern yet"
    return ", ".join(items[:limit])



def _profile_list(value) -> list[str]:
    """Normalize only SAVED profile values for compact class display."""
    if value is None:
        return []

    if isinstance(value, str):
        # Student profile values are sometimes saved as comma/semicolon/slash
        # separated text instead of a JSON list.
        raw_items = re.split(r"[,;/\n]+", value)
    elif isinstance(value, (list, tuple, set)):
        raw_items = value
    else:
        raw_items = [value]

    cleaned = []
    seen = set()

    for raw in raw_items:
        text = " ".join(str(raw or "").strip().split())
        text = re.sub(r"^(?:and|or)\s+", "", text, flags=re.IGNORECASE)

        if not text:
            continue

        # Class Snapshot is a tag-style summary. Long explanatory sentences
        # belong in the individual student profile, not in these three cards.
        if len(text) > 42:
            continue

        key = text.casefold()
        if key in seen:
            continue

        seen.add(key)
        cleaned.append(text)

    return cleaned


def _saved_profile_context_items(profile: dict) -> dict[str, list[str]]:
    """Extract concise context tags without adding defaults."""
    profile = profile if isinstance(profile, dict) else {}
    learner = profile.get("learner")
    learner = learner if isinstance(learner, dict) else {}

    # For real-life context, a student's explicitly saved interests are useful
    # first; saved real_world_contexts are included when they are concise.
    contexts = []
    contexts.extend(_profile_list(profile.get("interests")))
    contexts.extend(_profile_list(profile.get("real_world_contexts")))

    return {
        "contexts": list(dict.fromkeys(contexts)),
        "styles": _profile_list(learner.get("learning_style")),
        "needs": _profile_list(profile.get("learning_needs")),
    }


def _top_saved_profile_items(
    profiles: dict[str, dict],
    key: str,
    *,
    limit: int = 4,
) -> list[str]:
    counts: dict[str, int] = {}
    canonical: dict[str, str] = {}

    for profile in profiles.values():
        items = _saved_profile_context_items(profile).get(key, [])
        for item in items:
            normalized = item.casefold()
            counts[normalized] = counts.get(normalized, 0) + 1
            canonical.setdefault(normalized, item)

    ranked = sorted(
        counts,
        key=lambda normalized: (
            -counts[normalized],
            canonical[normalized].casefold(),
        ),
    )
    return [canonical[item] for item in ranked[:limit]]


@st.cache_data(show_spinner=False, ttl=60)
def _cached_class_student_profiles(
    student_ids: tuple[str, ...],
) -> dict[str, dict]:
    return get_runtime_student_profiles(student_ids)


def _render_saved_class_context_snapshot(
    student_ids: list[str],
) -> dict[str, dict]:
    st.divider()
    st.subheader("Class Context Snapshot")
    st.caption(
        "Common patterns from saved student profiles. "
        "Only persisted profile values are shown here."
    )

    try:
        profiles = _cached_class_student_profiles(
            tuple(sorted(student_ids))
        )
    except CurriculumRepositoryError as exc:
        print(
            "CLASS PROFILE READ ERROR:",
            repr(exc),
            flush=True,
        )
        st.info(
            "Saved learner-profile context is currently unavailable."
        )
        return {}

    contexts = _top_saved_profile_items(
        profiles,
        "contexts",
        limit=4,
    )
    styles = _top_saved_profile_items(
        profiles,
        "styles",
        limit=4,
    )
    needs = _top_saved_profile_items(
        profiles,
        "needs",
        limit=4,
    )

    cards = [
        ("Common real-life contexts", contexts),
        ("Learning style pattern", styles),
        ("Shared learning needs", needs),
    ]

    columns = st.columns(3)

    for column, (label, values) in zip(columns, cards):
        with column:
            with st.container(border=True):
                st.caption(label)

                if values:
                    st.markdown(
                        "**" + " · ".join(values) + "**"
                    )
                else:
                    st.markdown("**No saved pattern yet**")

    return profiles


def _group_student_names(group: dict) -> list[str]:
    students = group.get("students", []) if isinstance(group, dict) else []
    if isinstance(students, str):
        students = [item.strip() for item in students.split(",") if item.strip()]
    if not isinstance(students, list):
        return []
    return [
        " ".join(str(student or "").split())
        for student in students
        if str(student or "").strip()
    ]


def _normalized_group_token(value: str) -> str:
    return " ".join(str(value or "").casefold().split())


def _best_ai_group_for_members(
    groups: list[dict],
    member_names: list[str],
) -> dict:
    """Return the existing AI group with the strongest member overlap."""
    wanted = {
        _normalized_group_token(name)
        for name in member_names
        if str(name or "").strip()
    }
    if len(wanted) < 2:
        return {}

    best = {}
    best_score = 0
    for group in groups or []:
        if not isinstance(group, dict):
            continue
        names = {
            _normalized_group_token(name)
            for name in _group_student_names(group)
        }
        overlap = len(wanted & names)
        if overlap > best_score and overlap >= 2:
            best = group
            best_score = overlap
    return best


def _common_saved_preferences(
    member_records: list[dict],
    anchor_preference: str,
) -> list[str]:
    """Return preferences explicitly saved by every student in this group."""
    if not member_records:
        return [anchor_preference] if anchor_preference else []

    shared: set[str] | None = None
    canonical: dict[str, str] = {}
    for record in member_records:
        current = set()
        for preference in record.get("preferences", []):
            key = _normalized_group_token(preference)
            if not key:
                continue
            current.add(key)
            canonical.setdefault(key, preference)
        shared = current if shared is None else shared & current

    ordered = []
    anchor_key = _normalized_group_token(anchor_preference)
    if shared and anchor_key in shared:
        ordered.append(canonical.get(anchor_key, anchor_preference))
    for key in sorted(shared or set()):
        value = canonical.get(key, key)
        if value not in ordered:
            ordered.append(value)
    return ordered or ([anchor_preference] if anchor_preference else [])


def _preference_first_group_suggestions(
    rows: list[dict],
    profiles: dict[str, dict],
    class_insights: dict,
    *,
    limit: int = 4,
) -> list[dict]:
    """Build one preference-first small-group plan.

    Group membership starts from explicitly saved student preferences. Skill
    compatibility is a secondary constraint: when the Class Overview Agent has
    already produced a skill-based small group, its overlap is used to keep only
    students who can reasonably work on the same learning focus. Otherwise a
    shared current topic is required.

    The old ``small_groups`` and ``contextualized_groups`` outputs may supply
    grounding for the learning focus / teacher move, but they are not rendered
    as separate sections.
    """
    records = []
    seen_ids = set()
    name_counts = {}
    for row in rows:
        name_counts.setdefault(_normalized_group_token(row.get('Student')), set()).add(str(row.get('Student ID') or ''))
    for row in rows:
        student_id = str(row.get("Student ID") or "").strip()
        if not student_id or student_id in seen_ids:
            continue
        seen_ids.add(student_id)
        profile = profiles.get(student_id, {}) if isinstance(profiles, dict) else {}
        preferences = _saved_profile_context_items(profile).get("contexts", [])
        if not preferences:
            continue

        focus = _clean_text(
            _row_text(
                row,
                "Current topic",
                "Lowest mastery area",
                default="",
            ),
            "",
        )
        if focus in {"No topic recorded", "No mastery data", "—"}:
            focus = ""

        records.append(
            {
                "student_id": student_id,
                "name": str(row.get("Student") or student_id or "Student").strip(),
                "display_name": (f"{row.get('Student')} ({student_id})"
                                 if len(name_counts.get(_normalized_group_token(row.get('Student')), set())) > 1
                                 else str(row.get('Student') or student_id)),
                "preferences": preferences,
                "focus": focus,
                "row": row,
            }
        )

    preference_buckets: dict[str, dict] = {}
    for record in records:
        preference_keys = set()
        for preference in record["preferences"]:
            key = _normalized_group_token(preference)
            if not key or key in preference_keys:
                continue
            preference_keys.add(key)
            bucket = preference_buckets.setdefault(
                key,
                {"label": preference, "records": []},
            )
            bucket["records"].append(record)

    ranked_preferences = sorted(
        preference_buckets.values(),
        key=lambda bucket: (
            -len(bucket["records"]),
            str(bucket["label"]).casefold(),
        ),
    )

    ai_small_groups = (
        class_insights.get("small_groups", [])
        if isinstance(class_insights, dict)
        else []
    )
    ai_context_groups = (
        class_insights.get("contextualized_groups", [])
        if isinstance(class_insights, dict)
        else []
    )

    assigned: set[str] = set()
    suggestions = []

    for bucket in ranked_preferences:
        candidates = [
            record
            for record in bucket["records"]
            if record["student_id"] not in assigned
        ]
        if len(candidates) < 2:
            continue

        candidate_names = [record["name"] for record in candidates]
        skill_group = _best_ai_group_for_members(
            ai_small_groups,
            candidate_names,
        )

        # Preference is primary. Skill grouping is only the compatibility gate.
        if skill_group:
            skill_names = {
                _normalized_group_token(name)
                for name in _group_student_names(skill_group)
            }
            members = [
                record
                for record in candidates
                if _normalized_group_token(record["name"]) in skill_names
            ]
        else:
            focus_buckets: dict[str, list[dict]] = {}
            for record in candidates:
                focus_key = _normalized_group_token(record["focus"])
                if focus_key:
                    focus_buckets.setdefault(focus_key, []).append(record)
            members = max(
                focus_buckets.values(),
                key=len,
                default=[],
            )

        if len(members) < 2:
            continue

        member_names = [record["name"] for record in members]
        shared_preferences = _common_saved_preferences(
            members,
            str(bucket["label"]),
        )

        learning_focus = ""
        if skill_group:
            learning_focus = _clean_text(
                skill_group.get("group_name"),
                "",
            )
        if not learning_focus:
            focus_counts: dict[str, int] = {}
            focus_labels: dict[str, str] = {}
            for record in members:
                focus = record["focus"]
                key = _normalized_group_token(focus)
                if key:
                    focus_counts[key] = focus_counts.get(key, 0) + 1
                    focus_labels.setdefault(key, focus)
            if focus_counts:
                best_focus = max(
                    focus_counts,
                    key=lambda key: (
                        focus_counts[key],
                        focus_labels[key].casefold(),
                    ),
                )
                learning_focus = focus_labels[best_focus]
        learning_focus = learning_focus or "Shared current math focus"

        context_group = _best_ai_group_for_members(
            ai_context_groups,
            member_names,
        )
        activity = _clean_text(
            context_group.get("teacher_move")
            if context_group
            else "",
            "",
        )
        if not activity and skill_group:
            activity = _clean_text(
                skill_group.get("suggested_action"),
                "",
            )
        if not activity:
            preference_text = " / ".join(shared_preferences[:2])
            activity = (
                f"Use {preference_text} as the shared context while students work on "
                f"{learning_focus}. Keep the mathematics aligned to their current course "
                "work and ask students to explain the relationship they notice."
            )

        suggestions.append(
            {
                "group_name": " & ".join(shared_preferences[:2])
                or str(bucket["label"]),
                "students": [record["display_name"] for record in members],
                "shared_preferences": shared_preferences,
                "learning_focus": learning_focus,
                "recommended_activity": activity,
            }
        )
        assigned.update(record["student_id"] for record in members)

        if len(suggestions) >= limit:
            break

    return suggestions


def _render_preference_first_small_groups(groups: list[dict]) -> None:
    """Render the single merged grouping section shown to teachers."""
    st.divider()
    st.subheader("Suggested Small Groups")
    st.caption(
        "Groups start from students' saved preferences, then use compatible "
        "learning needs to keep each activity instructionally focused."
    )

    if not groups:
        st.info(
            "No preference-aligned small group with a compatible learning focus "
            "is available yet."
        )
        return

    for group in groups:
        with st.container(border=True):
            st.markdown(
                f"#### {group.get('group_name', 'Preference group')}"
            )
            st.write(
                "**Students:** "
                + ", ".join(group.get("students", []))
            )
            st.write(
                "**Shared Preferences:** "
                + " · ".join(group.get("shared_preferences", []))
            )
            st.write(
                "**Learning Focus:** "
                + str(group.get("learning_focus") or "Shared current math focus")
            )
            st.info(
                "**Recommended Activity:** "
                + str(group.get("recommended_activity") or "")
            )


def _status_from_score(score):
    if score is None:
        return "No data"

    if score < 50:
        return "🔴 Needs support"

    if score < 75:
        return "🟡 Developing"

    return "🟢 Proficient"


def _latest_signal(student: dict) -> dict:
    signals = student.get("current_signals") or {}

    if signals.get("concept"):
        return signals

    history = student.get("signals_history") or []

    if history:
        return history[-1]

    return {}


def _student_row(student_id: str) -> tuple[dict, dict]:
    student = load_student(student_id)

    name = student.get(
        "name",
        student_id.capitalize(),
    )

    signals = _latest_signal(student)
    mastery = student.get("mastery") or {}
    sessions = student.get("sessions") or []

    topic = _clean_text(
        signals.get("concept")
        or student.get("current_topic")
        or "No topic recorded"
    )

    topic = readable_topic(topic, micro_skill_id=signals.get('micro_skill_id', ''))
    engagement = _clean_text(
        signals.get("engagement"),
        "No recent data",
    )

    misconception = signals.get("misconception")
    misconception_text = (
        _clean_text(misconception)
        if _has_misconception(misconception)
        else "—"
    )

    next_support = _clean_text(
        signals.get("next_support"),
        "No next support recorded",
    )

    if mastery:
        valid_mastery = {
            skill: max(0.0, min(100.0, float(score)))
            for skill, score in mastery.items()
            if isinstance(score, (int, float))
        }
    else:
        valid_mastery = {}

    if valid_mastery:
        lowest_skill = min(
            valid_mastery,
            key=valid_mastery.get,
        )
        lowest_score = round(valid_mastery[lowest_skill])
        average_mastery = round(
            sum(valid_mastery.values())
            / len(valid_mastery)
        )
    else:
        lowest_skill = "No mastery data"
        lowest_score = None
        average_mastery = None

    context_summary = summarize_context_profile_for_class(student)

    row = {
        "Student ID": student_id,
        "Student": name,
        "Current topic": topic,
        "Engagement": engagement,
        "Sessions": len(sessions),
        "Average mastery": average_mastery,
        "Lowest mastery area": lowest_skill,
        "Lowest mastery score": lowest_score,
        "Support status": _status_from_score(lowest_score),
        "Latest misconception": misconception_text,
        "Recommended next support": next_support,
        "Learning style": context_summary.get("learning_style", "—"),
        "Math confidence": context_summary.get("math_confidence", "—"),
        "Preferred contexts": context_summary.get("preferred_contexts", "—"),
        "Contextual learning needs": context_summary.get("learning_needs", "—"),
        "Contextualization move": context_summary.get("contextualization_move", "—"),
    }

    return row, valid_mastery

@st.cache_data(show_spinner=False, ttl=600)
def _cached_class_overview_insights(class_json: str) -> dict:
    return generate_class_overview_insights(
        json.loads(class_json)
    )


def _class_json_for_agent(
    rows: list[dict],
    mastery_values_by_skill: dict,
) -> str:
    skill_averages = []

    for skill, scores in mastery_values_by_skill.items():
        if not scores:
            continue

        skill_averages.append(
            {
                "skill": skill,
                "average_mastery": round(sum(scores) / len(scores)),
                "student_count": len(scores),
            }
        )

    compact = {
        "students": rows,
        "skill_averages": sorted(
            skill_averages,
            key=lambda item: item["average_mastery"],
        ),
        "note": (
            "These are tutoring signals and mastery estimates, "
            "not formal assessment results."
        ),
    }

    return json.dumps(
        compact,
        ensure_ascii=False,
        sort_keys=True,
    )

def render():
    st.subheader("Class Overview")
    st.caption(
        "A class-wide snapshot of mastery, engagement, "
        "learning activity, and support needs."
    )

    student_ids = [
        student_id
        for student_id in dict.fromkeys(list_student_ids())
        if student_id not in EXCLUDED_STUDENT_IDS
    ]

    if not student_ids:
        st.info("No student profiles are available yet.")
        return

    rows = []
    mastery_values_by_skill = {}

    for student_id in student_ids:
        row, valid_mastery = _student_row(student_id)
        rows.append(row)

        for skill, score in valid_mastery.items():
            mastery_values_by_skill.setdefault(
                skill,
                [],
            ).append(score)

    class_df = pd.DataFrame(rows)

    students_needing_support = sum(
        1
        for row in rows
        if _row_number(
            row,
            "Lowest mastery score",
            "Lowest score",
            default=100,
        ) < 50
    )

    active_students = sum(
        1
        for row in rows
        if _row_text(row, "Engagement").strip().lower()
        in {"active", "engaged", "persistent"}
    )

    misconception_alerts = sum(
        1
        for row in rows
        if _has_misconception(
            _row_text(row, "Latest misconception", default="—")
        )
    )

    total_sessions = sum(
        int(_row_number(row, "Sessions", default=0))
        for row in rows
    )

    average_class_mastery_values = [
        _row_number(row, "Average mastery", default=0)
        for row in rows
        if row.get("Average mastery") is not None
    ]

    average_class_mastery = (
        round(
            sum(average_class_mastery_values)
            / len(average_class_mastery_values)
        )
        if average_class_mastery_values
        else None
    )

    class_insights = _cached_class_overview_insights(
        _class_json_for_agent(
            rows,
            mastery_values_by_skill,
        )
    )
    # ---------------------------------------------------------
    # Class-level metrics
    # ---------------------------------------------------------
    col1, col2, col3, col4, col5 = st.columns(5)

    with col1:
        with st.container(border=True):
            st.caption("Students")
            st.markdown(f"## {len(student_ids)}")

    with col2:
        with st.container(border=True):
            st.caption("Need Support")
            st.markdown(f"## {students_needing_support}")

    with col3:
        with st.container(border=True):
            st.caption("Active Students")
            st.markdown(f"## {active_students}")

    with col4:
        with st.container(border=True):
            st.caption("Saved Sessions")
            st.markdown(f"## {total_sessions}")

    with col5:
        with st.container(border=True):
            st.caption("Avg. Mastery")
            st.markdown(
                f"## {average_class_mastery}%"
                if average_class_mastery is not None
                else "## —"
            )

    # Class Context Snapshot now reads public.student_profiles directly.
    # Reuse those exact persisted preferences for preference-first grouping.
    saved_profiles = _render_saved_class_context_snapshot(student_ids)

    st.divider()
    st.subheader("AI Class Insights")
    st.caption(class_insights.get("generated_by", "Class Overview Agent"))

    class_summary = class_insights.get("class_summary")
    priority_focus = class_insights.get("priority_focus")
    watch_next = class_insights.get("watch_next")

    if class_summary:
        st.info(class_summary)

    insight_col1, insight_col2 = st.columns(2)

    with insight_col1:
        with st.container(border=True):
            st.markdown("#### Priority Focus")
            st.write(priority_focus or "No class-level priority generated yet.")

    with insight_col2:
        with st.container(border=True):
            st.markdown("#### Watch Next")
            st.write(watch_next or "No watch item generated yet.")

    merged_groups = _preference_first_group_suggestions(
        rows,
        saved_profiles,
        class_insights,
    )
    _render_preference_first_small_groups(merged_groups)

    st.divider()
    # ---------------------------------------------------------
    # Student table
    # ---------------------------------------------------------
    st.subheader("Student Learning Snapshot")

    support_filter = st.multiselect(
        "Filter by support status",
        options=[
            "🔴 Needs support",
            "🟡 Developing",
            "🟢 Proficient",
            "No data",
        ],
        default=[],
    )

    filtered_df = class_df

    if support_filter:
        filtered_df = class_df[
            class_df["Support status"].isin(
                support_filter
            )
        ]

    summary_columns = [
        "Student",
        "Current topic",
        "Engagement",
        "Sessions",
        "Average mastery",
        "Lowest mastery area",
        "Lowest mastery score",
        "Support status",
        "Latest misconception",
    ]

    display_df = filtered_df[
        [
            column
            for column in summary_columns
            if column in filtered_df.columns
        ]
    ].copy()

    st.dataframe(
        display_df,
        hide_index=True,
        width="stretch",
    )

    with st.expander("Detailed support recommendations", expanded=False):
        for _, row in filtered_df.iterrows():
            with st.container(border=True):
                st.markdown(
                    f"**{row.get('Student', 'Student')}**"
                )
                st.write(
                    "**Current topic:** "
                    + str(row.get("Current topic", "—"))
                )
                st.write(
                    "**Recommended next support:** "
                    + str(row.get("Recommended next support", "—"))
                )
                st.write(
                    "**Preferred contexts:** "
                    + str(row.get("Preferred contexts", "—"))
                )
                st.write(
                    "**Learning style:** "
                    + str(row.get("Learning style", "—"))
                )
                st.write(
                    "**Contextualization move:** "
                    + str(row.get("Contextualization move", "—"))
                )

    # ---------------------------------------------------------
    # CSV export
    # ---------------------------------------------------------
    st.divider()

    csv_data = class_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="⬇️ Download Class Summary CSV",
        data=csv_data,
        file_name="mathbridge_class_summary.csv",
        mime="text/csv",
        width="stretch",
    )
