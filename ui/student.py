"""Student runtime for one database-governed curriculum graph.

The student page has no course-topic router, generic problem generator, RAG
grounding panel, generic visual planner, or heuristic answer evaluator. A turn
must be owned by an approved textbook source task or approved original
practice template, and all instructional records shown here come from the same
Supabase curriculum graph.
"""

from __future__ import annotations

import time
from typing import Any

import streamlit as st

from ai.contextualization import (
    build_contextualization_context,
    normalize_language_preference,
)
from ai.source_task_repository import (
    get_runtime_task_catalog,
    get_runtime_task_graph,
    get_source_task_runtime_context,
    get_source_task_visual_plan,
    record_source_task_answer_evidence,
    resolve_runtime_source_task,
)
from ai.curriculum_grounding import (
    current_step,
    current_step_kind,
    initial_learning_state,
    normalise_learning_state,
)
from ai.learning_evidence import record_curriculum_learning_event
from ai.practice_template_runtime import (
    is_practice_template_task,
    record_practice_template_attempt,
)
from ai.tutor_chain import get_tutor_response_payload_with_context
from ai.visual_renderer import create_visual
from memory.student_memory import (
    get_context_profile,
    list_student_ids,
    load_student,
    save_session,
    update_signals,
    update_weekly_summary,
)


def _source_task_label(row: dict[str, Any]) -> str:
    title = str(row.get("canonical_title") or row.get("source_task_id") or "")
    task_kind = str(row.get("task_kind") or "")
    origin = str(row.get("task_origin") or "")
    kind = "Class task" if row.get("is_primary") else (
        "Practice" if task_kind in {"practice_template", "staar_aligned_original"}
        or origin in {"original", "staar_indexed_original"} else "Extension"
    )
    return f"{kind}: {title}"


def _source_task_student_prompt(task: dict[str, Any]) -> str:
    """Display the task's authored facts without adding curriculum facts."""
    spec = task.get("task_spec") if isinstance(task.get("task_spec"), dict) else {}
    lines = [str(task.get("canonical_title") or "Teacher-approved class task")]
    if spec.get("context"):
        lines.append(str(spec["context"]))
    for field in ("givens", "base_pair", "given_statements", "subtasks", "graph_sets"):
        values = spec.get(field)
        if not values:
            continue
        items = values if isinstance(values, list) else [values]
        rendered = []
        for item in items:
            if isinstance(item, dict):
                rendered.append(
                    "; ".join(
                        f"{str(key).replace('_', ' ')}: {value}"
                        for key, value in item.items()
                    )
                )
            else:
                rendered.append(str(item))
        if rendered:
            lines.append("Given information: " + " | ".join(rendered))
        break
    actions = spec.get("required_actions")
    if isinstance(actions, list) and actions:
        lines.append("Your task: " + " ".join(str(item) for item in actions))
    options = spec.get("options")
    if isinstance(options, list) and options:
        rendered_options = [
            str(item.get("label") or item.get("option_id") or "").strip()
            for item in options
            if isinstance(item, dict) and str(item.get("label") or item.get("option_id") or "").strip()
        ]
        if rendered_options:
            lines.append("Choices: " + " | ".join(rendered_options))
    return "\n".join(lines)


def _active_source_task() -> dict[str, Any] | None:
    task_id = str(st.session_state.get("active_source_task_id") or "")
    micro_skill_id = str(st.session_state.get("active_source_task_micro_skill_id") or "")
    if not task_id or not micro_skill_id:
        return None
    snapshot = st.session_state.get("active_task_snapshot")
    if isinstance(snapshot, dict) and snapshot.get("source_task_id") == task_id:
        return snapshot
    try:
        return next(
            (
                task
                for task in get_runtime_task_graph(micro_skill_id)
                if task.get("source_task_id") == task_id
            ),
            None,
        )
    except Exception as exc:
        print("SOURCE TASK READ ERROR:", repr(exc), flush=True)
        return None


def _activate_source_task(
    task: dict[str, Any], *, learning_state_override: dict[str, Any] | None = None
) -> bool:
    task_id = str(task.get("source_task_id") or "")
    micro_skill_id = str(task.get("micro_skill_id") or "")
    if not task_id or not micro_skill_id:
        return False
    st.session_state.active_source_task_id = task_id
    st.session_state.active_source_task_micro_skill_id = micro_skill_id
    st.session_state.active_task_snapshot = task
    st.session_state.current_problem_text = _source_task_student_prompt(task)
    st.session_state.problem_solved = False
    st.session_state.hint_level = 0
    try:
        runtime = get_source_task_runtime_context(task)
        workflow = runtime.get("learning_workflow") or {}
    except Exception as exc:
        print("LEARNING WORKFLOW CONTEXT ERROR:", repr(exc), flush=True)
        workflow = {}
    state = (
        normalise_learning_state(learning_state_override, workflow)
        if learning_state_override else initial_learning_state(workflow)
    )
    st.session_state.learning_step_state = state
    plan = get_source_task_visual_plan(task, hint_level=0)
    shown_visual_ids = set()
    if plan.get("needs_visual") and plan.get("visual_id"):
        shown_visual_ids.add(str(plan["visual_id"]))
    st.session_state.shown_visual_ids = shown_visual_ids
    st.session_state.chat_history = [{
        "role": "assistant",
        "content": _source_task_student_prompt(task),
        "needs_visual": bool(plan.get("needs_visual")),
        "visual_type": str(plan.get("visual_type") or "none"),
        "visual_data": plan.get("visual_data") if isinstance(plan.get("visual_data"), dict) else {},
        "image_caption": str(plan.get("image_caption") or "Approved task visual"),
        "reason": str(plan.get("reason") or ""),
    }]
    st.session_state.curriculum_evidence = {
        "source_task": task,
        "retrieval_method": "approved_source_task_graph",
    }
    return True


def _activate_approved_similar_task() -> None:
    """Move through released transfer tasks in the same data-linked skill.

    The ordered pool can contain textbook anchors, STAAR-indexed original
    practice, and other original tasks.  This function knows none of their
    titles or grades; it reads the approved task graph and the author-set
    sequence instead of generating or hard-coding an exercise.
    """
    active = _active_source_task()
    if not active:
        st.info("Choose a teacher-approved class task before starting similar practice.")
        return
    try:
        tasks = get_runtime_task_graph(
            str(active.get("micro_skill_id") or "")
        )
    except Exception as exc:
        print("SIMILAR TASK READ ERROR:", repr(exc), flush=True)
        st.warning("Approved similar tasks could not be loaded.")
        return
    active_id = str(active.get("source_task_id") or "")
    skill_id = str(active.get("micro_skill_id") or "")
    try:
        active_runtime = get_source_task_runtime_context(active)
        workflow = active_runtime.get("learning_workflow") or {}
        learning_state = normalise_learning_state(
            st.session_state.get("learning_step_state"), workflow
        )
    except Exception as exc:
        print("SIMILAR WORKFLOW READ ERROR:", repr(exc), flush=True)
        workflow, learning_state = {}, {}
    if workflow and current_step_kind(workflow, learning_state) not in {"similar", "transfer"}:
        st.info("Complete the current approved evidence step before moving to a similar task.")
        return
    ordered = sorted(
        (task for task in tasks if task.get("source_task_id")),
        key=lambda task: (
            int((task.get("task_spec") or {}).get("similarity_sequence") or task.get("sequence_in_skill") or 0),
            str(task.get("source_task_id") or ""),
        ),
    )
    history_by_skill = st.session_state.get("similar_task_history") or {}
    seen = set(history_by_skill.get(skill_id) or [])
    alternatives = [
        task for task in ordered
        if str(task.get("source_task_id") or "") not in seen | {active_id}
    ]
    if not alternatives:
        # One full cycle is complete. Restart the author-approved progression
        # without ever choosing an unapproved or generated task.
        seen = {active_id}
        alternatives = [
            task for task in ordered
            if str(task.get("source_task_id") or "") not in seen
        ]
    if not alternatives:
        st.info(
            "No other teacher-approved similar task has been released for this "
            "micro-skill yet. Add an approved practice task to enable this button."
        )
        return
    selected = alternatives[0]
    history_by_skill[skill_id] = list(seen | {active_id, str(selected.get("source_task_id") or "")})
    st.session_state.similar_task_history = history_by_skill
    if learning_state:
        record_curriculum_learning_event(
            student_id=str(st.session_state.active_student_id),
            task=active,
            learning_state=learning_state,
            event_type="similar_task_selected",
            outcome="similar_task_selected",
            payload={"next_source_task_id": selected.get("source_task_id")},
        )
    _activate_source_task(selected, learning_state_override=learning_state or None)
    st.rerun()


def _render_source_task_picker() -> dict[str, Any] | None:
    try:
        catalog = get_runtime_task_catalog()
    except Exception as exc:
        print("SOURCE TASK CATALOG ERROR:", repr(exc), flush=True)
        st.warning("Approved class tasks could not be loaded.")
        return None
    if not catalog:
        st.info("No teacher-approved task is enabled for student runtime yet.")
        return None

    by_id = {str(item["source_task_id"]): item for item in catalog if item.get("source_task_id")}
    selected_id = st.selectbox(
        "Teacher-approved class task",
        options=[""] + list(by_id),
        format_func=lambda task_id: "Choose a task" if not task_id else _source_task_label(by_id[task_id]),
        key="source_task_picker",
    )
    if not selected_id:
        return _active_source_task()

    active = _active_source_task()
    if active and active.get("source_task_id") == selected_id:
        return active
    selected = by_id[selected_id]
    try:
        graph = get_runtime_task_graph(str(selected.get("micro_skill_id") or ""))
        task = next((item for item in graph if item.get("source_task_id") == selected_id), None)
    except Exception as exc:
        print("SOURCE TASK GRAPH ERROR:", repr(exc), flush=True)
        task = None
    if task and _activate_source_task(task):
        return task
    st.warning("The selected task is not available in the approved runtime graph.")
    return None


def _language_preference(student: dict[str, Any]) -> str:
    profile = get_context_profile(student)
    learner = profile.get("learner") if isinstance(profile, dict) else {}
    return normalize_language_preference(
        (learner or {}).get("language_preference", "English")
    )


def _build_signals(
    *, source_task: dict[str, Any] | None, response_payload: dict[str, Any], hint_level: int,
    learning_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    support_count = int(st.session_state.get("support_request_count", 0))
    engagement = "Moderate" if len(st.session_state.get("chat_history", [])) >= 4 else "Low"
    if not source_task:
        return {
            "concept": "General math support (not yet curriculum-tracked)",
            "misconception": "—",
            "hints_used": "Not tracked without an approved task",
            "engagement": engagement,
            "next_support": "Ask a math question, or choose an approved task to track skill evidence.",
            "skill_diagnosis": {
                "target_skill": "No approved micro-skill selected",
                "confidence": "not_available",
                "next_diagnostic_question": "Choose an approved task when you want tracked feedback.",
                "missing_prerequisite_skills": [],
                "possible_misconceptions": [],
            },
        }

    runtime = get_source_task_runtime_context(source_task)
    micro_skill = runtime.get("micro_skill") or {}
    target_skill = str(
        micro_skill.get("student_friendly_label")
        or micro_skill.get("canonical_name")
        or micro_skill.get("micro_skill_id")
        or source_task.get("micro_skill_id")
    )
    next_level = min(max(int(hint_level), 0) + 1, 5)
    next_hint = next(
        (
            str(item.get("hint_text") or "").strip()
            for item in runtime.get("hints") or []
            if isinstance(item, dict)
            and int(item.get("level") or 0) == next_level
            and str(item.get("hint_text") or "").strip()
        ),
        "",
    )
    task_check = response_payload.get("misconception_check")
    task_check = task_check if isinstance(task_check, dict) else {}
    selected_misconception_id = str(
        task_check.get("misconception_id")
        or response_payload.get("misconception_id")
        or ""
    )
    selected_misconception = next(
        (
            item
            for item in runtime.get("misconceptions") or []
            if isinstance(item, dict)
            and str(item.get("misconception_id") or "") == selected_misconception_id
        ),
        {},
    )
    error_pattern = str(
        task_check.get("error_pattern")
        or selected_misconception.get("error_pattern")
        or ""
    ).strip()
    confirmation = str(
        task_check.get("confirm_question")
        or selected_misconception.get("confirm_question")
        or ""
    ).strip()
    possible = [error_pattern] if error_pattern else []
    next_support = next_hint or confirmation or "Use the next approved task hint."
    return {
        "concept": target_skill,
        # This is an approved task check triggered by validator evidence, not
        # a generic model guess based on conversation keywords.
        "misconception": possible[0] if possible else "—",
        "hints_used": f"{support_count} student help request(s)",
        "vocabulary_access": str((learning_state or {}).get("vocabulary_status") or "not checked"),
        "learning_step": str((current_step(runtime.get("learning_workflow") or {}, learning_state) or {}).get("step_kind") or "not released"),
        "confirmed_misconception": str((learning_state or {}).get("confirmed_misconception_id") or "—"),
        "engagement": engagement,
        "next_support": next_support,
        "skill_diagnosis": {
            "target_skill": target_skill,
            "confidence": "approved_task_evidence",
            "next_diagnostic_question": next_support,
            "missing_prerequisite_skills": runtime.get("prerequisites") or [],
            "possible_misconceptions": possible,
            "evidence_rule_ids": [
                item.get("evidence_rule_id")
                for item in runtime.get("evidence_rules") or []
                if isinstance(item, dict) and item.get("evidence_rule_id")
            ],
        },
    }


def _record_turn(user_text: str, *, student_intent_override: str | None = None) -> None:
    started = time.perf_counter()
    student_id = str(st.session_state.active_student_id)
    student = load_student(student_id)
    source_task = _active_source_task()
    if not source_task:
        try:
            source_task = resolve_runtime_source_task(user_text)
        except Exception as exc:
            print("SOURCE TASK ROUTING ERROR:", repr(exc), flush=True)
        if source_task:
            _activate_source_task(source_task)

    hint_level = int(st.session_state.get("hint_level", 0))
    learning_state = st.session_state.get("learning_step_state") or {}
    st.session_state.session_saved = False
    st.session_state.chat_history.append({"role": "user", "content": user_text})
    context = build_contextualization_context(
        student=student,
        current_problem=str(st.session_state.get("current_problem_text") or ""),
        curriculum_context="",
        signals=st.session_state.get("signals", {}),
    )
    with st.spinner("Thinking..."):
        response_payload, retrieval = get_tutor_response_payload_with_context(
            user_text,
            st.session_state.chat_history[:-1],
            hint_level=hint_level,
            current_problem_text=str(st.session_state.get("current_problem_text") or ""),
            contextualization_context=context,
            response_language=_language_preference(student),
            source_task=source_task,
            student_intent_override=student_intent_override,
            learning_state=learning_state,
        )

    next_learning_state = response_payload.get("learning_state")
    if isinstance(next_learning_state, dict):
        st.session_state.learning_step_state = next_learning_state
        st.session_state.hint_level = min(max(int(next_learning_state.get("hint_level") or 0), 0), 5)
    else:
        next_learning_state = learning_state

    is_answer_attempt = bool(response_payload.get("is_answer_attempt"))
    task_complete = bool(response_payload.get("is_correct_answer"))
    if task_complete and bool(response_payload.get("source_task_evaluation")):
        st.session_state.problem_solved = True
    if source_task and not isinstance(response_payload.get("learning_state"), dict) and str(response_payload.get("student_intent") or "") == "request_hint":
        st.session_state.hint_level = min(hint_level + 1, 5)
    math_performance = str(response_payload.get("math_performance") or next_learning_state.get("math_performance") or "")
    # The legacy answer tables retain deterministic answer audit records only
    # after language access has been resolved.  The normalized ledger below
    # records *every* workflow step, including vocabulary evidence.
    if source_task and is_answer_attempt and math_performance != "language_barrier_unresolved":
        vocabulary_support_needed = (
            str(response_payload.get("vocabulary_status") or next_learning_state.get("vocabulary_status") or "")
            in {"vocabulary_support_needed", "successful_after_rephrasing"}
            or math_performance == "successful_after_rephrasing"
        )
        if is_practice_template_task(source_task):
            record_practice_template_attempt(
                student_id=student_id,
                task=source_task,
                response=user_text,
                validation=response_payload.get("practice_template_validation") or {},
                hint_level=hint_level,
                vocabulary_support_needed=vocabulary_support_needed,
            )
        else:
            record_source_task_answer_evidence(
                student_id=student_id,
                source_task=source_task,
                is_correct=task_complete,
                evidence_is_correct=bool(response_payload.get("evidence_is_correct")),
                hint_level=hint_level,
                strategy=str(response_payload.get("student_intent") or "answer_attempt"),
                answer_status=str(response_payload.get("answer_status") or "not_yet_validated"),
                matched_relationship_ids=response_payload.get("matched_relationship_ids", []),
                explanation_quality=str(response_payload.get("explanation_quality") or "not_yet_validated"),
                vocabulary_support_needed=vocabulary_support_needed,
            )
    if source_task and not is_answer_attempt:
        st.session_state.support_request_count = int(st.session_state.get("support_request_count", 0)) + 1

    if source_task:
        record_curriculum_learning_event(
            student_id=student_id,
            task=source_task,
            learning_state=next_learning_state if isinstance(next_learning_state, dict) else {},
            event_type=str(response_payload.get("learning_event_type") or ("answer_attempt" if is_answer_attempt else "student_support_turn")),
            outcome=str(response_payload.get("learning_outcome") or response_payload.get("answer_status") or "not_yet_classified"),
            correctness=(bool(response_payload.get("evidence_is_correct")) if is_answer_attempt else None),
            vocabulary_status=str(response_payload.get("vocabulary_status") or next_learning_state.get("vocabulary_status") or "not_checked"),
            vocabulary_ids=list(next_learning_state.get("vocabulary_ids") or []),
            math_performance=math_performance or "not_yet_classified",
            possible_misconception_id=str(response_payload.get("possible_misconception_id") or next_learning_state.get("possible_misconception_id") or ""),
            confirmed_misconception_id=str(response_payload.get("confirmed_misconception_id") or next_learning_state.get("confirmed_misconception_id") or ""),
            response_text=user_text,
            payload={
                "answer_status": response_payload.get("answer_status"),
                "explanation_quality": response_payload.get("explanation_quality"),
                "workflow_transition": response_payload.get("workflow_transition"),
            },
        )

    visual_plan = get_source_task_visual_plan(
        source_task,
        hint_level=st.session_state.get("hint_level", 0),
        requested_visual_id=response_payload.get("requested_visual_id"),
        requested_visual_role=response_payload.get("requested_visual_role"),
        vocabulary_ids=next_learning_state.get("vocabulary_ids") if isinstance(next_learning_state, dict) else [],
        misconception_id=str(next_learning_state.get("possible_misconception_id") or "") if isinstance(next_learning_state, dict) else "",
    ) if source_task else {}
    visual_id = str(visual_plan.get("visual_id") or "")
    shown_visual_ids = set(st.session_state.get("shown_visual_ids") or [])
    if visual_id and visual_id in shown_visual_ids:
        visual_plan = {"needs_visual": False, "visual_type": "none", "visual_data": {}, "reason": "Approved visual already shown for this task."}
    elif visual_plan.get("needs_visual") and visual_id:
        shown_visual_ids.add(visual_id)
        st.session_state.shown_visual_ids = shown_visual_ids
    # A database visual is shown once at the author-specified point in the
    # hint ladder. It is never selected or redrawn by an LLM.
    assistant = {
        "role": "assistant",
        "content": str(response_payload.get("answer") or ""),
        "needs_visual": bool(visual_plan.get("needs_visual")),
        "visual_type": str(visual_plan.get("visual_type") or "none"),
        "visual_data": visual_plan.get("visual_data") if isinstance(visual_plan.get("visual_data"), dict) else {},
        "image_caption": str(visual_plan.get("image_caption") or "Approved task visual"),
        "reason": str(visual_plan.get("reason") or ""),
    }
    st.session_state.chat_history.append(assistant)
    st.session_state.curriculum_evidence = retrieval
    signals = _build_signals(
        source_task=source_task,
        response_payload=response_payload,
        hint_level=hint_level,
        learning_state=next_learning_state if isinstance(next_learning_state, dict) else {},
    )
    st.session_state.signals = signals
    st.session_state.current_topic = signals.get("concept")
    if source_task:
        update_signals(student_id, signals)
        update_weekly_summary(student_id)
    st.session_state.last_timings = {
        "source_task_runtime": time.perf_counter() - started,
        "is_answer_attempt": 1.0 if is_answer_attempt else 0.0,
        "is_correct_answer": 1.0 if task_complete else 0.0,
    }
    st.rerun()


def _render_messages() -> None:
    for message in st.session_state.get("chat_history", []):
        with st.chat_message(message.get("role", "assistant")):
            st.markdown(str(message.get("content") or ""))
            if message.get("role") != "assistant" or not message.get("needs_visual"):
                continue
            image = create_visual(
                str(message.get("visual_type") or "none"),
                message.get("visual_data") if isinstance(message.get("visual_data"), dict) else {},
            )
            if image is not None:
                st.image(
                    image,
                    caption=str(message.get("image_caption") or "Approved task visual"),
                    use_container_width=True,
                )


def _render_signals() -> None:
    signals = st.session_state.get("signals") or {}
    st.subheader("Learning Evidence")
    for label, key in (
        ("Micro-skill", "concept"),
        ("Current learning step", "learning_step"),
        ("Vocabulary access", "vocabulary_access"),
        ("Possible misconception", "misconception"),
        ("Confirmed misconception", "confirmed_misconception"),
        ("Hint usage", "hints_used"),
        ("Next support", "next_support"),
    ):
        st.markdown(f"**{label}**")
        st.caption(str(signals.get(key) or "—"))

    diagnosis = signals.get("skill_diagnosis") or {}
    if isinstance(diagnosis, dict) and diagnosis:
        with st.expander("Database-governed diagnosis", expanded=False):
            for label, key in (
                ("Target skill", "target_skill"),
                ("Next check", "next_diagnostic_question"),
            ):
                if diagnosis.get(key):
                    st.caption(f"{label}: {diagnosis[key]}")
            for label, key in (
                ("Prerequisites", "missing_prerequisite_skills"),
                ("Possible misconceptions", "possible_misconceptions"),
            ):
                values = diagnosis.get(key) or []
                if values:
                    st.caption(f"{label}: " + "; ".join(str(value) for value in values))


def _render_curriculum_evidence() -> None:
    st.subheader("Approved Curriculum Task")
    task = _active_source_task()
    if not task:
        st.info("Choose a teacher-approved class task to load its curriculum graph.")
        return
    try:
        runtime = get_source_task_runtime_context(task)
    except Exception as exc:
        print("SOURCE TASK CONTEXT ERROR:", repr(exc), flush=True)
        st.warning("The approved curriculum graph could not be loaded.")
        return

    micro_skill = runtime.get("micro_skill") or {}
    st.caption(f"Source task: {runtime.get('source_task_id')}")
    st.markdown(f"**{runtime.get('canonical_title') or task.get('canonical_title')}**")
    target = (
        micro_skill.get("student_friendly_learning_target")
        or micro_skill.get("learning_target")
        or micro_skill.get("canonical_name")
        or micro_skill.get("student_friendly_label")
    )
    if target:
        st.write(target)

    for heading, key, fields in (
        ("Vocabulary", "vocabulary", ("term", "definition")),
        ("Misconceptions to check", "misconceptions", ("error_pattern", "confirm_question")),
    ):
        rows = runtime.get(key) or []
        if not rows:
            continue
        with st.expander(heading, expanded=False):
            for row in rows:
                if not isinstance(row, dict):
                    continue
                for field in fields:
                    value = str(row.get(field) or "").strip()
                    if value:
                        st.write(value)

    prerequisites = runtime.get("prerequisites") or []
    if prerequisites:
        with st.expander("Prerequisites", expanded=False):
            for prerequisite in prerequisites:
                st.write(prerequisite)
    rule_ids = [
        str(item.get("evidence_rule_id"))
        for item in runtime.get("evidence_rules") or []
        if isinstance(item, dict) and item.get("evidence_rule_id")
    ]
    if rule_ids:
        st.caption("Approved evidence rule: " + ", ".join(rule_ids))


def _init_state() -> None:
    defaults = {
        "active_student_id": st.session_state.get("student_id", "alex"),
        "chat_history": [],
        "signals": {},
        "curriculum_evidence": {},
        "session_saved": False,
        "hint_level": 0,
        "current_problem_text": "",
        "problem_solved": False,
        "support_request_count": 0,
        "active_source_task_id": "",
        "active_source_task_micro_skill_id": "",
        "active_task_snapshot": {},
        "similar_task_history": {},
        "shown_visual_ids": set(),
        "learning_step_state": {},
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value
    st.session_state.student_id = st.session_state.active_student_id


def get_allowed_student_ids() -> list[str]:
    if st.session_state.get("role") == "Student":
        memory_file = str(st.session_state.get("memory_file") or "")
        username = str(st.session_state.get("username") or "")
        if memory_file:
            return [memory_file.removesuffix(".json")]
        if username:
            return [username]
    return list_student_ids()


def _start_new_session() -> None:
    st.session_state.chat_history = []
    st.session_state.signals = {}
    st.session_state.curriculum_evidence = {}
    st.session_state.session_saved = False
    st.session_state.hint_level = 0
    st.session_state.current_problem_text = ""
    st.session_state.problem_solved = False
    st.session_state.support_request_count = 0
    st.session_state.active_source_task_id = ""
    st.session_state.active_source_task_micro_skill_id = ""
    st.session_state.active_task_snapshot = {}
    st.session_state.similar_task_history = {}
    st.session_state.shown_visual_ids = set()
    st.session_state.learning_step_state = {}
    st.session_state.source_task_picker = ""
    st.rerun()


def _end_session(student_id: str) -> None:
    signals = st.session_state.get("signals") or {}
    if not st.session_state.get("chat_history"):
        st.warning("There is no conversation to save yet.")
        return
    save_session(
        student_id,
        {
            "topic": signals.get("concept", "Not recorded"),
            "signals": signals,
            "source_task_id": st.session_state.get("active_source_task_id") or None,
            "mastery_update": {
                "updated": False,
                "reason": "source_task_evidence_requires_approved_aggregation_or_teacher_review",
            },
        },
    )
    st.session_state.session_saved = True
    st.success("Session saved. Task evidence does not change mastery automatically.")


def render() -> None:
    _init_state()
    student_ids = get_allowed_student_ids() or ["alex"]
    if st.session_state.active_student_id not in student_ids:
        st.session_state.active_student_id = student_ids[0]
    if st.session_state.get("role") != "Student":
        selected = st.selectbox("Student Profile", student_ids, key="single_source_student_selector")
        if selected != st.session_state.active_student_id:
            st.session_state.active_student_id = selected
            _start_new_session()
    student_id = str(st.session_state.active_student_id)
    student = load_student(student_id)
    st.caption(f"Student: {student.get('name', student_id)}")

    left, right = st.columns([2.2, 1])
    with left:
        st.subheader("Student Chat")
        st.caption("Choose an approved task for curriculum-tracked tutoring, or ask a general math question.")
        _render_source_task_picker()
        _render_messages()
        if st.session_state.get("problem_solved"):
            st.success("The approved validator marked this task complete.")
        if _active_source_task() and st.button("💡 Next approved support step", use_container_width=True):
            _record_turn(
                "Please give me the next approved hint.",
                student_intent_override="request_hint",
            )
        if st.button("🔄 Similar problem", use_container_width=True):
            _activate_approved_similar_task()
        if st.session_state.get("session_saved"):
            if st.button("Start New Session", use_container_width=True):
                _start_new_session()
        elif st.button("Save Session", use_container_width=True):
            _end_session(student_id)
    with right:
        _render_signals()
        _render_curriculum_evidence()

    if prompt := st.chat_input("Type your answer or question here..."):
        _record_turn(prompt)
