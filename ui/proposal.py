"""One guest tutoring session shared by the three proposal views."""
import base64
import os
from io import BytesIO
from pathlib import Path

import streamlit as st
from streamlit.components.v1 import declare_component
from uuid import uuid4

_view = declare_component("mathbridge_session_workspaces", path=str(Path(__file__).with_name("proposal_view")))


_connected_view = declare_component("mathbridge_guided_view", path=str(Path(__file__).with_name("connected_view")))


def _picture(message):
    if not message.get("needs_visual") or message.get("visual_hidden"):
        return None
    kind = message.get("visual_type")
    data = message.get("visual_data") or {}
    if kind == "llm_svg":
        svg = data.get("svg")
        if not isinstance(svg, str) or not svg:
            return None
        mime, raw = "image/svg+xml", svg.encode()
    else:
        from ai.visuals.visual_renderer import create_visual
        figure = create_visual(kind, data)
        if figure is None:
            return None
        buffer = BytesIO()
        figure.save(buffer, format="PNG")
        mime, raw = "image/png", buffer.getvalue()
    return "data:" + mime + ";base64," + base64.b64encode(raw).decode()


def _transcript(history):
    from ui.student import _split_instruction_for_visual
    turns = []
    for message in history[-36:]:
        role = message.get("role")
        if role not in ("assistant", "user"):
            continue
        content = str(message.get("content") or "")
        explanation, translation, question = _split_instruction_for_visual(content)
        turns.append(dict(role=role, text=explanation if role == "assistant" else content,
                          question=question if role == "assistant" else "",
                          translation=translation if role == "assistant" else "",
                          picture=_picture(message) if role == "assistant" else None))
    return turns


def _component(identity, name, turns, status, notice, *, connected=False, **view_data):
    key = "proposal_events_" + identity
    seen = st.session_state.setdefault(key, [])
    component = _connected_view if connected else _view
    event = component(name=name, turns=turns, status=status, notice=notice,
                  ack=seen[-1] if seen else "", **view_data, key="proposal_" + identity, default=None)
    if not isinstance(event, dict):
        return None
    token = event.get("id")
    if not isinstance(token, str) or not 1 <= len(token) <= 80 or token in seen:
        return None
    st.session_state[key] = (seen + [token])[-64:]
    return event


_OUTCOMES = {
    "complete": "Problem complete", "incomplete": "Still working",
    "step": "Guiding step", "clarify": "Clarification requested",
    "unverified": "Result not verified", "help": "Instruction or support",
}


def _recent_report(record, role):
    from ui.parent import _build_learning_history_summary, _history_topic, _parent_status
    history = [r for r in (record.get("signals_history") or []) if isinstance(r, dict)]
    if not history and record.get("current_signals"):
        history = [record["current_signals"]]
    if not history:
        return {}
    last = history[-1]
    problem = last.get("problem_text")
    rows = []
    # Only contiguous turns on the latest problem; an earlier occurrence can
    # be a separate exercise. The most recent turn is displayed first.
    for row in reversed(history):
        if row.get("problem_text") != problem or len(rows) >= 6:
            break
        item = dict(time=row.get("timestamp", ""), result=_OUTCOMES.get(row.get("grading_outcome"), "Result not recorded"))
        if role == "teacher":
            item["response"] = row.get("student_message") or ""
            item["parts"] = row.get("part_statuses") or []
        rows.append(item)
        if not problem or row.get("turn_type") == "new_problem":
            break
    report = dict(topic=_history_topic(last), turns=rows, hints=last.get("hints_used") or "",
                  engagement=last.get("engagement") or "")
    # Count the latest graded snapshot of each exercise once. A correction
    # replaces its earlier snapshot; a hint is not another graded attempt.
    exercises = []
    for entry in history:
        if (not exercises or entry.get("turn_type") == "new_problem"
                or exercises[-1]["problem"] != entry.get("problem_text")):
            exercises.append({"problem": entry.get("problem_text"), "attempts": []})
        if entry.get("grading_outcome") in {"complete", "incomplete"}:
            exercises[-1]["attempts"].append(entry)
    attempts = exercises[-1]["attempts"]
    assessed = attempts[-1] if attempts else {}
    parts = assessed.get("part_statuses") or []
    count = parts.count("correct")
    prev = attempts[-2].get("part_statuses") or [] if len(attempts) > 1 else []
    report.update(correct=count, required=len(parts), solved=assessed.get("grading_outcome")=="complete",
                  delta=count-prev.count("correct") if parts and len(prev)==len(parts) else None)
    # Compare graded evidence within this exercise only. A previously missing
    # response is distinct from a wrong answer the learner subsequently fixed.
    progress = []
    for i, current in enumerate(parts):
        observed = [a["part_statuses"][i] for a in attempts if i < len(a.get("part_statuses") or [])]
        tried = [mark for mark in observed if mark != "missing"]
        progress.append(dict(part=i+1, first=tried[0] if tried else "missing", current=current,
                             corrected=current=="correct" and any(mark=="incorrect" for mark in tried[:-1])))
    report.update(progress=progress, submissions=len(attempts))
    current = history[-1]
    prior = history[-2] if len(history)>1 else {}
    same = (current.get("turn_type") != "new_problem" and problem and prior.get("problem_text") == problem)
    report["answered_after_prompt"] = bool(same and prior.get("displayed_prompt") and current.get("grading_outcome") in {"complete","incomplete","step"})
    if role == "parent":
        # The public family view only summarizes the guest's own session.
        family_status = _parent_status(dict(record, current_signals=last), {})
        report["coverage"] = _build_learning_history_summary(record)["coverage"]
        report["family_focus"] = family_status["recent_focus"]
        report["listen_for"] = family_status["listen_for"]
        report["parent_question"] = family_status["parent_question"]
        report["latest_work"] = assessed.get("student_message") or ""
        unanswered = [str(item["part"]) for item in progress if item["current"] != "correct"]
        family_status["doing_well"] = (
            f"Your child answered {count} of {len(parts)} parts correctly."
            if count else "Your child has started working on this problem."
        )
        family_status["still_practicing"] = (
            "Return to part " + ", ".join(unanswered) + " and explain the next step."
            if unanswered else "Try the same skill on a new problem and explain the method."
            if report["solved"] else "Talk through the first step together."
        )
        if report["solved"] and report["latest_work"]:
            family_status["parent_question"] = f'You wrote “{report["latest_work"]}” How could you show me why that works?'
        report["family_status"] = family_status
    if role == "teacher":
        report["practice"] = (assessed.get("skill_diagnosis") or {}).get("practice_task") or ""
        report["attempts"] = [
            {"number": i+1, "response": a.get("student_message") or "", "parts": a.get("part_statuses") or []}
            for i, a in enumerate(attempts)
        ]
        skill_map = {}
        for exercise in exercises:
            if not exercise["attempts"]:
                continue
            sample = exercise["attempts"][-1]
            statuses = sample.get("part_statuses") or []
            if statuses:
                totals = skill_map.setdefault(_history_topic(sample), [0, 0])
                totals[0] += statuses.count("correct")
                totals[1] += len(statuses)
        diag = assessed.get("skill_diagnosis") or last.get("skill_diagnosis") or {}
        report.update(skill_map=skill_map,
                      support_parts=[i for i,status in enumerate(parts, 1) if status != "correct"],
                      suggestion=diag.get("specific_teacher_action") or "",
                      possible=diag.get("possible_misconceptions") if not report["solved"] else [],
                      next_question=diag.get("next_diagnostic_question") or last.get("next_support") or "")
    if role == "teacher":
        # Pair a tutor prompt with the NEXT learner turn for the same exercise.
        # Repeated problems, switched topics and skipped tasks must not inherit it.
        report["guided_exchange"] = {
            "prompt": prior.get("displayed_prompt", "") if same else "",
            "reply": current.get("student_message", "") if same and prior.get("displayed_prompt") else "",
            "next_step": current.get("displayed_prompt", ""),
        }
        report["problem"] = problem or ""
    report["example_interest"] = last.get("example_interest", "")
    return report


def _render_guest_role(role, record):
    """Show the platform's Streamlit sections using only this guest's learner record."""
    if st.button("← Back to the three interfaces"):
        st.session_state.pop("_proposal_role", None)
        st.rerun()
    student_id = record["student_id"]
    signals = record.get("current_signals") or {}
    if role == "teacher":
        from ui import teacher
        from ai.insights import _fallback_teacher_insights

        progress = teacher._collect_database_micro_skill_progress(student_id=student_id, student=record, signals=signals)
        selected = teacher._select_teacher_plan_progress(student_id=student_id, signals=signals, progress=progress)
        context = teacher._teacher_plan_context(student_id=student_id, student=record, signals=signals, selected=selected)
        insights = _fallback_teacher_insights(dict(record, teacher_plan_context=context)) if context["has_learning_activity"] else {}
        # Prefer the current task's recorded move when there is no mapped course plan.
        if not selected and insights:
            diagnosis = signals.get("skill_diagnosis") or {}
            for card, field in zip(insights["action_plan"], ("specific_teacher_action", "next_diagnostic_question", "practice_task")):
                if diagnosis.get(field):
                    card["body"] = diagnosis[field]
        st.subheader("Teacher View: Student")
        teacher._render_instructional_level_and_staar_plan(student_id=student_id, student=record, signals=signals,
            teacher_insights=insights, progress=progress, selected_progress=selected)
        st.divider()
        teacher._render_micro_skill_progress(student_id=student_id, student=record, signals=signals,
            progress=progress, selected_progress=selected)
        return

    from ui import parent

    report = _recent_report(record, "parent")
    st.subheader("Parent View: Student")
    if not report:
        st.info("Start a math conversation to see your child's learning and home practice.")
        return
    options = dict(student_id=student_id, language_mode="English")
    status = report["family_status"]
    parent._render_parent_encouragement(parent._parent_encouragement_items(record, {}), "English")
    parent._render_numbered_learning_summary(record, **options, headline="",
        topics=[item["topic"] for item in report["coverage"]])
    st.divider()
    parent._render_parent_overview(record, {}, **options, status=status)
    st.divider()
    parent._render_parent_help(record, {}, **options, status=status)
    st.divider()
    parent._render_home_practice(record, **options, practice=parent._fallback_practice_set(record))


def render_workspace(*, connected=False):
    from ui import student
    st.markdown("<style>.block-container{max-width:1200px;padding:1.2rem 0}"
                "[data-testid=stHeader]{height:1rem;background:transparent}</style>", unsafe_allow_html=True)
    if "_proposal_guest" not in st.session_state:
        # A previously signed-in student's transcript must not become the demo.
        st.session_state.clear()
        guest_id = "proposal_" + uuid4().hex
        st.session_state["_proposal_guest"] = {
            "student_id": guest_id, "name": "Student", "signals_history": [],
            "context_profile": {}, "current_signals": {},
        }
    record = st.session_state["_proposal_guest"]
    guest_id = record["student_id"]
    st.session_state.active_student_id = guest_id
    student._init_state()
    student._recover_submitted_chat_turn()
    student._recover_pending_reply()
    if connected and st.session_state.get("_proposal_role") in ("teacher", "parent"):
        _render_guest_role(st.session_state["_proposal_role"], record)
        return
    notice = ""
    interruption = st.session_state.get("_reply_interruption") or {}
    if interruption.get("student_id") == guest_id and not interruption.get("has_reply"):
        notice = "Your reply was interrupted. Please send your question again."
    ready = bool(os.getenv("OPENAI_API_KEY"))
    event = _component(guest_id, "Student", _transcript(st.session_state.chat_history),
                       "ready" if ready else "unavailable",
                       notice if ready else "The Tutor is unavailable on this server.",
                       connected=connected, interest_choices=student.INTEREST_OPTIONS,
                       selected_interest=next(iter(record.get("context_profile", {}).get("interests") or []), ""),
                       reports={role: _recent_report(record, role) for role in ("parent", "teacher")})
    if connected and event and event.get("action") == "open_role" and event.get("role") in ("teacher", "parent"):
        st.session_state["_proposal_role"] = event["role"]
        st.rerun()
    if ready and event and event.get("action") == "send":
        text = event.get("text")
        if isinstance(text, str) and 0 < len(text.strip()) <= 4000:
            if connected:
                choice = event.get("interest", "")
                if choice not in ["", *student.INTEREST_OPTIONS]:
                    return
                record["context_profile"].update(
                    interests=[choice] if choice else [],
                    personalization_mode="use_interests" if choice else "original",
                    contextualization_strategy={
                        "tone": "Guide one achievable mathematical step at a time. Respond to the learner's reasoning before asking the next question.",
                        "example_style": "For an abstract question, use the selected interest for a concrete example when it fits. Preserve all original facts, units and targets. Keep any parallel example distinct from the learner's problem.",
                        "visual_style": "Connect the guiding question to the diagram when useful. On a request for further help, make the next step smaller and leave it for the learner.",
                    },
                )
            student._reply(text.strip(), student_record=record)
