"""Proposal chat surface. Student identity, turn processing and history belong to the main app."""
import base64
import os
from io import BytesIO
from pathlib import Path

import streamlit as st
from streamlit.components.v1 import declare_component
from ui import login

_view = declare_component("mathbridge_roles", path=str(Path(__file__).with_name("proposal_view")))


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
        from ai.visual_renderer import create_visual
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


def _component(identity, name, turns, status, notice):
    key = "proposal_events_" + identity
    seen = st.session_state.setdefault(key, [])
    event = _view(name=name, turns=turns, status=status, notice=notice,
                  ack=seen[-1] if seen else "", key="proposal_" + identity, default=None)
    if not isinstance(event, dict):
        return None
    token = event.get("id")
    if not isinstance(token, str) or not 1 <= len(token) <= 80 or token in seen:
        return None
    st.session_state[key] = (seen + [token])[-64:]
    return event


def student_chat(student_id, name, history):
    note = st.session_state.get("_reply_interruption") or {}
    notice = ""
    if note.get("student_id") == student_id and not note.get("has_reply"):
        notice = "Your previous reply was interrupted. Please send your question again."
    event = _component("student_" + student_id, name, _transcript(history), "ready", notice)
    if event and event.get("action") == "send":
        text = event.get("text")
        if isinstance(text, str) and 0 < len(text.strip()) <= 4000:
            return text.strip()
    return None


def render_workspace():
    from ui import student
    login.init_auth_state()
    st.markdown("<style>.block-container{max-width:1200px;padding:1.2rem 0} "
                "[data-testid=stHeader]{height:1rem;background:transparent}</style>", unsafe_allow_html=True)
    if not st.session_state.get("logged_in") and st.session_state.get("proposal_signin"):
        login.require_login()
    if st.session_state.get("logged_in"):
        st.session_state.pop("proposal_signin", None)
        login.render_user_panel()
        if st.session_state.get("role") != "Student":
            _component("role", "", [], "unavailable", "Sign in with a student account to use Tutor chat.")
            return
        if os.getenv("OPENAI_API_KEY"):
            # Authenticate before loading student memory or accepting a turn.
            student_id = student.get_allowed_student_ids()[0]
            if st.session_state.get("student_runtime_owner") != student_id:
                login._clear_student_runtime_state()
                st.session_state.active_student_id = student_id
                st.session_state.student_runtime_owner = student_id
            student._init_state()
            record = student.load_student(student_id)
            student._record_student_page_session_start(student_id)
            student._recover_submitted_chat_turn()
            student._recover_pending_reply()
            prompt = student_chat(student_id, record.get("name") or student_id, st.session_state.chat_history)
            if prompt:
                student._reply(prompt, student_record=record)
            return
    ready = bool(os.getenv("OPENAI_API_KEY"))
    notice = ("Sign in with a MathBridge student account to ask a question." if ready
              else "Tutor is offline. Configure OPENAI_API_KEY on this server to enable chat.")
    event = _component("welcome", "", [], "signin" if ready else "unavailable", notice)
    if ready and event and event.get("action") == "signin":
        st.session_state.proposal_signin = True
        st.rerun()
