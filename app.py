import os
from dotenv import load_dotenv

load_dotenv()

import streamlit as st

from config import APP_TITLE, APP_SUBTITLE
from ui import (
    class_overview,
    curriculum_check,
    landing,
    login,
    parent,
    student,
    teacher,
)


VIEW_LABELS = {
    "landing": "Overview",
    "student": "Student Chat",
    "teacher": "Teacher Dashboard",
    "class_overview": "Class Overview",
    "curriculum_check": "Curriculum Check",
    "parent": "Parent Summary",
}


LABEL_TO_KEY = {
    label: key
    for key, label in VIEW_LABELS.items()
}


def _render_backend_status_for_debug():
    """Temporarily show safe memory-backend status during Supabase setup."""
    try:
        from memory.student_memory import get_memory_backend_debug_status

        status = get_memory_backend_debug_status()
    except Exception as exc:
        with st.sidebar.expander("Data backend", expanded=False):
            st.warning("Could not read memory backend status.")
            st.caption(type(exc).__name__)
        return

    with st.sidebar.expander("Data backend", expanded=False):
        st.write(f"**Memory backend:** `{status.get('effective_backend', status.get('backend'))}`")
        st.write(f"**Backend setting:** `{status.get('backend')}`")
        st.write(f"**Supabase URL loaded:** `{status.get('supabase_url_loaded')}`")
        st.write(f"**Supabase key loaded:** `{status.get('supabase_service_key_loaded')}`")
        if status.get("supabase_url_preview"):
            st.caption(f"URL: {status.get('supabase_url_preview')}")
        if status.get("supabase_connection"):
            st.write(f"**Supabase connection:** `{status.get('supabase_connection')}`")
        if status.get("error"):
            st.error(status.get("error"))


st.set_page_config(
    page_title=APP_TITLE,
    page_icon="🧮",
    layout="wide",
)

st.markdown(
    """
    <style>
    /* ---------------------------------------------------------
       MathBridge readability pass
       Feedback: text across the app was too small.
       UI-only change: no tutoring, database, or workflow logic.
       --------------------------------------------------------- */

    /* Main page text */
    [data-testid="stAppViewContainer"] p,
    [data-testid="stAppViewContainer"] li {
        font-size: 17px !important;
        line-height: 1.55 !important;
    }

    /* Chat messages */
    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li {
        font-size: 17px !important;
        line-height: 1.58 !important;
    }

    /* Buttons / quick learning actions */
    .stButton > button,
    [data-testid="stBaseButton-primary"],
    [data-testid="stBaseButton-secondary"] {
        font-size: 16px !important;
        min-height: 42px !important;
        padding-top: 0.55rem !important;
        padding-bottom: 0.55rem !important;
    }

    /* Text inputs and chat input */
    input,
    textarea,
    [data-testid="stChatInput"] textarea {
        font-size: 16px !important;
        line-height: 1.45 !important;
    }

    /* Select boxes / dropdowns */
    [data-baseweb="select"] {
        font-size: 16px !important;
    }

    /* Radio / checkbox / form labels */
    label,
    [role="radiogroup"] label {
        font-size: 16px !important;
    }

    /* Captions and helper text: larger, but still secondary */
    [data-testid="stCaptionContainer"] p,
    small {
        font-size: 15px !important;
        line-height: 1.45 !important;
    }

    /* Sidebar */
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] li,
    [data-testid="stSidebar"] label {
        font-size: 15.5px !important;
        line-height: 1.5 !important;
    }

    [data-testid="stSidebar"] .stButton > button {
        font-size: 15.5px !important;
        min-height: 42px !important;
    }

    /* Section hierarchy */
    h1 {
        font-size: 34px !important;
        line-height: 1.2 !important;
    }

    h2 {
        font-size: 28px !important;
        line-height: 1.25 !important;
    }

    h3 {
        font-size: 22px !important;
        line-height: 1.3 !important;
    }

    h4 {
        font-size: 19px !important;
        line-height: 1.35 !important;
    }

    /* Metrics should remain easy to scan */
    [data-testid="stMetricLabel"] {
        font-size: 15px !important;
    }

    [data-testid="stMetricValue"] {
        font-size: 30px !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
login.require_login()
login.render_user_panel()
_render_backend_status_for_debug()

if not os.getenv("OPENAI_API_KEY"):
    st.error(
        "OPENAI_API_KEY not set. Copy `.env.example` to `.env` "
        "and add your key."
    )
    st.stop()

st.title(f"🧮 {APP_TITLE}")
st.caption(APP_SUBTITLE)

if "view" not in st.session_state:
    st.session_state.view = "landing"


if st.session_state.view in LABEL_TO_KEY:
    st.session_state.view = LABEL_TO_KEY[st.session_state.view]

if st.session_state.view not in VIEW_LABELS:
    st.session_state.view = "landing"

role = st.session_state.role

ROLE_VIEWS = {
    "Student": [
        "landing",
        "student",
    ],
    "Teacher": [
        "landing",
        "teacher",
        "class_overview",
        "curriculum_check",
    ],
    "Parent": [
        "landing",
        "parent",
    ],
}

allowed_views = ROLE_VIEWS.get(role, ["landing"])

if "view" not in st.session_state:
    st.session_state.view = "landing"


if st.session_state.view in LABEL_TO_KEY:
    st.session_state.view = LABEL_TO_KEY[st.session_state.view]


if st.session_state.view not in allowed_views:
    st.session_state.view = allowed_views[0]

view_options = [
    VIEW_LABELS[view_key]
    for view_key in allowed_views
]

current_label = VIEW_LABELS[st.session_state.view]

selected_label = st.radio(
    "nav",
    view_options,
    index=view_options.index(current_label),
    horizontal=True,
    label_visibility="collapsed",
)

st.session_state.view = LABEL_TO_KEY[selected_label]


st.divider()

view = st.session_state.view

if view == "landing":
    landing.render()
elif view == "student":
    student.render()
elif view == "teacher":
    teacher.render()
elif view == "class_overview":
    class_overview.render()
elif view == "curriculum_check":
    curriculum_check.render()
elif view == "parent":
    parent.render()
