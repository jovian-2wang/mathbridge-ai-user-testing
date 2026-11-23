import os
from dotenv import load_dotenv

load_dotenv()

import streamlit as st

from config import APP_TITLE, APP_SUBTITLE
from ui import (
    class_overview,
    landing,
    login,
    parent,
    student,
    teacher,
)
from runtime_release import log_loaded_release

log_loaded_release(student)


VIEW_LABELS = {
    "landing": "Overview",
    "student": "Student Chat",
    "teacher": "Teacher Dashboard",
    "class_overview": "Class Overview",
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


# GitHub/macOS-style readability system for Student / Teacher / Parent.
# UI-only: no tutoring, database, routing, or workflow changes.
st.markdown(
    """
    <style>
    /* =========================================================
       MathBridge GitHub-like UI typography
       Applies across Student, Teacher, Parent, Overview, forms,
       chat, cards, sidebar, and dashboard views.
       ========================================================= */

    html,
    body,
    [data-testid="stAppViewContainer"],
    [data-testid="stSidebar"],
    [data-testid="stHeader"],
    .stApp {
        font-family:
            -apple-system,
            BlinkMacSystemFont,
            "Segoe UI",
            Helvetica,
            Arial,
            sans-serif !important;
        -webkit-font-smoothing: antialiased !important;
        text-rendering: optimizeLegibility !important;
    }

    /* ---------- Main body / Markdown ---------- */
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li,
    [data-testid="stMarkdownContainer"] div:not([role="button"]) {
        font-family:
            -apple-system,
            BlinkMacSystemFont,
            "Segoe UI",
            Helvetica,
            Arial,
            sans-serif !important;
    }

    [data-testid="stAppViewContainer"] p,
    [data-testid="stAppViewContainer"] li,
    [data-testid="stMarkdownContainer"] p,
    [data-testid="stMarkdownContainer"] li {
        font-size: 18px !important;
        line-height: 1.62 !important;
        font-weight: 400 !important;
        letter-spacing: -0.01em !important;
    }

    /* ---------- Headings ---------- */
    h1 {
        font-size: 36px !important;
        line-height: 1.18 !important;
        font-weight: 700 !important;
        letter-spacing: -0.035em !important;
        margin-bottom: 0.75rem !important;
    }

    h2 {
        font-size: 30px !important;
        line-height: 1.22 !important;
        font-weight: 700 !important;
        letter-spacing: -0.025em !important;
    }

    h3 {
        font-size: 25px !important;
        line-height: 1.28 !important;
        font-weight: 650 !important;
        letter-spacing: -0.018em !important;
    }

    h4 {
        font-size: 21px !important;
        line-height: 1.32 !important;
        font-weight: 650 !important;
    }

    /* ---------- Captions / helper text ---------- */
    [data-testid="stCaptionContainer"] p,
    [data-testid="stCaptionContainer"],
    small {
        font-size: 16px !important;
        line-height: 1.5 !important;
        font-weight: 400 !important;
    }

    /* ---------- Buttons ---------- */
    .stButton > button,
    [data-testid="stBaseButton-primary"],
    [data-testid="stBaseButton-secondary"],
    button[kind] {
        font-family:
            -apple-system,
            BlinkMacSystemFont,
            "Segoe UI",
            Helvetica,
            Arial,
            sans-serif !important;
        font-size: 17px !important;
        font-weight: 600 !important;
        min-height: 46px !important;
        line-height: 1.2 !important;
        padding: 0.65rem 1rem !important;
        border-radius: 8px !important;
    }

    /* ---------- Text inputs / chat input ---------- */
    input,
    textarea,
    [data-testid="stChatInput"] textarea,
    [data-testid="stTextInput"] input {
        font-family:
            -apple-system,
            BlinkMacSystemFont,
            "Segoe UI",
            Helvetica,
            Arial,
            sans-serif !important;
        font-size: 17px !important;
        line-height: 1.45 !important;
        font-weight: 400 !important;
    }

    [data-testid="stChatInput"] {
        min-height: 50px !important;
    }

    /* ---------- Labels / radio / checkbox ---------- */
    label,
    [role="radiogroup"] label,
    [data-testid="stWidgetLabel"] p,
    [data-testid="stWidgetLabel"] label {
        font-family:
            -apple-system,
            BlinkMacSystemFont,
            "Segoe UI",
            Helvetica,
            Arial,
            sans-serif !important;
        font-size: 18px !important;
        line-height: 1.42 !important;
        font-weight: 600 !important;
    }

    [role="radiogroup"] p,
    [data-baseweb="checkbox"] + div,
    [data-baseweb="radio"] + div {
        font-size: 18px !important;
    }

    /* ---------- Selectbox / multiselect ---------- */
    [data-baseweb="select"] *,
    [data-baseweb="tag"] *,
    [data-testid="stSelectbox"] *,
    [data-testid="stMultiSelect"] * {
        font-family:
            -apple-system,
            BlinkMacSystemFont,
            "Segoe UI",
            Helvetica,
            Arial,
            sans-serif !important;
        font-size: 17px !important;
    }

    /* ---------- Tabs / radio navigation ---------- */
    [data-baseweb="tab-list"] button,
    [data-baseweb="tab"] {
        font-size: 17px !important;
        font-weight: 600 !important;
    }

    /* ---------- Expanders ---------- */
    [data-testid="stExpander"] summary,
    [data-testid="stExpander"] summary p {
        font-size: 17px !important;
        font-weight: 600 !important;
        line-height: 1.4 !important;
    }

    /* ---------- Chat messages ---------- */
    [data-testid="stChatMessage"] p,
    [data-testid="stChatMessage"] li,
    [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {
        font-size: 18px !important;
        line-height: 1.62 !important;
        font-weight: 400 !important;
    }

    [data-testid="stChatMessage"] {
        padding-top: 0.8rem !important;
        padding-bottom: 0.8rem !important;
    }

    /* ---------- Sidebar ---------- */
    [data-testid="stSidebar"] p,
    [data-testid="stSidebar"] li,
    [data-testid="stSidebar"] label,
    [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {
        font-size: 17px !important;
        line-height: 1.52 !important;
    }

    [data-testid="stSidebar"] strong,
    [data-testid="stSidebar"] b {
        font-weight: 650 !important;
    }

    [data-testid="stSidebar"] .stButton > button {
        font-size: 16.5px !important;
        font-weight: 600 !important;
        min-height: 44px !important;
    }

    /* ---------- Metrics ---------- */
    [data-testid="stMetricLabel"] p,
    [data-testid="stMetricLabel"] {
        font-size: 16px !important;
        font-weight: 600 !important;
    }

    [data-testid="stMetricValue"] {
        font-size: 31px !important;
        line-height: 1.15 !important;
        font-weight: 700 !important;
        letter-spacing: -0.025em !important;
    }

    [data-testid="stMetricDelta"] {
        font-size: 15.5px !important;
        font-weight: 600 !important;
    }

    /* ---------- Alerts / info / success boxes ---------- */
    [data-testid="stAlert"] p,
    [data-testid="stAlert"] li {
        font-size: 17px !important;
        line-height: 1.55 !important;
    }

    /* ---------- Dataframes / tables ---------- */
    [data-testid="stDataFrame"],
    [data-testid="stTable"] {
        font-size: 16px !important;
    }

    /* ---------- Custom bordered containers / cards ---------- */
    [data-testid="stVerticalBlockBorderWrapper"] p,
    [data-testid="stVerticalBlockBorderWrapper"] li {
        font-size: 17px !important;
        line-height: 1.55 !important;
    }

    /* Reduce the "tiny-text" look by giving sections more breathing room. */
    [data-testid="stVerticalBlock"] {
        row-gap: 0.65rem !important;
    }

    hr {
        margin-top: 1.35rem !important;
        margin-bottom: 1.35rem !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)
proposal_view = st.query_params.get("view")
if proposal_view in {"proposal", "figure"} or os.getenv("MATHBRIDGE_PROPOSAL_DEFAULT") == "1":
    # Community Cloud may reuse the Python process after pulling new source.
    # Load the proposal view once per file revision across concurrent sessions.
    from pathlib import Path
    from importlib import reload

    @st.cache_resource(show_spinner=False)
    def load_proposal_view(source_revision):
        from ui import proposal
        reload(student)
        return reload(proposal).render_workspace

    source = Path(__file__).resolve().parent / "ui" / "proposal.py"
    revision = (source.stat().st_mtime_ns, source.with_name("student.py").stat().st_mtime_ns)
    load_proposal_view(revision)(connected=proposal_view == "figure")
    st.stop()

# Returning from the guest workspace starts the usual authenticated application fresh.
if "_proposal_guest" in st.session_state:
    st.session_state.clear()
st.markdown(
    """
    <style>
    /* Reflow using the available content width, including an open sidebar. */
    [data-testid="stMainBlockContainer"], .main .block-container {
        container-type: inline-size;
        container-name: mathbridge-content;
    }
    /* A translated-offscreen sidebar must not reserve a flex column. */
    [data-testid="stSidebar"][aria-expanded="false"],
    [data-testid="stSidebar"][data-collapsed="true"] {
        position: absolute !important;
    }
    [data-testid="stChatMessageContent"] { min-width: 0; }
    [data-testid="stMarkdownContainer"] { overflow-wrap: anywhere; }
    [data-testid="stMarkdownContainer"] .katex-display {
        max-width: 100%;
        overflow-x: auto;
        overflow-y: hidden;
        padding-block: 0.25rem;
    }
    [data-testid="stMarkdownContainer"] table {
        display: block;
        max-width: 100%;
        overflow-x: auto;
    }
    @container mathbridge-content (max-width: 1000px) {
        [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
            flex: 1 1 calc(50% - 1rem) !important;
            min-width: min(100%, 14rem) !important;
            width: auto !important;
        }
    }
    @container mathbridge-content (max-width: 550px) {
        [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
            flex-basis: 100% !important;
        }
    }
    /* Keep a paragraph and its speaker together when other cards stack. */
    @container mathbridge-content (max-width: 1000px) {
        [data-testid="stHorizontalBlock"]:has([class*="st-key-parent_speaker_"]):not(:has([data-testid="stHorizontalBlock"])) {
            flex-wrap: nowrap;
        }
        [data-testid="stHorizontalBlock"]:has([class*="st-key-parent_speaker_"]):not(:has([data-testid="stHorizontalBlock"])) > [data-testid="stColumn"] {
            min-width: 0 !important;
            flex: 1 1 0% !important;
        }
        [data-testid="stHorizontalBlock"]:has([class*="st-key-parent_speaker_"]):not(:has([data-testid="stHorizontalBlock"])) > [data-testid="stColumn"]:last-child {
            flex: 0 0 2.75rem !important;
        }
    }
    @media (max-width: 1024px) {
        [data-testid="stMainBlockContainer"], .main .block-container {
            padding-inline: 1rem !important;
        }
        [data-testid="stSidebar"] { max-width: 85vw; }
        :is([data-testid="stMain"], [data-testid="stAppScrollToBottomContainer"]) h1 { font-size: 30px !important; }
        :is([data-testid="stMain"], [data-testid="stAppScrollToBottomContainer"]) h2 { font-size: 25px !important; }
        :is([data-testid="stMain"], [data-testid="stAppScrollToBottomContainer"]) h3 { font-size: 21px !important; }
        :is([data-testid="stMain"], [data-testid="stAppScrollToBottomContainer"]) [data-testid="stMarkdownContainer"] p,
        :is([data-testid="stMain"], [data-testid="stAppScrollToBottomContainer"]) [data-testid="stMarkdownContainer"] li {
            font-size: 16px !important;
            line-height: 1.55 !important;
        }
        :is([data-testid="stMain"], [data-testid="stAppScrollToBottomContainer"]) button p {
            white-space: normal;
            overflow-wrap: anywhere;
        }
        [data-testid="stMetricValue"] { font-size: 26px !important; }
        [data-testid="stMetricLabel"] p { white-space: normal; }
        .mathbridge-login-hero { padding: 20px !important; }
        .mathbridge-processing-card {
            box-sizing: border-box;
            min-width: 0 !important;
            width: min(420px, calc(100vw - 32px));
            padding: 22px !important;
        }
    }
    @media (max-width: 550px) {
        [data-testid="stChatMessage"] { padding-inline: 0.5rem !important; gap: 0.5rem; }
        [data-testid="stBottomBlockContainer"] { padding-inline: 1rem !important; }
    }
    </style>
    """,
    unsafe_allow_html=True,
)

login.require_login()
login.render_user_panel()
if os.getenv("MATHBRIDGE_SHOW_BACKEND_DEBUG", "0") == "1":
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
    # Student keeps the original Overview because that page IS the original
    # My Learning Profile / Preferences experience.
    "Student": [
        "landing",
        "student",
    ],
    # Teacher should not have the generic Overview button.
    "Teacher": [
        "teacher",
        "class_overview",
    ],
    # Parent should go directly to Parent Summary.
    "Parent": [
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
    # Style native chat turns so diagrams, math, and voice controls stay in
    # the same accessible message as the Tutor's explanation.
    st.markdown("""
    <style>
    [data-testid="stChatMessage"] {
        box-sizing: border-box;
        width: min(80%, 52rem);
        min-width: 0;
        margin-inline: 0 auto;
        border-radius: 1rem 1rem 1rem .25rem;
        background: color-mix(in srgb, var(--st-background-color, Canvas) 90%, #5294be);
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        flex-direction: row-reverse;
        width: fit-content;
        max-width: min(76%, 44rem);
        margin-inline: auto 0;
        border-radius: 1rem 1rem .25rem 1rem;
        background: color-mix(in srgb, var(--st-background-color, Canvas) 82%, #71bc80);
    }
    [data-testid="stChatMessageContent"] {
        flex: 1 1 0%;
        width: 0;
        min-width: 0;
        max-width: 100%;
        overflow-wrap: anywhere;
    }
    [data-testid="stChatMessageContent"] iframe {
        display: block;
        width: 100% !important;
        max-width: 100%;
        background: transparent;
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageContent"] {
        /* The user bubble shrink-wraps its text. A zero-width flex basis
           collapses that intrinsic width and stacks letters on narrow screens. */
        flex: 1 1 auto;
        width: auto;
    }
    @container mathbridge-content (max-width: 42rem) {
        [data-testid="stChatMessage"] { width: 94%; }
        [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
            max-width: 88%;
        }
    }
    </style>
    """, unsafe_allow_html=True)

    student.render()
elif view == "teacher":
    teacher.render()
elif view == "class_overview":
    class_overview.render()
elif view == "parent":
    parent.render()
