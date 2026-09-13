import base64
import hashlib
import hmac
import html
import json
import os
import time
import unicodedata
from datetime import datetime, timedelta
from pathlib import Path

import streamlit as st


DEMO_USERS_PATH = (
    Path(__file__).resolve().parents[1]
    / "data"
    / "memory"
    / "demo_users.json"
)


DEFAULT_DEMO_USERS = {
    "alex": {
        "password": "1234",
        "role": "Student",
        "display_name": "Alex",
        "memory_file": "alex.json",
    },
    "liam": {
        "password": "1234",
        "role": "Student",
        "display_name": "Liam",
        "memory_file": "liam.json",
    },
    "maya": {
        "password": "1234",
        "role": "Student",
        "display_name": "Maya",
        "memory_file": "maya.json",
    },
    "teacher_demo": {
        "password": "1234",
        "role": "Teacher",
        "display_name": "Demo Teacher",
    },
    "parent_demo": {
        "password": "1234",
        "role": "Parent",
        "display_name": "Alex's Parent",
        "children": [
            {
                "name": "Alex",
                "memory_file": "alex.json",
            }
        ],
    },
    "alex_parent": {
        "password": "1234",
        "role": "Parent",
        "display_name": "Alex's Parent",
        "children": [
            {
                "name": "Alex",
                "memory_file": "alex.json",
            }
        ],
    },
    "liam_parent": {
        "password": "1234",
        "role": "Parent",
        "display_name": "Liam's Parent",
        "children": [
            {
                "name": "Liam",
                "memory_file": "liam.json",
            }
        ],
    },
    "maya_parent": {
        "password": "1234",
        "role": "Parent",
        "display_name": "Maya's Parent",
        "children": [
            {
                "name": "Maya",
                "memory_file": "maya.json",
            }
        ],
    },
}

# Ensure the 20 production-test student/parent pairs are part of the
# built-in account registry as well as demo_users.json.  This makes login
# self-healing if a deployment starts with an older/missing demo_users.json.
for _idx in range(1, 21):
    _n = f"{_idx:02d}"
    _student_username = f"student{_n}"
    _parent_username = f"parent{_n}"
    _student_display = f"Student {_n}"
    _memory_file = f"student{_n}.json"

    DEFAULT_DEMO_USERS.setdefault(
        _student_username,
        {
            "password": f"MBStudent{_n}@26",
            "role": "Student",
            "display_name": _student_display,
            "memory_file": _memory_file,
        },
    )
    DEFAULT_DEMO_USERS.setdefault(
        _parent_username,
        {
            "password": f"MBParent{_n}@26",
            "role": "Parent",
            "display_name": f"{_student_display}'s Parent",
            "children": [
                {
                    "name": _student_display,
                    "memory_file": _memory_file,
                }
            ],
        },
    )


MANAGED_FAMILY_TEST_USERS = {
    *(f"student{idx:02d}" for idx in range(1, 21)),
    *(f"parent{idx:02d}" for idx in range(1, 21)),
}


_LOGIN_STYLE = """
<style>
.mathbridge-login-hero {
    border: 1px solid #dbeafe;
    border-radius: 24px;
    padding: 30px 34px;
    margin: 6px 0 22px 0;
    background:
        radial-gradient(circle at top left, rgba(59, 130, 246, 0.14), transparent 34%),
        linear-gradient(135deg, #f8fbff 0%, #ffffff 54%, #eef6ff 100%);
}
.mathbridge-login-eyebrow {
    color: #2563eb;
    font-size: 0.82rem;
    font-weight: 800;
    letter-spacing: 0.08em;
    text-transform: uppercase;
    margin-bottom: 8px;
}
.mathbridge-login-title {
    color: #111827;
    font-size: 2.15rem;
    line-height: 1.08;
    font-weight: 800;
    margin: 0 0 12px 0;
}
.mathbridge-login-subtitle {
    color: #475569;
    font-size: 1.03rem;
    line-height: 1.65;
    max-width: 920px;
    margin: 0;
}
.mathbridge-pill-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    margin-top: 20px;
}
.mathbridge-pill {
    border: 1px solid #bfdbfe;
    background: #eff6ff;
    color: #1d4ed8;
    border-radius: 999px;
    padding: 7px 12px;
    font-size: 0.86rem;
    font-weight: 700;
}
.mathbridge-contact-box {
    border: 1px solid #fecaca;
    border-radius: 14px;
    padding: 12px 14px;
    background: #fff7f7;
    color: #991b1b;
    margin-top: 12px;
    font-weight: 700;
}
</style>
"""


STUDENT_RUNTIME_KEYS = [
    "active_student_id",
    "student_id",
    "student_selector_v2",
    "student_runtime_owner",
    "chat_history",
    "signals",
    "curriculum_evidence",
    "session_saved",
    "hint_level",
    "current_problem_text",
    "problem_solved",
    "current_topic",
    "student_session_cache",
    "context_used",
    "last_context_used",
    "last_timings",
]


APP_AUTH_KEYS = [
    "logged_in",
    "username",
    "role",
    "display_name",
    "memory_file",
    "children",
    "view",
    "authentication_status",
    "name",
]


def _escape(value) -> str:
    return html.escape(str(value or ""), quote=True)


def _get_setting(name: str, default: str) -> str:
    """Read settings from Streamlit secrets first, then environment."""
    secret_value = None

    try:
        secret_value = st.secrets.get(name, None)
    except Exception:
        secret_value = None

    return str(os.getenv(name, secret_value or default))


def _public_testing_mode() -> bool:
    return _get_setting("MATHBRIDGE_PUBLIC_TESTING_MODE", "1") == "1"


def _show_demo_shortcuts() -> bool:
    return _get_setting("MATHBRIDGE_SHOW_DEMO_SHORTCUTS", "0") == "1"


def _support_email() -> str:
    return _get_setting("MATHBRIDGE_SUPPORT_EMAIL", "jiangweiwang@ufl.edu")


def _cookie_name() -> str:
    return _get_setting(
        "MATHBRIDGE_AUTH_COOKIE_NAME",
        "mathbridge_user_testing_auth",
    )


def _cookie_key() -> str:
    return _get_setting(
        "MATHBRIDGE_AUTH_COOKIE_KEY",
        "replace_this_with_a_long_random_secret_before_deployment",
    )


def _cookie_days() -> int:
    try:
        return max(1, int(float(_get_setting("MATHBRIDGE_AUTH_COOKIE_DAYS", "60"))))
    except Exception:
        return 60


def _cookie_manager(component_key: str):
    """Return a browser cookie manager with a stable, unique component key.

    Streamlit custom components cannot be created more than once with the
    same key during a single app run. The login flow may need to read a cookie
    and later write/delete a cookie in the same run, so each call site uses its
    own component key. This keeps persistent login working without triggering
    StreamlitDuplicateElementKey.
    """
    try:
        import extra_streamlit_components as stx
    except Exception:
        return None

    return stx.CookieManager(key=f"mathbridge_cookie_manager_{component_key}")


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("utf-8").rstrip("=")


def _b64url_decode(data: str) -> bytes:
    padded = data + "=" * (-len(data) % 4)
    return base64.urlsafe_b64decode(padded.encode("utf-8"))


def _sign_payload(payload_b64: str) -> str:
    digest = hmac.new(
        _cookie_key().encode("utf-8"),
        payload_b64.encode("utf-8"),
        hashlib.sha256,
    ).digest()
    return _b64url_encode(digest)


def _make_login_token(username: str) -> str:
    now = int(time.time())
    payload = {
        "username": username,
        "iat": now,
        "exp": now + _cookie_days() * 24 * 60 * 60,
    }
    payload_b64 = _b64url_encode(
        json.dumps(payload, separators=(",", ":")).encode("utf-8")
    )
    signature = _sign_payload(payload_b64)
    return f"{payload_b64}.{signature}"


def _username_from_token(token: str, users: dict) -> str | None:
    try:
        payload_b64, signature = str(token or "").split(".", 1)
    except ValueError:
        return None

    expected_signature = _sign_payload(payload_b64)
    if not hmac.compare_digest(signature, expected_signature):
        return None

    try:
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except Exception:
        return None

    username = str(payload.get("username") or "")
    expires_at = int(payload.get("exp") or 0)

    if not username or username not in users:
        return None

    if expires_at < int(time.time()):
        return None

    return username


def _read_login_cookie(component_key: str = "read") -> str | None:
    manager = _cookie_manager(component_key)
    if manager is None:
        return None

    name = _cookie_name()

    try:
        cookies = manager.get_all() or {}
        if isinstance(cookies, dict) and cookies.get(name):
            return str(cookies.get(name))
    except Exception:
        pass

    try:
        value = manager.get(name)
        if value:
            return str(value)
    except Exception:
        pass

    return None


def _write_login_cookie(username: str, component_key: str = "write") -> None:
    manager = _cookie_manager(component_key)
    if manager is None:
        return

    expires_at = datetime.now() + timedelta(days=_cookie_days())
    token = _make_login_token(username)

    try:
        manager.set(
            _cookie_name(),
            token,
            expires_at=expires_at,
        )
    except Exception:
        pass


def _delete_login_cookie(component_key: str = "delete") -> None:
    manager = _cookie_manager(component_key)
    if manager is None:
        return

    try:
        manager.delete(_cookie_name())
    except Exception:
        pass


def save_demo_users(users):
    DEMO_USERS_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(DEMO_USERS_PATH, "w", encoding="utf-8") as f:
        json.dump(users, f, indent=2, ensure_ascii=False)


def load_demo_users():
    DEMO_USERS_PATH.parent.mkdir(parents=True, exist_ok=True)

    if not DEMO_USERS_PATH.exists():
        users = dict(DEFAULT_DEMO_USERS)
        save_demo_users(users)
        return users

    with open(DEMO_USERS_PATH, "r", encoding="utf-8") as f:
        users = json.load(f)

    changed = False

    # Keep legacy/demo accounts exactly as they are if they already exist,
    # but add any that are missing.
    for username, default_record in DEFAULT_DEMO_USERS.items():
        if username not in users:
            users[username] = default_record
            changed = True

    # The 20 Student + 20 Parent test accounts are managed by this release.
    # Force their credentials/mapping to match the code so a stale
    # demo_users.json from a previous deployment cannot leave an old password
    # behind while still showing the account on the page.
    for username in MANAGED_FAMILY_TEST_USERS:
        expected = DEFAULT_DEMO_USERS[username]
        if users.get(username) != expected:
            users[username] = expected
            changed = True

    if changed:
        save_demo_users(users)

    return users


def init_auth_state():
    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False

    if "username" not in st.session_state:
        st.session_state.username = None

    if "role" not in st.session_state:
        st.session_state.role = None

    if "display_name" not in st.session_state:
        st.session_state.display_name = None

    if "memory_file" not in st.session_state:
        st.session_state.memory_file = None

    if "children" not in st.session_state:
        st.session_state.children = []


def _clear_student_runtime_state():
    """Clear temporary Student Chat state when switching demo users."""
    for key in STUDENT_RUNTIME_KEYS:
        if key in st.session_state:
            del st.session_state[key]


def _clear_app_login_state():
    _clear_student_runtime_state()

    for key in APP_AUTH_KEYS:
        if key in st.session_state:
            del st.session_state[key]

    st.session_state.logged_in = False
    st.session_state.username = None
    st.session_state.role = None
    st.session_state.display_name = None
    st.session_state.memory_file = None
    st.session_state.children = []
    st.session_state.view = "landing"


def _set_logged_in_user(username: str, user_record: dict):
    old_username = st.session_state.get("username")
    old_memory_file = st.session_state.get("memory_file")
    new_memory_file = user_record.get("memory_file")

    if old_username != username or old_memory_file != new_memory_file:
        _clear_student_runtime_state()

    st.session_state.logged_in = True
    st.session_state.username = username
    st.session_state.role = user_record["role"]
    st.session_state.display_name = user_record["display_name"]
    st.session_state.memory_file = new_memory_file
    st.session_state.children = user_record.get("children", [])

    if "view" not in st.session_state or st.session_state.view is None:
        st.session_state.view = "landing"

    if user_record["role"] == "Student":
        if new_memory_file:
            student_id = new_memory_file.replace(".json", "")
        else:
            student_id = username

        st.session_state.active_student_id = student_id
        st.session_state.student_id = student_id
        st.session_state.student_selector_v2 = student_id


def _restore_login_from_cookie(users: dict, component_key: str = "restore") -> bool:
    token = _read_login_cookie(component_key=component_key)
    username = _username_from_token(token or "", users)

    if not username:
        return False

    _set_logged_in_user(username, users[username])
    return True


def _render_hero():
    st.markdown(_LOGIN_STYLE, unsafe_allow_html=True)
    st.markdown(
        """
        <section class="mathbridge-login-hero">
          <div class="mathbridge-login-eyebrow">User Testing Release · Session Login</div>
          <h1 class="mathbridge-login-title">MathBridge AI</h1>
          <p class="mathbridge-login-subtitle">
            A contextualized, curriculum-grounded math tutoring platform for student,
            teacher, parent, and class-level learning support. Use one of the test
            accounts below to sign in. Sign in to start a testing session. Log out when you finish so the next
            tester starts from the login screen.
          </p>
          <div class="mathbridge-pill-row">
            <span class="mathbridge-pill">Student Profile</span>
            <span class="mathbridge-pill">Contextualized Tutoring</span>
            <span class="mathbridge-pill">Curriculum Grounding</span>
            <span class="mathbridge-pill">Learning Signals</span>
            <span class="mathbridge-pill">Teacher + Parent Loop</span>
          </div>
        </section>
        """,
        unsafe_allow_html=True,
    )


def _first_available_user(
    users: dict,
    role: str,
    preferred: tuple[str, ...],
) -> str | None:
    for username in preferred:
        if users.get(username, {}).get("role") == role:
            return username

    for username, record in users.items():
        if isinstance(record, dict) and record.get("role") == role:
            return username

    return None


def _user_label(users: dict, username: str | None) -> str:
    if not username or username not in users:
        return "Not available"

    record = users[username]
    display_name = record.get("display_name", username)
    return f"{display_name} · @{username}"


def _render_demo_shortcuts(users: dict):
    if not _show_demo_shortcuts():
        return

    st.info(
        "Presentation shortcuts are visible because "
        "MATHBRIDGE_SHOW_DEMO_SHORTCUTS=1. Hide them for student/parent testing."
    )

    student_user = _first_available_user(
        users,
        "Student",
        ("maya", "liam", "alex"),
    )
    teacher_user = _first_available_user(
        users,
        "Teacher",
        ("teacher_demo",),
    )
    parent_user = _first_available_user(
        users,
        "Parent",
        ("parent_demo", "alex_parent", "liam_parent", "maya_parent"),
    )

    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button(
            f"Student Demo ({_user_label(users, student_user)})",
            use_container_width=True,
            disabled=student_user is None,
            key="start_student_demo",
        ):
            _set_logged_in_user(student_user, users[student_user])
            st.rerun()

    with col2:
        if st.button(
            f"Teacher Demo ({_user_label(users, teacher_user)})",
            use_container_width=True,
            disabled=teacher_user is None,
            key="start_teacher_demo",
        ):
            _set_logged_in_user(teacher_user, users[teacher_user])
            st.rerun()

    with col3:
        if st.button(
            f"Parent Demo ({_user_label(users, parent_user)})",
            use_container_width=True,
            disabled=parent_user is None,
            key="start_parent_demo",
        ):
            _set_logged_in_user(parent_user, users[parent_user])
            st.rerun()


def _role_order(role: str) -> int:
    order = {
        "Student": 0,
        "Teacher": 1,
        "Parent": 2,
    }
    return order.get(role, 9)


def _render_account_reference(users: dict):
    rows = []
    for username, record in users.items():
        if not isinstance(record, dict):
            continue

        role = record.get("role", "Demo")
        display_name = record.get("display_name", username)
        detail = ""

        if record.get("memory_file"):
            detail = f"Memory: {record['memory_file']}"
        elif record.get("children"):
            child_names = [
                str(child.get("name") or child.get("student_id") or child)
                for child in record.get("children", [])
            ]
            detail = "Children: " + ", ".join(child_names)

        rows.append(
            {
                "username": username,
                "role": role,
                "display_name": display_name,
                "detail": detail,
            }
        )

    rows.sort(key=lambda item: (_role_order(item["role"]), item["username"]))

    st.caption("Available test accounts")
    for row in rows:
        with st.container(border=True):
            st.markdown(f"**{row['display_name']}**")
            st.caption(f"{row['role']} · @{row['username']}")
            if row["detail"]:
                st.caption(row["detail"])


def _record_password(record: dict) -> str:
    return str(record.get("password", "1234"))


def _children_text(record: dict) -> str:
    children = record.get("children") or []
    names = []
    for child in children:
        if isinstance(child, dict):
            names.append(str(child.get("name") or child.get("student_id") or "Child"))
        else:
            names.append(str(child))
    return ", ".join(names)


def _usernames_by_role(users: dict, role: str) -> list[str]:
    preferred_order = {
        "Student": ["alex", "liam", "maya"],
        "Teacher": ["teacher_demo"],
        "Parent": ["alex_parent", "liam_parent", "maya_parent"],
    }

    ordered = []
    for username in preferred_order.get(role, []):
        if users.get(username, {}).get("role") == role:
            ordered.append(username)

    for username, record in users.items():
        if (
            isinstance(record, dict)
            and record.get("role") == role
            and username not in ordered
            and username != "parent_demo"
        ):
            ordered.append(username)

    return ordered


def _render_user_credentials(username: str, record: dict, extra_label: str = ""):
    with st.container(border=True):
        st.markdown(f"**{record.get('display_name', username)}**")
        st.write(f"**Account:** `{username}`")
        st.write(f"**Password:** `{_record_password(record)}`")
        if record.get("memory_file"):
            st.caption(f"Memory: {record['memory_file']}")
        if extra_label:
            st.caption(extra_label)


def _render_public_testing_info(users: dict):
    """Show user-facing test accounts and support contact on the login page."""
    st.markdown("### Testing accounts")
    st.caption(
        "This is an online user-testing version. Open this link in a browser, "
        "sign in with one of the accounts below, and continue using the same browser later. "
        "No terminal commands or local installation are needed."
    )

    student_users = _usernames_by_role(users, "Student")
    teacher_users = _usernames_by_role(users, "Teacher")
    parent_users = _usernames_by_role(users, "Parent")

    c1, c2, c3 = st.columns(3)

    with c1:
        with st.container(border=True):
            st.markdown("### Student logins")
            st.caption("Use any student account to try the tutoring chat and learner profile.")
            for username in student_users:
                _render_user_credentials(username, users[username])
            st.info(f"All {len(student_users)} student accounts can be used freely for testing.")

    with c2:
        with st.container(border=True):
            st.markdown("### Teacher login")
            st.caption("Use this account to review teacher insights and class overview.")
            for username in teacher_users:
                _render_user_credentials(username, users[username])

    with c3:
        with st.container(border=True):
            st.markdown("### Parent logins")
            st.caption("Use a parent account to view the linked child's weekly summary and home practice.")
            for username in parent_users:
                child_text = _children_text(users[username])
                extra = f"Linked child: {child_text}" if child_text else ""
                _render_user_credentials(username, users[username], extra_label=extra)

    contact = _support_email()
    st.markdown(
        f"""
        <div class="mathbridge-contact-box">
          If you run into any issue, please contact: {_escape(contact)}
        </div>
        """,
        unsafe_allow_html=True,
    )


def _normalize_login_text(value: str, *, strip: bool = True) -> str:
    text = unicodedata.normalize("NFKC", str(value or ""))
    return text.strip() if strip else text


def _validate_login(users: dict, username: str, password: str) -> tuple[bool, dict]:
    normalized_username = _normalize_login_text(username).lower()
    user_record = users.get(normalized_username)

    if not isinstance(user_record, dict):
        return False, {}

    # These are visible testing credentials, not production Auth passwords.
    # Normalize full-width characters and accidental copy/paste whitespace so
    # the displayed credential and the submitted credential compare reliably.
    supplied_password = _normalize_login_text(password)
    expected_password = _normalize_login_text(user_record.get("password", ""))
    return hmac.compare_digest(supplied_password, expected_password), user_record


def render_login():
    init_auth_state()

    users = load_demo_users()

    _render_hero()
    if _public_testing_mode():
        _render_public_testing_info(users)

    st.subheader("Sign in")
    st.caption(
        "Use one of the testing accounts above. "
        "Login is active for the current app session. Log out when you are finished."
    )

    with st.form("mathbridge_login_form", clear_on_submit=False):
        st.markdown("### MathBridge AI Login")
        username = st.text_input("Username", key="mathbridge_username_input")
        password = st.text_input("Password", type="password", key="mathbridge_password_input")
        submitted = st.form_submit_button("Log in")

    if submitted:
        normalized_username = _normalize_login_text(username).lower()
        is_valid, user_record = _validate_login(users, normalized_username, password)

        if is_valid:
            _set_logged_in_user(normalized_username, user_record)
            st.rerun()

        st.error("Invalid username or password.")
    else:
        st.info("Please sign in to continue.")

    _render_demo_shortcuts(users)

    if not _public_testing_mode():
        with st.expander("Local presentation tools", expanded=False):
            _render_account_reference(users)
            st.caption(
                "Default demo passwords are 1234 unless you changed them in data/memory/demo_users.json."
            )


def require_login():
    init_auth_state()

    users = load_demo_users()

    if not st.session_state.logged_in:
        render_login()
        st.stop()


def render_user_panel():
    init_auth_state()

    with st.sidebar:
        st.markdown("### MathBridge AI")
        st.caption("Contextualized learning demo")
        st.divider()

        st.markdown("### Current User")
        st.write(f"**Name:** {st.session_state.display_name}")
        st.write(f"**Role:** {st.session_state.role}")

        if st.session_state.memory_file:
            st.write(f"**Memory:** `{st.session_state.memory_file}`")

        if st.session_state.children:
            child_names = []
            for child in st.session_state.children:
                if isinstance(child, dict):
                    child_names.append(
                        str(child.get("name") or child.get("student_id") or "Child")
                    )
                else:
                    child_names.append(str(child))
            st.write(f"**Linked child:** {', '.join(child_names)}")

        if st.button("Log out", use_container_width=True, key="sidebar_logout"):
            # Clean up any persistent cookie left by an older deployed version.
            _delete_login_cookie(component_key="logout_delete")
            _clear_app_login_state()
            st.rerun()
