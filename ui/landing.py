import streamlit as st

from ui import student as student_ui


_HERO_STYLE = """
<style>
.mathbridge-home {
    border: 1px solid #e5e7eb;
    border-radius: 18px;
    padding: 24px 26px;
    background: #ffffff;
    margin-bottom: 18px;
}
.mathbridge-home-title {
    font-size: 2rem;
    line-height: 1.15;
    font-weight: 800;
    color: #111827;
    margin: 0 0 8px 0;
}
.mathbridge-home-subtitle {
    font-size: 1rem;
    color: #4b5563;
    line-height: 1.5;
    margin: 0;
}
</style>
"""


def _nav_buttons() -> None:
    role = st.session_state.get("role", "")

    if role == "Student":
        if st.button(
            "Open Student Chat",
            use_container_width=True,
            type="primary",
        ):
            st.session_state.view = "student"
            st.rerun()
        return

    if role == "Teacher":
        col1, col2 = st.columns(2)

        with col1:
            if st.button(
                "Open Teacher Dashboard",
                use_container_width=True,
                type="primary",
            ):
                st.session_state.view = "teacher"
                st.rerun()

        with col2:
            if st.button(
                "Open Class Overview",
                use_container_width=True,
            ):
                st.session_state.view = "class_overview"
                st.rerun()
        return

    if role == "Parent":
        if st.button(
            "Open Parent Summary",
            use_container_width=True,
            type="primary",
        ):
            st.session_state.view = "parent"
            st.rerun()


def render():
    st.markdown(_HERO_STYLE, unsafe_allow_html=True)

    # Preserve the current student overview/settings experience.
    if st.session_state.get("role") == "Student":
        student_ui.render_student_overview_settings()
        return

    display_name = (
        st.session_state.get("display_name")
        or st.session_state.get("username")
        or "User"
    )
    role = st.session_state.get("role", "")

    if role == "Teacher":
        subtitle = "Review student learning or open the class overview."
    elif role == "Parent":
        subtitle = "View the linked student's learning summary and home practice."
    else:
        subtitle = "Choose where you would like to continue."

    st.markdown(
        f"""
        <section class="mathbridge-home">
          <h1 class="mathbridge-home-title">MathBridge AI</h1>
          <p class="mathbridge-home-subtitle">
            Welcome, {display_name}. {subtitle}
          </p>
        </section>
        """,
        unsafe_allow_html=True,
    )

    _nav_buttons()
