"""Teacher-only, read-only check for the governed curriculum connection."""

from __future__ import annotations

from typing import Any

import streamlit as st

from ai.curriculum_repository import (
    CurriculumRepositoryError,
    check_curriculum_connection,
    get_curriculum_bundle,
)


SAMPLE_TEKS_CODE = "6.2A"
RUNTIME_REGISTRIES = (
    "micro_skills",
    "prerequisites",
    "vocabulary",
    "misconceptions",
)


@st.cache_data(show_spinner=False, ttl=60)
def _run_read_only_check() -> dict[str, Any]:
    health = check_curriculum_connection()
    bundle = get_curriculum_bundle(SAMPLE_TEKS_CODE)

    runtime_counts = {
        name: len(bundle.get(name) or [])
        for name in RUNTIME_REGISTRIES
    }

    return {
        **health,
        "sample_teks_code": SAMPLE_TEKS_CODE,
        "sample_found": bool(bundle.get("found")),
        "sample_teks_rows": len(bundle.get("teks") or []),
        "sample_lesson_rows": len(bundle.get("lessons") or []),
        "approved_runtime_counts": runtime_counts,
        "approved_runtime_total": sum(runtime_counts.values()),
    }


def render() -> None:
    st.subheader("Curriculum Connection Check")
    st.caption(
        "Teacher-only, read-only verification of the GitHub → Streamlit Cloud "
        "→ Supabase curriculum path. This page never writes to the database."
    )

    if st.button("Run read-only check", type="primary"):
        _run_read_only_check.clear()

    try:
        status = _run_read_only_check()
    except CurriculumRepositoryError as exc:
        st.error("Curriculum connection check failed.")
        st.code(str(exc))
        st.info(
            "Check that ai/curriculum_repository.py, "
            "data/curriculum_runtime/lookup_index.json, and the existing "
            "Supabase Streamlit Secrets are present on this branch."
        )
        return
    except Exception as exc:
        st.error("Curriculum connection check failed unexpectedly.")
        st.code(type(exc).__name__)
        return

    source_rows_available = (
        status.get("sample_found")
        and status.get("sample_teks_rows", 0) >= 1
        and status.get("sample_lesson_rows", 0) >= 1
    )
    runtime_blocked = status.get("approved_runtime_total") == 0
    passed = (
        status.get("connected") is True
        and status.get("database_read_succeeded") is True
        and status.get("lookup_teks_count") == 59
        and source_rows_available
        and runtime_blocked
    )

    if passed:
        st.success(
            "Connection passed. Streamlit Cloud can read the governed "
            "curriculum store, and pending candidate records remain excluded."
        )
    else:
        st.warning(
            "The connection responded, but one or more expected checks did not pass."
        )

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Supabase read",
        "Passed" if status.get("database_read_succeeded") else "Failed",
    )
    col2.metric("Lookup TEKS", status.get("lookup_teks_count", 0))
    col3.metric("Sample TEKS rows", status.get("sample_teks_rows", 0))
    col4.metric("Sample lesson rows", status.get("sample_lesson_rows", 0))

    st.markdown("#### Governance gate")
    st.code(status.get("governance_filter", "Unavailable"))

    runtime_counts = status.get("approved_runtime_counts") or {}
    st.write(
        "Approved and runtime-enabled candidate records returned for "
        f"sample TEKS `{SAMPLE_TEKS_CODE}`: "
        f"**{status.get('approved_runtime_total', 0)}**"
    )

    with st.expander("Candidate registry details", expanded=False):
        for registry_name in RUNTIME_REGISTRIES:
            st.write(
                f"- `{registry_name}`: "
                f"{runtime_counts.get(registry_name, 0)}"
            )

    st.info(
        "A value of 0 is expected now because all imported candidate records "
        "are still pending and runtime_enabled=false."
    )
