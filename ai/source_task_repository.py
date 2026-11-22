"""Relational retrieval for actual, source-grounded MathBridge tasks.

This module does not read PDFs, spreadsheets, or local curriculum constants at
runtime.  Its input is a selected micro-skill ID; its output is the connected
task graph stored in Supabase.  Student/runtime reads use only database views
that enforce the existing ``approved`` + ``runtime_enabled`` gate.
"""

from __future__ import annotations

from collections import defaultdict
from copy import deepcopy
import time
from threading import Lock
from typing import Any, Iterable

from ai.curriculum_repository import CurriculumRepositoryError, _client


# These two views are optional enhancement layers.  If Supabase tells us that
# one is stably unavailable (missing from schema cache, permission denied, etc.),
# do not repeat the same failing network request for every micro-skill graph.
# The cache is deliberately short-lived so a newly deployed/fixed view is
# retried automatically without requiring a permanent code change.
_OPTIONAL_VIEW_NEGATIVE_TTL_SECONDS = 300.0
_OPTIONAL_VIEW_UNAVAILABLE_UNTIL: dict[str, float] = {}
_OPTIONAL_VIEW_CACHE_LOCK = Lock()


def _exception_chain_text(exc: BaseException) -> str:
    parts: list[str] = []
    current: BaseException | None = exc
    for _ in range(5):
        if current is None:
            break
        parts.append(repr(current))
        current = current.__cause__
    return " ".join(parts).casefold()


def _is_stable_optional_view_failure(exc: BaseException) -> bool:
    """Cache only failures that look like stable schema/permission failures.

    A transient timeout/network error is intentionally NOT negative-cached.
    """
    text = _exception_chain_text(exc)
    stable_markers = (
        "pgrst205",
        "schema cache",
        "could not find the table",
        "relation",
        "does not exist",
        "permission denied",
        "42501",
        "42p01",
        "not found",
    )
    return any(marker in text for marker in stable_markers)


def _optional_view_is_negative_cached(table: str) -> bool:
    now = time.monotonic()
    with _OPTIONAL_VIEW_CACHE_LOCK:
        until = float(_OPTIONAL_VIEW_UNAVAILABLE_UNTIL.get(table) or 0.0)
        if until > now:
            return True
        if table in _OPTIONAL_VIEW_UNAVAILABLE_UNTIL:
            _OPTIONAL_VIEW_UNAVAILABLE_UNTIL.pop(table, None)
    return False


def _mark_optional_view_unavailable(table: str) -> None:
    with _OPTIONAL_VIEW_CACHE_LOCK:
        _OPTIONAL_VIEW_UNAVAILABLE_UNTIL[table] = (
            time.monotonic() + _OPTIONAL_VIEW_NEGATIVE_TTL_SECONDS
        )


def _read_optional_rows(
    table: str,
    columns: str,
    *,
    ids: Iterable[str],
    log_label: str,
) -> list[dict[str, Any]]:
    """Read one optional runtime view with a short negative cache.

    Returned data is intentionally identical to the old failure behavior:
    an unavailable optional view contributes an empty list.
    """
    if _optional_view_is_negative_cached(table):
        return []

    try:
        return _read_rows(
            table,
            columns,
            ids=ids,
        )
    except CurriculumRepositoryError as exc:
        if _is_stable_optional_view_failure(exc):
            _mark_optional_view_unavailable(table)
            print(
                f"{log_label} VIEW UNAVAILABLE; negative-cached for "
                f"{int(_OPTIONAL_VIEW_NEGATIVE_TTL_SECONDS)}s:",
                repr(exc),
                flush=True,
            )
        else:
            # Preserve retry behavior for transient/network failures.
            print(
                f"{log_label} VIEW TEMPORARILY UNAVAILABLE:",
                repr(exc),
                flush=True,
            )
        return []


def _rows(response: Any) -> list[dict[str, Any]]:
    data = getattr(response, "data", None) or []
    return [row for row in data if isinstance(row, dict)]


def _read_rows(table: str, columns: str, *, ids: Iterable[str] | None = None, id_column: str = "source_task_id", micro_skill_id: str | None = None, runtime: bool = False) -> list[dict[str, Any]]:
    """Read a bounded set of curriculum rows with no caller-supplied table name."""
    try:
        query = _client().table(table).select(columns)
        normalized_ids = [str(value).strip() for value in (ids or []) if str(value).strip()]
        if normalized_ids:
            query = query.in_(id_column, normalized_ids)
        if micro_skill_id:
            query = query.eq("micro_skill_id", str(micro_skill_id).strip())
        if runtime:
            query = query.order("sequence_in_skill")
        return _rows(query.execute())
    except Exception as exc:
        raise CurriculumRepositoryError(
            f"Could not read the source-task curriculum table {table}."
        ) from exc


def _payload_map(table: str, id_column: str, ids: Iterable[str]) -> dict[str, dict[str, Any]]:
    rows = _read_rows(table, f"{id_column},payload", ids=ids, id_column=id_column)
    return {
        str(row[id_column]): row["payload"]
        for row in rows
        if row.get(id_column) and isinstance(row.get("payload"), dict)
    }


def _attach_grouped(task_rows: list[dict[str, Any]], groups: dict[str, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    assembled = []
    for task in task_rows:
        item = dict(task)
        item.update(groups.get(str(task.get("source_task_id")), {}))
        assembled.append(item)
    return assembled


def _group_runtime_rows(rows: list[dict[str, Any]], value_key: str) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        source_task_id = str(row.get("source_task_id") or "")
        if source_task_id:
            grouped[source_task_id].append(row.get(value_key) or row)
    return dict(grouped)


def _runtime_graph(micro_skill_id: str) -> list[dict[str, Any]]:
    """Return only teacher-approved, runtime-enabled nodes from database views."""
    tasks = _read_rows(
        "curriculum_runtime_source_tasks",
        "source_task_id,lesson_id,activity_code,canonical_title,student_page_start,student_page_end,task_summary,task_spec,canonical_student_prompt,micro_skill_id,is_primary,sequence_in_skill",
        micro_skill_id=micro_skill_id,
        runtime=True,
    )
    if not tasks:
        return []

    task_ids = [str(row["source_task_id"]) for row in tasks]
    prerequisites = _read_rows(
        "curriculum_runtime_source_task_prerequisites",
        "source_task_id,prerequisite_id,prerequisite_payload",
        ids=task_ids,
    )
    misconceptions = _read_rows(
        "curriculum_runtime_source_task_misconceptions",
        "source_task_id,misconception_id,confirmation_required,misconception_payload",
        ids=task_ids,
    )
    vocabulary = _read_rows(
        "curriculum_runtime_source_task_vocabulary",
        "source_task_id,vocabulary_id,is_required_before_procedural_hint,vocabulary_payload",
        ids=task_ids,
    )
    # This optional enhancement view may be deployed after the core runtime.
    # A stable "unavailable" response is negative-cached for 5 minutes so one
    # cold catalog build does not repeat the same failing Supabase request for
    # every micro-skill.
    vocabulary_support = _read_optional_rows(
        "curriculum_runtime_source_task_vocabulary_support",
        "source_task_id,vocabulary_id,rephrased_task_prompt,priority,access_check_payload,aliases",
        ids=task_ids,
        log_label="VOCABULARY SUPPORT",
    )
    visuals = _read_rows(
        "curriculum_runtime_source_task_visuals",
        "source_task_id,visual_id,visual_role,visual_payload",
        ids=task_ids,
    )
    visual_capabilities = _read_optional_rows(
        "curriculum_runtime_source_task_visual_capabilities",
        "source_task_id,visual_id,canonical_representation_name,pedagogical_purpose,supports_vocabulary_ids,supports_misconception_ids,aliases",
        ids=task_ids,
        log_label="VISUAL CAPABILITIES",
    )
    hints = _read_rows(
        "curriculum_runtime_source_task_hints",
        "hint_id,source_task_id,micro_skill_id,level,purpose,hint_text,visual_id",
        ids=task_ids,
    )
    evidence_rules = _read_rows(
        "curriculum_runtime_source_task_evidence_rules",
        "evidence_rule_id,source_task_id,micro_skill_id,rule_spec",
        ids=task_ids,
    )

    groups: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: {
            "prerequisites": [],
            "misconceptions": [],
            "vocabulary": [],
            "visuals": [],
            "hints": [],
            "evidence_rules": [],
        }
    )
    support_by_key = {
        (str(item.get("source_task_id") or ""), str(item.get("vocabulary_id") or "")): item
        for item in vocabulary_support
        if item.get("source_task_id") and item.get("vocabulary_id")
    }
    visual_capability_by_key = {
        (str(item.get("source_task_id") or ""), str(item.get("visual_id") or "")): item
        for item in visual_capabilities
        if item.get("source_task_id") and item.get("visual_id")
    }
    for row in prerequisites:
        groups[str(row["source_task_id"])]["prerequisites"].append(
            {"prerequisite_id": row.get("prerequisite_id"), **(row.get("prerequisite_payload") or {})}
        )
    for row in misconceptions:
        groups[str(row["source_task_id"])]["misconceptions"].append(
            {
                "misconception_id": row.get("misconception_id"),
                "confirmation_required": bool(row.get("confirmation_required")),
                **(row.get("misconception_payload") or {}),
            }
        )
    for row in vocabulary:
        support = support_by_key.get(
            (str(row.get("source_task_id") or ""), str(row.get("vocabulary_id") or "")), {}
        )
        support_check = support.get("access_check_payload") if isinstance(support.get("access_check_payload"), dict) else {}
        groups[str(row["source_task_id"])]["vocabulary"].append(
            {
                "vocabulary_id": row.get("vocabulary_id"),
                "is_required_before_procedural_hint": bool(row.get("is_required_before_procedural_hint")),
                **(row.get("vocabulary_payload") or {}),
                "aliases": list(support.get("aliases") or []),
                "access_checks": ([support_check] if support_check else []),
                "rephrased_task_prompt": support.get("rephrased_task_prompt"),
                "priority": support.get("priority"),
            }
        )
    for row in visuals:
        capability = visual_capability_by_key.get(
            (str(row.get("source_task_id") or ""), str(row.get("visual_id") or "")), {}
        )
        groups[str(row["source_task_id"])]["visuals"].append(
            {
                "visual_id": row.get("visual_id"),
                "visual_role": row.get("visual_role"),
                **(row.get("visual_payload") or {}),
                **capability,
            }
        )
    for row in hints:
        groups[str(row["source_task_id"])]["hints"].append(row)
    for row in evidence_rules:
        groups[str(row["source_task_id"])]["evidence_rules"].append(row)

    for group in groups.values():
        group["hints"].sort(key=lambda row: int(row.get("level") or 0))
    return _attach_grouped(tasks, groups)


def _review_graph(micro_skill_id: str) -> list[dict[str, Any]]:
    """Return pending source tasks for a teacher-review surface only.

    Do not call this method in the student tutor or parent-facing code.  It is
    deliberately separate from the runtime-gated reader above.
    """
    links = _read_rows(
        "curriculum_source_task_micro_skills",
        "source_task_id,micro_skill_id,is_primary,sequence_in_skill",
        micro_skill_id=micro_skill_id,
    )
    links.sort(key=lambda row: int(row.get("sequence_in_skill") or 0))
    task_ids = [str(row["source_task_id"]) for row in links if row.get("source_task_id")]
    if not task_ids:
        return []

    task_by_id = {
        str(row["source_task_id"]): row
        for row in _read_rows(
            "curriculum_source_tasks",
            "source_task_id,student_source_id,teacher_source_id,lesson_id,activity_code,canonical_title,student_page_start,student_page_end,teacher_page_start,teacher_page_end,task_summary,task_spec,canonical_student_prompt,adaptation_mode,teacher_review_status,runtime_enabled",
            ids=task_ids,
        )
    }
    task_rows = [{**task_by_id[task_id], **link} for task_id, link in ((str(link["source_task_id"]), link) for link in links) if task_id in task_by_id]

    prerequisite_links = _read_rows("curriculum_source_task_prerequisites", "source_task_id,prerequisite_id", ids=task_ids)
    misconception_links = _read_rows("curriculum_source_task_misconceptions", "source_task_id,misconception_id,confirmation_required", ids=task_ids)
    vocabulary_links = _read_rows("curriculum_source_task_vocabulary", "source_task_id,vocabulary_id,is_required_before_procedural_hint", ids=task_ids)
    visual_links = _read_rows("curriculum_source_task_visuals", "source_task_id,visual_id,visual_role", ids=task_ids)
    hints = _read_rows("curriculum_source_task_hints", "hint_id,source_task_id,micro_skill_id,level,purpose,hint_text,visual_id,teacher_review_status,runtime_enabled", ids=task_ids)
    rules = _read_rows("curriculum_source_task_evidence_rules", "evidence_rule_id,source_task_id,micro_skill_id,rule_spec,teacher_review_status,runtime_enabled", ids=task_ids)

    prerequisite_map = _payload_map("curriculum_prerequisites", "prerequisite_id", [row.get("prerequisite_id") for row in prerequisite_links])
    misconception_map = _payload_map("curriculum_misconceptions", "misconception_id", [row.get("misconception_id") for row in misconception_links])
    vocabulary_map = _payload_map("curriculum_vocabulary", "vocabulary_id", [row.get("vocabulary_id") for row in vocabulary_links])
    visual_map = _payload_map("curriculum_visuals", "visual_id", [row.get("visual_id") for row in visual_links])
    source_ids = [
        source_id
        for task in task_rows
        for source_id in (task.get("student_source_id"), task.get("teacher_source_id"))
        if source_id
    ]
    source_map = _payload_map("curriculum_sources", "source_id", source_ids)

    groups: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(
        lambda: {
            "prerequisites": [], "misconceptions": [], "vocabulary": [], "visuals": [], "hints": [], "evidence_rules": []
        }
    )
    for row in prerequisite_links:
        groups[str(row["source_task_id"])]["prerequisites"].append({"prerequisite_id": row.get("prerequisite_id"), **prerequisite_map.get(str(row.get("prerequisite_id")), {})})
    for row in misconception_links:
        groups[str(row["source_task_id"])]["misconceptions"].append({"misconception_id": row.get("misconception_id"), "confirmation_required": bool(row.get("confirmation_required")), **misconception_map.get(str(row.get("misconception_id")), {})})
    for row in vocabulary_links:
        groups[str(row["source_task_id"])]["vocabulary"].append({"vocabulary_id": row.get("vocabulary_id"), "is_required_before_procedural_hint": bool(row.get("is_required_before_procedural_hint")), **vocabulary_map.get(str(row.get("vocabulary_id")), {})})
    for row in visual_links:
        groups[str(row["source_task_id"])]["visuals"].append({"visual_id": row.get("visual_id"), "visual_role": row.get("visual_role"), **visual_map.get(str(row.get("visual_id")), {})})
    for row in hints:
        groups[str(row["source_task_id"])]["hints"].append(row)
    for row in rules:
        groups[str(row["source_task_id"])]["evidence_rules"].append(row)

    for task in task_rows:
        task["sources"] = {
            "student": source_map.get(str(task.get("student_source_id")), {}),
            "teacher": source_map.get(str(task.get("teacher_source_id")), {}),
        }
    for group in groups.values():
        group["hints"].sort(key=lambda row: int(row.get("level") or 0))
    return _attach_grouped(task_rows, groups)


def get_runtime_source_task_graph(micro_skill_id: str) -> list[dict[str, Any]]:
    """Return eligible student-runtime tasks for one selected micro-skill."""
    normalized = str(micro_skill_id or "").strip()
    if not normalized:
        return []
    return _runtime_graph(normalized)


def get_runtime_source_task_catalog() -> list[dict[str, Any]]:
    """Return the small, approval-gated task picker used by the student view."""
    rows = _read_rows(
        "curriculum_runtime_source_tasks",
        "source_task_id,lesson_id,micro_skill_id,is_primary,sequence_in_skill,canonical_title,task_summary,student_page_start,student_page_end",
        runtime=True,
    )
    seen: set[str] = set()
    catalog: list[dict[str, Any]] = []
    for row in rows:
        task_id = str(row.get("source_task_id") or "")
        if task_id and task_id not in seen:
            seen.add(task_id)
            catalog.append(row)
    return catalog


def get_runtime_course_types(catalog: list[dict[str, Any]]) -> dict[str, str]:
    """Describe only lesson types that have released questions in the catalog."""
    lesson_ids=sorted({str(row.get('lesson_id') or '') for row in catalog} - {''})
    if not lesson_ids:
        return {}
    rows=_read_rows('curriculum_lessons','lesson_id,payload',ids=lesson_ids,id_column='lesson_id')
    payloads={str(row['lesson_id']):row.get('payload') or {} for row in rows}
    labels={}
    for lesson_id in lesson_ids:
        payload=payloads.get(lesson_id,{})
        title=payload.get('lesson_title') or lesson_id
        topic=payload.get('topic_title')
        labels[lesson_id]=f'{topic} · {title}' if topic else str(title)
    return labels


def get_runtime_task_catalog() -> list[dict[str, Any]]:
    """Return every approved student task from the one curriculum database.

    A textbook anchor and an original practice template have different source
    provenance, but both are database records subject to the same approval
    gate.  This is intentionally a union at the repository boundary, not a
    local question list or an LLM-generated ``similar`` problem.
    """
    try:
        rows = _read_rows(
            "curriculum_runtime_tasks",
            "source_task_id,micro_skill_id,is_primary,sequence_in_skill,canonical_title,task_summary,task_kind,task_origin",
            runtime=True,
        )
        if rows:
            return rows
    except CurriculumRepositoryError as exc:
        # A partial migration must never make an already-released textbook
        # task disappear. The final migration installs this view; before then,
        # the independent approval-gated readers below remain safe.
        print("UNIFIED TASK VIEW UNAVAILABLE:", repr(exc), flush=True)

    from ai.practice_template_runtime import get_runtime_practice_catalog

    catalog = get_runtime_source_task_catalog()
    try:
        catalog.extend(get_runtime_practice_catalog())
    except CurriculumRepositoryError as exc:
        print("PRACTICE CATALOG UNAVAILABLE:", repr(exc), flush=True)
    return catalog


def get_runtime_task_graph(micro_skill_id: str) -> list[dict[str, Any]]:
    """Return the approved textbook anchors and practice templates for a skill."""
    from ai.practice_template_runtime import get_runtime_practice_task_graph

    normalized = str(micro_skill_id or "").strip()
    if not normalized:
        return []
    graph = _runtime_graph(normalized)
    try:
        graph.extend(get_runtime_practice_task_graph(normalized))
    except CurriculumRepositoryError as exc:
        print("PRACTICE GRAPH UNAVAILABLE:", repr(exc), flush=True)
    return graph


def get_runtime_micro_skill(micro_skill_id: str) -> dict[str, Any]:
    """Read the approved micro-skill record that owns a reviewed task.

    The micro-skill label, target, criteria, and standards must come from the
    same curriculum record as its vocabulary, misconceptions, and task links.
    No concept label is inferred from words in a student message.
    """
    normalized = str(micro_skill_id or "").strip()
    if not normalized:
        return {}
    try:
        query = (
            _client()
            .table("curriculum_micro_skills")
            .select("micro_skill_id,payload,teacher_review_status,runtime_enabled")
            .eq("micro_skill_id", normalized)
            .eq("teacher_review_status", "approved")
            .eq("runtime_enabled", True)
        )
        rows = _rows(query.execute())
    except Exception as exc:
        raise CurriculumRepositoryError(
            "Could not read the approved micro-skill curriculum record."
        ) from exc
    if not rows:
        return {}
    row = rows[0]
    payload = row.get("payload") if isinstance(row.get("payload"), dict) else {}
    return {"micro_skill_id": normalized, **payload}


def get_runtime_learning_workflow(micro_skill_id: str) -> dict[str, Any]:
    """Read the reviewed instructional workflow that owns a micro-skill.

    The workflow records the evidence sequence (attempt, vocabulary check,
    rephrased attempt, misconception confirmation, representation, transfer,
    and so on). It is a database record rather than a Python Grade/lesson
    switch. A missing link returns an empty mapping so callers fail closed.
    """
    normalized = str(micro_skill_id or "").strip()
    if not normalized:
        return {}
    try:
        rows = _rows(
            _client()
            .table("curriculum_runtime_micro_skill_workflows")
            .select("micro_skill_id,workflow_id,workflow_payload")
            .eq("micro_skill_id", normalized)
            .execute()
        )
    except Exception as exc:
        raise CurriculumRepositoryError(
            "Could not read the approved micro-skill instructional workflow."
        ) from exc
    if not rows:
        return {}
    row = rows[0]
    payload = row.get("workflow_payload") if isinstance(row.get("workflow_payload"), dict) else {}
    return {"workflow_id": row.get("workflow_id"), **payload}


def get_runtime_prerequisite_diagnostics(micro_skill_id: str) -> list[dict[str, Any]]:
    """Read only reviewed prerequisite checks for the active micro-skill.

    The much larger prerequisite map is a review queue. It is intentionally
    not a student diagnosis until an author has added this check, an answer
    contract, and bridge support to a released record.
    """
    normalized = str(micro_skill_id or "").strip()
    if not normalized:
        return []
    try:
        rows = _rows(
            _client()
            .table("curriculum_runtime_prerequisite_diagnostics")
            .select(
                "diagnostic_id,micro_skill_id,prerequisite_id,sequence,"
                "diagnostic_prompt,validation_contract,bridge_support_prompt,"
                "visual_id,source_locator"
            )
            .eq("micro_skill_id", normalized)
            .order("sequence")
            .execute()
        )
    except Exception as exc:
        raise CurriculumRepositoryError(
            "Could not read the approved prerequisite diagnostics."
        ) from exc
    return rows



def get_runtime_student_learning_evidence(
    *,
    student_id: str,
    limit: int = 500,
) -> list[dict[str, Any]]:
    """Read the student's persisted micro-skill evidence directly from Supabase.

    Source of truth:
        public.learning_evidence_events

    This function does not assign mastery.  It only returns auditable evidence
    already written by the approved source-task validator/runtime.
    """
    sid = str(student_id or "").strip()
    if not sid:
        return []

    bounded_limit = min(max(int(limit), 1), 1000)

    # Prefer the richer deployed schema, but keep a compatibility fallback for
    # older databases that do not yet expose all optional columns.
    rich_columns = (
        "event_id,student_id,micro_skill_id,correctness,strategy,"
        "explanation_quality,hint_level,vocabulary_support_needed,"
        "similar_problem_success,transfer_success,source_task_id,created_at,gap_summary"
    )
    core_columns = (
        "event_id,student_id,micro_skill_id,correctness,strategy,"
        "explanation_quality,hint_level,vocabulary_support_needed,created_at"
    )

    try:
        response = (
            _client()
            .table("learning_evidence_events")
            .select(rich_columns)
            .eq("student_id", sid)
            .order("created_at")
            .limit(bounded_limit)
            .execute()
        )
        return _rows(response)
    except Exception:
        try:
            response = (
                _client()
                .table("learning_evidence_events")
                .select(core_columns)
                .eq("student_id", sid)
                .order("created_at")
                .limit(bounded_limit)
                .execute()
            )
            return _rows(response)
        except Exception as exc:
            raise CurriculumRepositoryError(
                "Could not read student micro-skill evidence from "
                "learning_evidence_events."
            ) from exc


def teacher_task_prompts(ids):
    """Recover recorded course question wording only from reviewed source tasks."""
    if not ids:
        return {}
    rows = _read_rows("curriculum_runtime_source_tasks", "source_task_id,canonical_student_prompt",
                      ids=ids)
    return {r["source_task_id"]: r["canonical_student_prompt"] for r in rows
            if isinstance(r.get("canonical_student_prompt"), str) and r["canonical_student_prompt"].strip()}


def get_runtime_micro_skills(
    micro_skill_ids: Iterable[str],
) -> list[dict[str, Any]]:
    """Read approved/runtime-enabled micro-skill records in one DB query."""
    ids = []
    seen = set()
    for value in micro_skill_ids or []:
        mid = str(value or "").strip()
        if mid and mid not in seen:
            ids.append(mid)
            seen.add(mid)

    if not ids:
        return []

    try:
        response = (
            _client()
            .table("curriculum_micro_skills")
            .select(
                "micro_skill_id,payload,teacher_review_status,runtime_enabled"
            )
            .in_("micro_skill_id", ids)
            .eq("teacher_review_status", "approved")
            .eq("runtime_enabled", True)
            .execute()
        )
    except Exception as exc:
        raise CurriculumRepositoryError(
            "Could not read approved micro-skill catalog records."
        ) from exc

    result: list[dict[str, Any]] = []
    for row in _rows(response):
        mid = str(row.get("micro_skill_id") or "").strip()
        payload = row.get("payload")
        payload = dict(payload) if isinstance(payload, dict) else {}
        if mid:
            result.append({"micro_skill_id": mid, **payload})
    return result




def get_runtime_student_profiles(
    student_ids: Iterable[str],
) -> dict[str, dict[str, Any]]:
    """Read persisted learner profiles for a class in one Supabase query.

    This returns exactly what is stored in public.student_profiles.profile.
    It deliberately does not inject the contextualization layer's demo/default
    interests, styles, or learning needs.
    """
    ids = []
    seen = set()

    for value in student_ids or []:
        sid = str(value or "").strip()
        if sid and sid not in seen:
            ids.append(sid)
            seen.add(sid)

    if not ids:
        return {}

    try:
        response = (
            _client()
            .table("student_profiles")
            .select("student_id,profile")
            .in_("student_id", ids)
            .execute()
        )
    except Exception as exc:
        raise CurriculumRepositoryError(
            "Could not read persisted student_profiles for Class Overview."
        ) from exc

    result: dict[str, dict[str, Any]] = {}
    for row in _rows(response):
        sid = str(row.get("student_id") or "").strip()
        profile = row.get("profile")
        if sid and isinstance(profile, dict):
            result[sid] = dict(profile)

    return result



def get_runtime_student_learning_events(
    *, student_id: str, micro_skill_id: str, limit: int = 20
) -> list[dict[str, Any]]:
    """Read approved event history for teacher review; no score is computed."""
    if not str(student_id or "").strip() or not str(micro_skill_id or "").strip():
        return []
    try:
        response = (
            _client()
            .table("curriculum_runtime_student_learning_evidence")
            .select(
                "event_type,outcome,correctness,hint_level,vocabulary_status,"
                "math_performance,payload,created_at"
            )
            .eq("student_id", str(student_id))
            .eq("micro_skill_id", str(micro_skill_id))
            .order("created_at")
            .limit(min(max(int(limit), 1), 100))
            .execute()
        )
        return _rows(response)
    except Exception as exc:
        raise CurriculumRepositoryError(
            "Could not read the approved curriculum learning evidence."
        ) from exc


def get_source_task_runtime_context(source_task: dict[str, Any]) -> dict[str, Any]:
    """Build the student-facing curriculum context from one approved graph.

    This is deliberately a formatter, not a second curriculum model.  It
    exposes only connected database records for the selected source task.
    """
    task = dict(source_task or {})
    if not task.get("source_task_id"):
        return {}
    micro_skill = get_runtime_micro_skill(str(task.get("micro_skill_id") or ""))
    try:
        workflow = get_runtime_learning_workflow(str(task.get("micro_skill_id") or ""))
    except CurriculumRepositoryError as exc:
        print("LEARNING WORKFLOW READ ERROR:", repr(exc), flush=True)
        workflow = {}
    try:
        prerequisite_diagnostics = get_runtime_prerequisite_diagnostics(
            str(task.get("micro_skill_id") or "")
        )
    except CurriculumRepositoryError as exc:
        print("PREREQUISITE DIAGNOSTIC READ ERROR:", repr(exc), flush=True)
        prerequisite_diagnostics = []
    vocabulary = [
        {
            **item,
            "vocabulary_id": item.get("vocabulary_id"),
            "term": item.get("canonical_term") or item.get("term"),
            "definition": (
                item.get("student_friendly_definition_en")
                or item.get("definition")
            ),
            "required_before_procedural_hint": bool(
                item.get("is_required_before_procedural_hint")
            ),
        }
        for item in task.get("vocabulary") or []
        if isinstance(item, dict)
    ]
    misconceptions = [
        {
            "misconception_id": item.get("misconception_id"),
            "error_pattern": item.get("error_pattern"),
            "confirm_question": item.get("confirm_question"),
            "confirmation_required": bool(item.get("confirmation_required")),
        }
        for item in task.get("misconceptions") or []
        if isinstance(item, dict)
    ]
    prerequisites = [
        item.get("prerequisite_label") or item.get("label")
        for item in task.get("prerequisites") or []
        if isinstance(item, dict)
        and (item.get("prerequisite_label") or item.get("label"))
    ]
    return {
        "source_task_id": task.get("source_task_id"),
        "canonical_title": task.get("canonical_title"),
        "task_summary": task.get("task_summary"),
        "task_spec": task.get("task_spec") or {},
        "micro_skill": micro_skill,
        "learning_workflow": workflow,
        "vocabulary": vocabulary,
        "misconceptions": misconceptions,
        "prerequisites": prerequisites,
        "prerequisite_diagnostics": prerequisite_diagnostics,
        "hints": list(task.get("hints") or []),
        "visuals": list(task.get("visuals") or []),
        "evidence_rules": list(task.get("evidence_rules") or []),
    }


def resolve_runtime_source_task(student_message: str) -> dict[str, Any] | None:
    """Optionally route a new message using only task-authored routing terms.

    Future source-task records can add ``task_spec.routing_terms``.  The code
    never maintains a ratio/division/fraction keyword map.  A tie or no match
    returns ``None`` so the UI asks the learner to choose an approved task.
    """
    text = str(student_message or "").casefold().strip()
    if not text:
        return None
    candidates = _read_rows(
        "curriculum_runtime_source_tasks",
        "source_task_id,lesson_id,activity_code,canonical_title,student_page_start,student_page_end,task_summary,task_spec,canonical_student_prompt,micro_skill_id,is_primary,sequence_in_skill",
        runtime=True,
    )
    matched: list[dict[str, Any]] = []
    for task in candidates:
        task_spec = task.get("task_spec") or {}
        terms = task_spec.get("routing_terms") if isinstance(task_spec, dict) else []
        if not isinstance(terms, list):
            continue
        normalized_terms = [str(term).casefold().strip() for term in terms if str(term).strip()]
        if any(term in text for term in normalized_terms):
            matched.append(task)
    if len(matched) != 1:
        return None
    selected = matched[0]
    graph = _runtime_graph(str(selected.get("micro_skill_id") or ""))
    return next(
        (item for item in graph if item.get("source_task_id") == selected.get("source_task_id")),
        None,
    )


def get_source_task_visual_plan(
    source_task: dict[str, Any], *, hint_level: int = 0,
    requested_visual_id: str | None = None,
    requested_visual_role: str | None = None,
    vocabulary_ids: Iterable[str] | None = None,
    misconception_id: str | None = None,
) -> dict[str, Any]:
    """Return an executable, database-authored visual plan for one task.

    The plan intentionally fails closed.  If a reviewed task has only a visual
    *name* but no renderer specification, the UI shows no visual rather than
    letting an LLM invent colors, quantities, or objects.
    """
    visuals = [item for item in source_task.get("visuals") or [] if isinstance(item, dict)]

    # The tutor may name one approved visual ID after seeing the task's
    # database-provided candidates. This function only performs exact ID
    # validation; it does not assign points, infer a barrier, or rank visuals.
    # If the tutor did not request one, the author-designated required visual
    # remains the explicit task default.
    required_visual = next(
        (
            visual
            for visual in visuals
            if requested_visual_id
            and str(visual.get("visual_id") or "") == str(requested_visual_id)
        ),
        None,
    )
    if required_visual is None and requested_visual_role:
        required_visual = next(
            (
                visual
                for visual in visuals
                if str(visual.get("visual_role") or "") == str(requested_visual_role)
            ),
            None,
        )
    if required_visual is None:
        required_visual = next(
            (visual for visual in visuals if visual.get("visual_role") == "required"),
            None,
        )
    if not isinstance(required_visual, dict):
        return {
            "needs_visual": False,
            "visual_type": "none",
            "visual_data": {},
            "reason": "The reviewed task has no required visual record.",
        }

    visual_spec = required_visual.get("visual_spec")
    if not isinstance(visual_spec, dict):
        return {
            "needs_visual": False,
            "visual_type": "none",
            "visual_data": {},
            "reason": "The required visual has no approved renderer specification.",
        }

    renderer = str(visual_spec.get("renderer") or "").strip()
    show = str(visual_spec.get("show") or "always")
    if show == "on_hint_level_3_or_request" and int(hint_level) < 3:
        return {
            "needs_visual": False,
            "visual_type": "none",
            "visual_data": {},
            "reason": "The approved visual is scheduled for the third hint or a direct request.",
        }
    if not renderer:
        return {
            "needs_visual": False,
            "visual_type": "none",
            "visual_data": {},
            "reason": "The required visual has no approved renderer name.",
        }

    return {
        "needs_visual": True,
        # Renderer names are data. The visual runtime owns the generic
        # capability registry, so a new grade/module never adds a mapping here.
        "visual_type": f"curriculum:{renderer}",
        "visual_data": deepcopy(visual_spec),
        "image_caption": str(
            visual_spec.get("caption")
            or required_visual.get("canonical_name")
            or "Reviewed class-task visual"
        ),
        "reason": "Database-authored reviewed source-task visual.",
        "generated_by": "Reviewed source-task renderer",
        "visual_id": required_visual.get("visual_id"),
    }


def record_source_task_answer_evidence(
    *,
    student_id: str,
    source_task: dict[str, Any],
    is_correct: bool,
    hint_level: int,
    strategy: str,
    evidence_is_correct: bool | None = None,
    answer_status: str = "not_yet_validated",
    matched_relationship_ids: Iterable[str] | None = None,
    explanation_quality: str = "not_yet_validated",
    vocabulary_support_needed: bool | None = None,
    gap_summary: dict | None = None,
) -> bool:
    """Persist an auditable answer attempt without assigning mastery.

    A later deterministic validator/teacher review decides whether a set of
    events satisfies the linked evidence rule.  This function deliberately
    never derives mastery from an LLM response.
    """
    rules = source_task.get("evidence_rules") or []
    hints = source_task.get("hints") or []
    visuals = source_task.get("visuals") or []
    rule = rules[0] if isinstance(rules, list) and rules else {}
    visible_hint = next(
        (hint for hint in hints if int(hint.get("level") or 0) == min(max(int(hint_level), 0) + 1, 5)),
        None,
    )
    required_visual = next(
        (visual for visual in visuals if visual.get("visual_role") == "required"),
        None,
    )
    row = {
        "student_id": str(student_id),
        "micro_skill_id": str(source_task.get("micro_skill_id") or ""),
        "correctness": bool(is_correct if evidence_is_correct is None else evidence_is_correct),
        "strategy": " | ".join(
            item
            for item in (
                str(strategy or "student_answer_attempt"),
                f"source_task_status={str(answer_status or 'not_yet_validated')}",
                (
                    "relationships=" + ",".join(
                        str(value) for value in (matched_relationship_ids or []) if str(value)
                    )
                    if matched_relationship_ids else ""
                ),
            )
            if item
        ),
        "explanation_quality": explanation_quality,
        "hint_level": min(max(int(hint_level), 0), 5),
        "vocabulary_support_needed": (
            bool(vocabulary_support_needed)
            if vocabulary_support_needed is not None else bool(hint_level >= 1)
        ),
        "source_task_id": str(source_task.get("source_task_id") or ""),
        "evidence_rule_id": rule.get("evidence_rule_id"),
        "source_task_hint_id": visible_hint.get("hint_id") if isinstance(visible_hint, dict) else None,
        "visual_id": required_visual.get("visual_id") if isinstance(required_visual, dict) else None,
    }
    if gap_summary is not None:
        row["gap_summary"] = deepcopy(gap_summary)
        # Partial/mixed evidence is not a whole-task incorrect judgment.
        row["correctness"] = True if gap_summary.get("task_complete") else None
    if not row["student_id"] or not row["micro_skill_id"] or not row["source_task_id"]:
        return False
    try:
        _client().table("learning_evidence_events").insert(row).execute()
        return True
    except Exception as exc:
        print("SOURCE TASK EVIDENCE WRITE ERROR:", repr(exc), flush=True)
        return False


def get_source_task_review_graph(micro_skill_id: str) -> list[dict[str, Any]]:
    """Return the full structured graph for teacher review, including pending nodes."""
    normalized = str(micro_skill_id or "").strip()
    if not normalized:
        return []
    return _review_graph(normalized)


__all__ = [
    "get_runtime_task_catalog",
    "get_runtime_task_graph",
    "get_runtime_source_task_catalog",
    "get_runtime_course_types",
    "get_runtime_source_task_graph",
    "get_runtime_micro_skill",
    "get_runtime_learning_workflow",
    "get_runtime_prerequisite_diagnostics",
    "get_runtime_student_learning_events",
    "get_runtime_student_learning_evidence",
    "get_runtime_student_profiles",
    "get_runtime_micro_skills",
    "get_source_task_runtime_context",
    "resolve_runtime_source_task",
    "get_source_task_visual_plan",
    "get_source_task_review_graph",
    "record_source_task_answer_evidence",
]
