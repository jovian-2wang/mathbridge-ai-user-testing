from __future__ import annotations

"""
MathBridge prerequisite runtime repository.

Reads only approval-gated runtime views. This module does not diagnose a
student, choose a prerequisite from model inference, or assign mastery.

Database ownership:
    curriculum_runtime_prerequisite_routes
    curriculum_runtime_prerequisite_diagnostics
    curriculum_runtime_prerequisite_remediation_nodes
    curriculum_runtime_prerequisite_support_records
"""

from typing import Any

from ai.curriculum_repository import CurriculumRepositoryError, _client


def _rows(response: Any) -> list[dict[str, Any]]:
    data = getattr(response, "data", None) or []
    return [row for row in data if isinstance(row, dict)]


def _read(
    table: str,
    columns: str,
    *,
    filters: dict[str, Any] | None = None,
    order_by: str | None = None,
) -> list[dict[str, Any]]:
    try:
        query = _client().table(table).select(columns)
        for key, value in (filters or {}).items():
            if value is not None and str(value).strip():
                query = query.eq(key, value)
        if order_by:
            query = query.order(order_by)
        return _rows(query.execute())
    except Exception as exc:
        raise CurriculumRepositoryError(
            f"Could not read prerequisite runtime view {table}."
        ) from exc


def get_runtime_prerequisite_routes(
    source_micro_skill_id: str,
) -> list[dict[str, Any]]:
    """Return approved prerequisite routes for one source micro-skill."""
    mid = str(source_micro_skill_id or "").strip()
    if not mid:
        return []
    return _read(
        "curriculum_runtime_prerequisite_routes",
        (
            "route_id,source_micro_skill_id,prerequisite_micro_skill_id,"
            "fallback_prerequisite_micro_skill_id,relationship_type,payload"
        ),
        filters={"source_micro_skill_id": mid},
    )


def get_runtime_prerequisite_diagnostics(
    micro_skill_id: str,
) -> list[dict[str, Any]]:
    """Read the compatible 11-column prerequisite diagnostic runtime view."""
    mid = str(micro_skill_id or "").strip()
    if not mid:
        return []
    return _read(
        "curriculum_runtime_prerequisite_diagnostics",
        (
            "diagnostic_id,micro_skill_id,prerequisite_id,sequence,"
            "diagnostic_prompt,validation_contract,bridge_support_prompt,"
            "visual_id,source_locator,prerequisite_micro_skill_id,payload"
        ),
        filters={"micro_skill_id": mid},
        order_by="sequence",
    )


def get_runtime_prerequisite_remediation_node(
    micro_skill_id: str,
) -> dict[str, Any]:
    """Return one approved remediation node by micro-skill ID."""
    mid = str(micro_skill_id or "").strip()
    if not mid:
        return {}
    rows = _read(
        "curriculum_runtime_prerequisite_remediation_nodes",
        "node_id,micro_skill_id,grade_level,instructional_role,payload",
        filters={"micro_skill_id": mid},
    )
    return rows[0] if rows else {}


def get_runtime_prerequisite_support_records(
    micro_skill_id: str,
) -> list[dict[str, Any]]:
    """Return all approved support records for one remediation micro-skill."""
    mid = str(micro_skill_id or "").strip()
    if not mid:
        return []
    return _read(
        "curriculum_runtime_prerequisite_support_records",
        "record_id,micro_skill_id,source_task_id,record_type,sequence_no,payload",
        filters={"micro_skill_id": mid},
        order_by="sequence_no",
    )


def _group_support(
    rows: list[dict[str, Any]],
) -> dict[str, list[dict[str, Any]]]:
    grouped: dict[str, list[dict[str, Any]]] = {
        "source_tasks": [],
        "hints": [],
        "vocabulary": [],
        "misconceptions": [],
        "visual_links": [],
        "practice_templates": [],
        "evidence_rules": [],
    }
    key_map = {
        "source_task": "source_tasks",
        "hint": "hints",
        "vocabulary": "vocabulary",
        "misconception": "misconceptions",
        "visual_link": "visual_links",
        "practice_template": "practice_templates",
        "evidence_rule": "evidence_rules",
    }
    for row in rows:
        key = key_map.get(str(row.get("record_type") or ""))
        if not key:
            continue
        payload = row.get("payload")
        item = dict(payload) if isinstance(payload, dict) else {}
        item.setdefault("record_id", row.get("record_id"))
        item.setdefault("micro_skill_id", row.get("micro_skill_id"))
        item.setdefault("source_task_id", row.get("source_task_id"))
        item.setdefault("sequence_no", row.get("sequence_no"))
        grouped[key].append(item)

    grouped["hints"].sort(key=lambda x: int(x.get("level") or x.get("sequence_no") or 0))
    return grouped


def get_runtime_prerequisite_remediation_bundle(
    micro_skill_id: str,
) -> dict[str, Any]:
    """Assemble one approved prerequisite-remediation bundle."""
    mid = str(micro_skill_id or "").strip()
    if not mid:
        return {
            "micro_skill_id": "",
            "found": False,
            "node": {},
            "routes": [],
            "diagnostics": [],
            "source_tasks": [],
            "hints": [],
            "vocabulary": [],
            "misconceptions": [],
            "visual_links": [],
            "practice_templates": [],
            "evidence_rules": [],
        }

    node = get_runtime_prerequisite_remediation_node(mid)
    support = _group_support(get_runtime_prerequisite_support_records(mid))
    routes = get_runtime_prerequisite_routes(mid)
    diagnostics = get_runtime_prerequisite_diagnostics(mid)

    return {
        "micro_skill_id": mid,
        "found": bool(node or any(support.values())),
        "node": node,
        "routes": routes,
        "diagnostics": diagnostics,
        **support,
    }


def get_runtime_prerequisite_plan(
    source_micro_skill_id: str,
) -> dict[str, Any]:
    """Resolve the approved next prerequisite edge and its diagnostic.

    This is deterministic repository resolution only. If more than one route
    is approved, sequence/priority should ultimately be added to the DB
    contract; until then the function returns the first runtime row.
    """
    source_mid = str(source_micro_skill_id or "").strip()
    routes = get_runtime_prerequisite_routes(source_mid)
    diagnostics = get_runtime_prerequisite_diagnostics(source_mid)
    if not routes:
        return {
            "source_micro_skill_id": source_mid,
            "available": False,
            "reason": "no_approved_prerequisite_route",
        }

    route = routes[0]
    target_mid = str(route.get("prerequisite_micro_skill_id") or "").strip()
    route_id = str(route.get("route_id") or "").strip()

    diagnostic = next(
        (
            row for row in diagnostics
            if str(row.get("prerequisite_micro_skill_id") or "").strip() == target_mid
            and (
                not route_id
                or str(row.get("prerequisite_id") or "").strip() == route_id
            )
        ),
        {},
    )
    return {
        "source_micro_skill_id": source_mid,
        "available": bool(target_mid and diagnostic),
        "route": route,
        "diagnostic": diagnostic,
        "target_micro_skill_id": target_mid,
        "fallback_prerequisite_micro_skill_id": (
            route.get("fallback_prerequisite_micro_skill_id")
        ),
    }


__all__ = [
    "get_runtime_prerequisite_routes",
    "get_runtime_prerequisite_diagnostics",
    "get_runtime_prerequisite_remediation_node",
    "get_runtime_prerequisite_support_records",
    "get_runtime_prerequisite_remediation_bundle",
    "get_runtime_prerequisite_plan",
]
