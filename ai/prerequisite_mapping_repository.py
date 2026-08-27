from __future__ import annotations

"""
Approval-gated prerequisite mapping repository.

Production reads only `curriculum_runtime_prerequisite_routes`, so candidate
rows (`pending`, `runtime_enabled=false`) remain invisible to student runtime.
"""

from typing import Any

from ai.prerequisite_repository import get_runtime_prerequisite_routes


def get_runtime_fraction_prerequisite_mappings(
    source_micro_skill_id: str,
) -> list[dict[str, Any]]:
    source_mid = str(source_micro_skill_id or "").strip()
    if not source_mid:
        return []

    rows = get_runtime_prerequisite_routes(source_mid)
    result: list[dict[str, Any]] = []

    for row in rows:
        payload = row.get("payload")
        payload = payload if isinstance(payload, dict) else {}
        mapping = payload.get("fraction_prerequisite_mapping")
        if not isinstance(mapping, dict):
            continue

        result.append({
            "route_id": str(row.get("route_id") or "").strip(),
            "source_micro_skill_id": str(
                row.get("source_micro_skill_id") or source_mid
            ).strip(),
            "prerequisite_micro_skill_id": str(
                row.get("prerequisite_micro_skill_id") or ""
            ).strip(),
            "fallback_prerequisite_micro_skill_id": str(
                row.get("fallback_prerequisite_micro_skill_id") or ""
            ).strip(),
            "relationship_type": str(
                row.get("relationship_type") or ""
            ).strip(),
            "mapping": dict(mapping),
        })

    return result


__all__ = ["get_runtime_fraction_prerequisite_mappings"]
