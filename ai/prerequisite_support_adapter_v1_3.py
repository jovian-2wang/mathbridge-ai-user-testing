from __future__ import annotations

"""
Prerequisite support adapter V1.3.

Purpose:
    Convert approval-gated prerequisite support records into the task-shaped
    `hints[]` and `visuals[]` objects already consumed by tutor_chain.py and
    Visual Contract V1.1.

This module does not:
- choose a representation,
- infer a visual from problem text,
- decide a hint level,
- define curriculum facts.
Those decisions remain in DB support records / visual contracts.
"""

from typing import Any, Mapping


def _dicts(value: Any) -> list[dict[str, Any]]:
    if not isinstance(value, list):
        return []
    return [dict(item) for item in value if isinstance(item, Mapping)]


def remediation_hints(bundle: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    hints = _dicts((bundle or {}).get("hints"))
    hints.sort(
        key=lambda item: int(
            item.get("level")
            or item.get("sequence_no")
            or 0
        )
    )
    return hints


def remediation_visuals(bundle: Mapping[str, Any] | None) -> list[dict[str, Any]]:
    """Return only DB-authored visual contracts.

    A visual_link without a `visual_contract` is intentionally not converted
    into an executable visual. That prevents Python from inventing parameters.
    """
    result: list[dict[str, Any]] = []
    for item in _dicts((bundle or {}).get("visual_links")):
        contract = item.get("visual_contract")
        if not isinstance(contract, Mapping):
            continue

        visual_id = str(
            item.get("visual_id")
            or contract.get("visual_id")
            or item.get("visual_link_id")
            or item.get("record_id")
            or ""
        ).strip()

        if not visual_id:
            continue

        result.append({
            "visual_id": visual_id,
            "visual_role": str(
                item.get("visual_role")
                or contract.get("role")
                or "representation_support"
            ),
            "visual_contract": dict(contract),
            "representation": item.get("representation"),
            "quality_gate_required": bool(
                item.get("quality_gate_required", True)
            ),
            "source_record_id": item.get("record_id"),
        })
    return result


def remediation_support_payload(
    bundle: Mapping[str, Any] | None,
) -> dict[str, list[dict[str, Any]]]:
    return {
        "hints": remediation_hints(bundle),
        "visuals": remediation_visuals(bundle),
    }


__all__ = [
    "remediation_hints",
    "remediation_visuals",
    "remediation_support_payload",
]
