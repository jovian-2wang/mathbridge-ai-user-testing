from __future__ import annotations

"""
MathBridge prerequisite routing runtime V1.1.

This module owns transition mechanics only:
    source skill -> approved prerequisite probe
    probe pass -> return upward
    probe fail -> approved remediation node
    remediation independent pass -> return upward
    remediation independent fail -> approved lower prerequisite probe

It never infers a prerequisite from a raw wrong answer. A caller may invoke
this runtime only after the diagnosis/workflow layer has selected a
prerequisite check and an authoritative validation result exists.
"""

from typing import Any

from ai.adaptive_diagnosis_schema_v1_1 import PrerequisiteDiagnosisUpdate
from ai.prerequisite_repository import (
    get_runtime_prerequisite_plan,
    get_runtime_prerequisite_remediation_bundle,
)


def build_prerequisite_probe_plan(
    source_micro_skill_id: str,
) -> dict[str, Any]:
    """Return the next approved probe plan, or an explicit unavailable result."""
    plan = get_runtime_prerequisite_plan(source_micro_skill_id)
    if not plan.get("available"):
        return {
            "action": "continue_current_skill_support",
            "status": "prerequisite_check_unavailable",
            "source_micro_skill_id": str(source_micro_skill_id or "").strip(),
            "diagnostic": {},
            "route": plan.get("route") or {},
            "prerequisite_update": PrerequisiteDiagnosisUpdate(
                status="not_checked",
                return_target_micro_skill_id=str(source_micro_skill_id or "").strip() or None,
                note=str(plan.get("reason") or "No approved prerequisite diagnostic is available."),
            ).__dict__,
        }

    route = plan["route"]
    diagnostic = plan["diagnostic"]
    target_mid = str(plan.get("target_micro_skill_id") or "").strip()

    update = PrerequisiteDiagnosisUpdate(
        prerequisite_micro_skill_id=target_mid or None,
        prerequisite_id=str(route.get("route_id") or "") or None,
        status="possible",
        probe_id=str(diagnostic.get("diagnostic_id") or "") or None,
        fallback_prerequisite_micro_skill_id=(
            str(route.get("fallback_prerequisite_micro_skill_id") or "") or None
        ),
        return_target_micro_skill_id=str(source_micro_skill_id or "").strip() or None,
        note="Approved prerequisite probe is ready; no gap has been confirmed.",
    )
    return {
        "action": "present_prerequisite_probe",
        "status": "prerequisite_check_ready",
        "source_micro_skill_id": str(source_micro_skill_id or "").strip(),
        "target_micro_skill_id": target_mid,
        "route": route,
        "diagnostic": diagnostic,
        "prerequisite_update": update.__dict__,
    }


def route_after_prerequisite_probe(
    *,
    source_micro_skill_id: str,
    prerequisite_micro_skill_id: str,
    prerequisite_id: str | None,
    diagnostic_id: str | None,
    evidence_is_correct: bool,
) -> dict[str, Any]:
    """Route only from an authoritative prerequisite diagnostic result."""
    source_mid = str(source_micro_skill_id or "").strip()
    prereq_mid = str(prerequisite_micro_skill_id or "").strip()

    if evidence_is_correct:
        update = PrerequisiteDiagnosisUpdate(
            prerequisite_micro_skill_id=prereq_mid or None,
            prerequisite_id=str(prerequisite_id or "") or None,
            status="probe_passed",
            probe_id=str(diagnostic_id or "") or None,
            return_target_micro_skill_id=source_mid or None,
            note="Prerequisite probe passed; return to the source skill.",
        )
        return {
            "action": "return_to_source_skill",
            "status": "prerequisite_clear",
            "source_micro_skill_id": source_mid,
            "target_micro_skill_id": prereq_mid,
            "prerequisite_update": update.__dict__,
        }

    bundle = get_runtime_prerequisite_remediation_bundle(prereq_mid)
    if not bundle.get("found"):
        update = PrerequisiteDiagnosisUpdate(
            prerequisite_micro_skill_id=prereq_mid or None,
            prerequisite_id=str(prerequisite_id or "") or None,
            status="support_needed",
            probe_id=str(diagnostic_id or "") or None,
            return_target_micro_skill_id=source_mid or None,
            note="Probe did not clear the prerequisite, but no approved remediation bundle is released.",
        )
        return {
            "action": "continue_current_skill_support",
            "status": "prerequisite_support_not_released",
            "source_micro_skill_id": source_mid,
            "target_micro_skill_id": prereq_mid,
            "remediation_bundle": {},
            "prerequisite_update": update.__dict__,
        }

    update = PrerequisiteDiagnosisUpdate(
        prerequisite_micro_skill_id=prereq_mid or None,
        prerequisite_id=str(prerequisite_id or "") or None,
        status="remediating",
        probe_id=str(diagnostic_id or "") or None,
        remediation_micro_skill_id=prereq_mid or None,
        return_target_micro_skill_id=source_mid or None,
        note="Approved remediation may begin after the prerequisite probe did not clear.",
    )
    return {
        "action": "activate_prerequisite_remediation",
        "status": "prerequisite_support_needed",
        "source_micro_skill_id": source_mid,
        "target_micro_skill_id": prereq_mid,
        "remediation_bundle": bundle,
        "prerequisite_update": update.__dict__,
    }


def route_after_remediation_independent_check(
    *,
    active_prerequisite_micro_skill_id: str,
    return_target_micro_skill_id: str,
    evidence_is_correct: bool,
) -> dict[str, Any]:
    """Move upward after independent success, or downward only via an approved route."""
    active_mid = str(active_prerequisite_micro_skill_id or "").strip()
    return_mid = str(return_target_micro_skill_id or "").strip()

    if evidence_is_correct:
        update = PrerequisiteDiagnosisUpdate(
            prerequisite_micro_skill_id=active_mid or None,
            status="cleared",
            remediation_micro_skill_id=active_mid or None,
            return_target_micro_skill_id=return_mid or None,
            note="Independent remediation check passed; return upward.",
        )
        return {
            "action": "return_upward",
            "status": "prerequisite_remediation_check_passed",
            "from_micro_skill_id": active_mid,
            "return_target_micro_skill_id": return_mid,
            "prerequisite_update": update.__dict__,
        }

    lower_plan = get_runtime_prerequisite_plan(active_mid)
    if not lower_plan.get("available"):
        update = PrerequisiteDiagnosisUpdate(
            prerequisite_micro_skill_id=active_mid or None,
            status="independent_check_needed",
            remediation_micro_skill_id=active_mid or None,
            return_target_micro_skill_id=return_mid or None,
            note="Independent check remains unsuccessful and no lower approved prerequisite probe is released.",
        )
        return {
            "action": "continue_remediation",
            "status": "lower_prerequisite_not_released",
            "from_micro_skill_id": active_mid,
            "prerequisite_update": update.__dict__,
        }

    next_mid = str(lower_plan.get("target_micro_skill_id") or "").strip()
    update = PrerequisiteDiagnosisUpdate(
        prerequisite_micro_skill_id=next_mid or None,
        prerequisite_id=str((lower_plan.get("route") or {}).get("route_id") or "") or None,
        status="possible",
        probe_id=str((lower_plan.get("diagnostic") or {}).get("diagnostic_id") or "") or None,
        fallback_prerequisite_micro_skill_id=(
            str((lower_plan.get("route") or {}).get("fallback_prerequisite_micro_skill_id") or "") or None
        ),
        return_target_micro_skill_id=active_mid or None,
        note="A lower approved prerequisite probe is ready; present the probe before any lower remediation.",
    )
    return {
        "action": "present_lower_prerequisite_probe",
        "status": "lower_prerequisite_check_ready",
        "from_micro_skill_id": active_mid,
        "target_micro_skill_id": next_mid,
        "route": lower_plan.get("route") or {},
        "diagnostic": lower_plan.get("diagnostic") or {},
        "prerequisite_update": update.__dict__,
    }


__all__ = [
    "build_prerequisite_probe_plan",
    "route_after_prerequisite_probe",
    "route_after_remediation_independent_check",
]
