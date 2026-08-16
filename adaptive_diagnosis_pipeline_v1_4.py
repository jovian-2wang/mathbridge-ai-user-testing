from __future__ import annotations

"""Single entry-point helpers for MathBridge Adaptive Diagnosis V1.1–V1.4."""

from dataclasses import dataclass
from typing import Any

try:
    from ai.adaptive_diagnosis_schema_v1 import AdaptiveDiagnosisV1, empty_v1
    from ai.adaptive_evidence_collection_v1_1 import EvidenceInputBundle, collect_and_attach_v1_1, collect_evidence_v1_1
    from ai.adaptive_difficulty_hypothesis_v1_2 import generate_and_attach_v1_2
    from ai.adaptive_probe_selection_v1_3 import ProbeSelectionContextV1_3, select_and_attach_v1_3
    from ai.adaptive_diagnosis_update_v1_4 import apply_and_attach_v1_4, build_student_state_patch_v1_4
except ImportError:
    from adaptive_diagnosis_schema_v1 import AdaptiveDiagnosisV1, empty_v1
    from adaptive_evidence_collection_v1_1 import EvidenceInputBundle, collect_and_attach_v1_1, collect_evidence_v1_1
    from adaptive_difficulty_hypothesis_v1_2 import generate_and_attach_v1_2
    from adaptive_probe_selection_v1_3 import ProbeSelectionContextV1_3, select_and_attach_v1_3
    from adaptive_diagnosis_update_v1_4 import apply_and_attach_v1_4, build_student_state_patch_v1_4

PIPELINE_VERSION = "1.4"


def run_initial_layers_v1_4(
    diagnosis: AdaptiveDiagnosisV1,
    evidence_bundle: EvidenceInputBundle,
    *,
    selection_context: ProbeSelectionContextV1_3 | None = None,
) -> AdaptiveDiagnosisV1:
    """Run V1.1 -> V1.2 -> V1.3 for the initial student response."""
    collect_and_attach_v1_1(diagnosis, evidence_bundle)
    generate_and_attach_v1_2(diagnosis)
    select_and_attach_v1_3(diagnosis, selection_context=selection_context)
    return diagnosis


def run_probe_response_v1_4(
    diagnosis: AdaptiveDiagnosisV1,
    followup_bundle: EvidenceInputBundle,
) -> AdaptiveDiagnosisV1:
    """Collect the probe response with V1.1, then finish the episode with V1.4."""
    followup = collect_evidence_v1_1(followup_bundle)
    apply_and_attach_v1_4(diagnosis, followup)
    return diagnosis


def export_student_state_patch_v1_4(diagnosis: AdaptiveDiagnosisV1) -> dict[str, Any]:
    return build_student_state_patch_v1_4(diagnosis)


__all__ = [
    "PIPELINE_VERSION",
    "run_initial_layers_v1_4",
    "run_probe_response_v1_4",
    "export_student_state_patch_v1_4",
    "AdaptiveDiagnosisV1",
    "EvidenceInputBundle",
    "ProbeSelectionContextV1_3",
    "empty_v1",
]
