from __future__ import annotations

"""Single entry-point helpers for MathBridge Adaptive Diagnosis V1.1–V1.4.

V1.4 + prerequisite mapping bridge:
    V1.1 evidence
    -> V1.2 difficulty hypothesis
    -> approval-gated prerequisite mapping bridge
    -> V1.3 probe selection
"""

from typing import Any

try:
    from ai.adaptive_diagnosis_schema_v1 import AdaptiveDiagnosisV1, empty_v1
    from archive.unused.ai.adaptive_evidence_collection_v1_1 import EvidenceInputBundle
    from archive.unused.ai.adaptive_evidence_collection_v1_1 import collect_and_attach_v1_1
    from archive.unused.ai.adaptive_evidence_collection_v1_1 import collect_evidence_v1_1
    from archive.unused.ai.adaptive_evidence_diagnostic_tags_v1_1 import attach_explicit_diagnostic_tags_v1_1
    from archive.unused.ai.adaptive_difficulty_hypothesis_v1_2 import generate_and_attach_v1_2
    from archive.unused.ai.adaptive_probe_selection_v1_3 import ProbeSelectionContextV1_3
    from archive.unused.ai.adaptive_probe_selection_v1_3 import select_and_attach_v1_3
    from archive.unused.ai.adaptive_prerequisite_mapping_bridge_v1 import attach_prerequisite_mapping_hypothesis
    from archive.unused.ai.adaptive_prerequisite_mapping_bridge_v1 import build_prerequisite_mapping_probe
    from archive.unused.ai.adaptive_diagnosis_update_v1_4 import apply_and_attach_v1_4
    from archive.unused.ai.adaptive_diagnosis_update_v1_4 import build_student_state_patch_v1_4
except ImportError:
    from ai.adaptive_diagnosis_schema_v1 import AdaptiveDiagnosisV1, empty_v1
    from archive.unused.ai.adaptive_evidence_collection_v1_1 import (
        EvidenceInputBundle,
        collect_and_attach_v1_1,
        collect_evidence_v1_1,
    )
    from archive.unused.ai.adaptive_evidence_diagnostic_tags_v1_1 import (
        attach_explicit_diagnostic_tags_v1_1,
    )
    from archive.unused.ai.adaptive_difficulty_hypothesis_v1_2 import generate_and_attach_v1_2
    from archive.unused.ai.adaptive_probe_selection_v1_3 import (
        ProbeSelectionContextV1_3,
        select_and_attach_v1_3,
    )
    from archive.unused.ai.adaptive_prerequisite_mapping_bridge_v1 import (
        attach_prerequisite_mapping_hypothesis,
        build_prerequisite_mapping_probe,
    )
    from archive.unused.ai.adaptive_diagnosis_update_v1_4 import (
        apply_and_attach_v1_4,
        build_student_state_patch_v1_4,
    )

PIPELINE_VERSION = "1.4+prerequisite_mapping_v1"


def run_initial_layers_v1_4(
    diagnosis: AdaptiveDiagnosisV1,
    evidence_bundle: EvidenceInputBundle,
    *,
    selection_context: ProbeSelectionContextV1_3 | None = None,
) -> AdaptiveDiagnosisV1:
    """Run evidence -> hypothesis -> mapped prerequisite -> probe selection."""

    # Layer 1
    collect_and_attach_v1_1(diagnosis, evidence_bundle)

    # Generic adapter: preserve only explicit validator/runtime diagnostic tags.
    attach_explicit_diagnostic_tags_v1_1(
        diagnosis.evidence_collection,
        evidence_bundle,
    )

    # Layer 2
    generate_and_attach_v1_2(diagnosis)

    # Approval-gated curriculum mapping. If no approved mapping is visible,
    # diagnosis continues exactly through the existing V1.3 path.
    diagnosis, mapping_match = attach_prerequisite_mapping_hypothesis(
        diagnosis
    )
    mapped_probe = build_prerequisite_mapping_probe(
        diagnosis,
        mapping_match,
    )

    if mapped_probe is not None:
        diagnosis.probe_selection = mapped_probe
    else:
        select_and_attach_v1_3(
            diagnosis,
            selection_context=selection_context,
        )

    return diagnosis


def run_probe_response_v1_4(
    diagnosis: AdaptiveDiagnosisV1,
    followup_bundle: EvidenceInputBundle,
) -> AdaptiveDiagnosisV1:
    """Collect the probe response with V1.1, then finish the episode with V1.4."""
    followup = collect_evidence_v1_1(followup_bundle)
    attach_explicit_diagnostic_tags_v1_1(
        followup,
        followup_bundle,
    )
    apply_and_attach_v1_4(diagnosis, followup)
    return diagnosis


def export_student_state_patch_v1_4(
    diagnosis: AdaptiveDiagnosisV1,
) -> dict[str, Any]:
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
