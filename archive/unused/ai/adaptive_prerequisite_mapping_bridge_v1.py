from __future__ import annotations

"""
Adaptive diagnosis <-> prerequisite mapping bridge V1.

Responsibilities:
1. Read only approval-gated prerequisite mappings.
2. Match exact machine-readable diagnostic tags from evidence to DB-authored
   `trigger_hypotheses` / `do_not_trigger_for`.
3. Add only a *possible* `prerequisite_gap` hypothesis.
4. Build a `prerequisite_check` ProbeRecord using the matched DB route.

No Grade-4/5 skill IDs, fraction rules, or R1/R2/R3/R4 decisions are hard-coded
in this module.
"""

from dataclasses import dataclass
from typing import Any, Iterable

from ai.adaptive_diagnosis_schema_v1 import (
    AdaptiveDiagnosisV1,
    HypothesisRecord,
    ProbeRecord,
    clamp_confidence,
)
from archive.unused.ai.prerequisite_mapping_repository import get_runtime_fraction_prerequisite_mappings


def _norm(value: Any) -> str:
    return str(value or "").strip().casefold()


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, (list, tuple, set)):
        return [str(x) for x in value if str(x).strip()]
    return []


def _dedupe(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        text = str(value or "").strip()
        key = _norm(text)
        if not text or key in seen:
            continue
        seen.add(key)
        out.append(text)
    return out


def evidence_diagnostic_tags(diagnosis: AdaptiveDiagnosisV1) -> list[str]:
    tags: list[str] = []
    for event in diagnosis.evidence_collection.evidence_events:
        metadata = event.metadata or {}
        tags.extend(_strings(metadata.get("diagnostic_tags")))
        tags.extend(_strings(metadata.get("diagnostic_tag")))
        tags.extend(_strings(metadata.get("error_pattern_key")))
        tags.extend(_strings(metadata.get("error_pattern_keys")))
    return _dedupe(tags)


@dataclass
class PrerequisiteMappingMatch:
    matched: bool = False
    route_id: str = ""
    source_micro_skill_id: str = ""
    prerequisite_micro_skill_id: str = ""
    fallback_prerequisite_micro_skill_id: str = ""
    matched_trigger_tags: list[str] = None
    blocked_by_tags: list[str] = None
    approved_fraction_visual_families: list[str] = None
    preferred_fraction_visual: str = ""
    mapping_status: str = ""
    fraction_relevance: str = ""

    def __post_init__(self) -> None:
        self.matched_trigger_tags = list(self.matched_trigger_tags or [])
        self.blocked_by_tags = list(self.blocked_by_tags or [])
        self.approved_fraction_visual_families = list(
            self.approved_fraction_visual_families or []
        )


def match_runtime_prerequisite_mapping(
    diagnosis: AdaptiveDiagnosisV1,
) -> PrerequisiteMappingMatch:
    source_mid = str(diagnosis.context.micro_skill_id or "").strip()
    if not source_mid:
        return PrerequisiteMappingMatch()

    observed = evidence_diagnostic_tags(diagnosis)
    observed_norm = {_norm(tag): tag for tag in observed}
    if not observed_norm:
        return PrerequisiteMappingMatch(
            source_micro_skill_id=source_mid
        )

    try:
        mappings = get_runtime_fraction_prerequisite_mappings(source_mid)
    except Exception:
        # Mapping availability must never break diagnosis.
        return PrerequisiteMappingMatch(
            source_micro_skill_id=source_mid
        )

    for row in mappings:
        mapping = row.get("mapping")
        mapping = mapping if isinstance(mapping, dict) else {}

        triggers = _strings(mapping.get("trigger_hypotheses"))
        blocks = _strings(mapping.get("do_not_trigger_for"))

        matched_triggers = [
            observed_norm[_norm(tag)]
            for tag in triggers
            if _norm(tag) in observed_norm
        ]
        matched_blocks = [
            observed_norm[_norm(tag)]
            for tag in blocks
            if _norm(tag) in observed_norm
        ]

        if matched_blocks:
            continue
        if not matched_triggers:
            continue

        return PrerequisiteMappingMatch(
            matched=True,
            route_id=str(row.get("route_id") or ""),
            source_micro_skill_id=source_mid,
            prerequisite_micro_skill_id=str(
                row.get("prerequisite_micro_skill_id") or ""
            ),
            fallback_prerequisite_micro_skill_id=str(
                row.get("fallback_prerequisite_micro_skill_id") or ""
            ),
            matched_trigger_tags=matched_triggers,
            blocked_by_tags=[],
            approved_fraction_visual_families=_strings(
                mapping.get("approved_fraction_visual_families")
            ),
            preferred_fraction_visual=str(
                mapping.get(
                    "preferred_visual_when_fraction_evidence_is_active"
                ) or ""
            ),
            mapping_status=str(mapping.get("mapping_status") or ""),
            fraction_relevance=str(mapping.get("fraction_relevance") or ""),
        )

    return PrerequisiteMappingMatch(
        source_micro_skill_id=source_mid
    )


def _next_hypothesis_id(diagnosis: AdaptiveDiagnosisV1) -> str:
    used: set[int] = set()
    for item in diagnosis.difficulty_hypothesis.hypotheses:
        text = str(item.hypothesis_id or "")
        if text.startswith("H") and text[1:].isdigit():
            used.add(int(text[1:]))
    n = 1
    while n in used:
        n += 1
    return f"H{n:03d}"


def attach_prerequisite_mapping_hypothesis(
    diagnosis: AdaptiveDiagnosisV1,
    match: PrerequisiteMappingMatch | None = None,
) -> tuple[AdaptiveDiagnosisV1, PrerequisiteMappingMatch]:
    match = match or match_runtime_prerequisite_mapping(diagnosis)
    if not match.matched or not match.prerequisite_micro_skill_id:
        return diagnosis, match

    # Do not duplicate an existing prerequisite-gap hypothesis for this target.
    for item in diagnosis.difficulty_hypothesis.hypotheses:
        if (
            item.type == "prerequisite_gap"
            and item.target == match.prerequisite_micro_skill_id
        ):
            return diagnosis, match

    supporting_ids: list[str] = []
    confidences: list[float] = []
    trigger_norm = {_norm(x) for x in match.matched_trigger_tags}

    for event in diagnosis.evidence_collection.evidence_events:
        metadata = event.metadata or {}
        event_tags = _strings(metadata.get("diagnostic_tags"))
        if any(_norm(tag) in trigger_norm for tag in event_tags):
            supporting_ids.append(event.evidence_id)
            confidences.append(event.confidence)

    confidence = clamp_confidence(
        max(confidences, default=0.70) * 0.85
    )

    record = HypothesisRecord(
        hypothesis_id=_next_hypothesis_id(diagnosis),
        type="prerequisite_gap",
        target=match.prerequisite_micro_skill_id,
        confidence=confidence,
        status="possible",
        supporting_evidence=_dedupe(supporting_ids),
        contradicting_evidence=[],
        reason=(
            "An approval-gated prerequisite mapping matched explicit diagnostic "
            f"tag(s): {', '.join(match.matched_trigger_tags)}. "
            "This creates a possible prerequisite gap only; the approved "
            "prerequisite probe is still required before support is activated."
        ),
        requires_confirmation=True,
    )
    diagnosis.difficulty_hypothesis.hypotheses.append(record)

    # Make the mapped prerequisite actionable without claiming confirmation.
    diagnosis.difficulty_hypothesis.leading_hypothesis_id = record.hypothesis_id
    diagnosis.difficulty_hypothesis.overall_confidence = max(
        diagnosis.difficulty_hypothesis.overall_confidence,
        record.confidence,
    )
    return diagnosis, match


def build_prerequisite_mapping_probe(
    diagnosis: AdaptiveDiagnosisV1,
    match: PrerequisiteMappingMatch,
) -> ProbeRecord | None:
    if not match.matched:
        return None

    hypothesis = next(
        (
            item
            for item in diagnosis.difficulty_hypothesis.hypotheses
            if item.type == "prerequisite_gap"
            and item.target == match.prerequisite_micro_skill_id
        ),
        None,
    )
    if hypothesis is None:
        return None

    used = max(0, int(diagnosis.context.probe_count_for_task))
    budget = max(1, int(diagnosis.context.max_probe_budget))
    if used >= budget:
        return None

    return ProbeRecord(
        probe_needed=True,
        probe_id=f"P{used + 1:03d}",
        probe_type="prerequisite_check",
        target_hypotheses=[hypothesis.hypothesis_id],
        target_dimension="prerequisite",
        language=diagnosis.context.interface_language,
        representation_type="none",
        strategy_key="approved_prerequisite_mapping_check",
        strategy_params={
            "route_id": match.route_id,
            "source_micro_skill_id": match.source_micro_skill_id,
            "prerequisite_micro_skill_id": match.prerequisite_micro_skill_id,
            "fallback_prerequisite_micro_skill_id": (
                match.fallback_prerequisite_micro_skill_id
            ),
            "matched_trigger_tags": list(match.matched_trigger_tags),
            "approved_fraction_visual_families": list(
                match.approved_fraction_visual_families
            ),
            "preferred_fraction_visual": match.preferred_fraction_visual,
            "mapping_status": match.mapping_status,
            "fraction_relevance": match.fraction_relevance,
            "answer_reveal_policy": "never",
            "math_demand_policy": "preserve",
        },
        math_demand_preserved=True,
        reveals_final_answer=False,
        selection_reason=(
            "An approved prerequisite mapping matched explicit diagnostic "
            "evidence. Probe the mapped prerequisite before any remediation."
        ),
        expected_evidence_dimension="prerequisite",
        expected_student_action=(
            "Respond to the approved prerequisite diagnostic for the mapped "
            "earlier micro-skill."
        ),
        fallback_options=[],
        probe_index=used + 1,
        remaining_probe_budget=max(0, budget - used - 1),
    )


__all__ = [
    "PrerequisiteMappingMatch",
    "evidence_diagnostic_tags",
    "match_runtime_prerequisite_mapping",
    "attach_prerequisite_mapping_hypothesis",
    "build_prerequisite_mapping_probe",
]
