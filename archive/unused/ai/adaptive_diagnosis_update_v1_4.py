from __future__ import annotations

"""
MathBridge Adaptive Diagnosis — V1.4 Diagnosis Update

Layer implemented here:
    Diagnosis Update only.

Inputs
------
- initial/episode EvidenceCollection (Layer 1)
- prior DifficultyHypothesis (Layer 2)
- selected ProbeRecord (Layer 3)
- follow-up EvidenceCollection produced by V1.1 after the probe response

Outputs
-------
- updated hypothesis statuses (supported / weakened / rejected / still possible)
- multidimensional DiagnosisUpdate
- optional condensed student-memory patch

Hard boundaries
---------------
1. V1.4 never declares mathematical mastery. It only opens/closes a gate for
   the separate rule-based mastery engine.
2. A vocabulary/language/visual support event alone never lowers math mastery.
3. A generic wrong answer never becomes a confirmed misconception.
4. A misconception is only persisted as confirmed when explicit rule/student
   evidence supplies a misconception_id and confirmation method.
5. Validator conflict blocks negative mathematical inference.
"""

from dataclasses import dataclass, field, replace
from typing import Any, Iterable

try:
    from ai.adaptive_diagnosis_schema_v1 import (
        AdaptiveDiagnosisV1,
        ConfirmedMisconception,
        DiagnosisUpdate,
        DifficultyHypothesis,
        DimensionAssessment,
        EvidenceCollection,
        EvidenceRecord,
        HypothesisRecord,
        MasteryEvidenceGate,
        ProbeRecord,
        VocabularyTermUpdate,
        clamp_confidence,
    )
except ImportError:
    from ai.adaptive_diagnosis_schema_v1 import (
        AdaptiveDiagnosisV1,
        ConfirmedMisconception,
        DiagnosisUpdate,
        DifficultyHypothesis,
        DimensionAssessment,
        EvidenceCollection,
        EvidenceRecord,
        HypothesisRecord,
        MasteryEvidenceGate,
        ProbeRecord,
        VocabularyTermUpdate,
        clamp_confidence,
    )


V1_4_VERSION = "1.4"


@dataclass(frozen=True)
class DiagnosisUpdatePolicyV1_4:
    supported_success_confidence: float = 0.82
    independent_success_confidence: float = 0.92
    targeted_failure_confidence: float = 0.78
    weakened_confidence_cap: float = 0.35
    rejected_confidence_cap: float = 0.08
    repeated_support_threshold: int = 2


DEFAULT_POLICY = DiagnosisUpdatePolicyV1_4()


@dataclass
class DiagnosisUpdateResultV1_4:
    combined_evidence: EvidenceCollection
    updated_hypotheses: DifficultyHypothesis
    diagnosis_update: DiagnosisUpdate
    followup_evidence_id_map: dict[str, str] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Evidence episode merge
# ---------------------------------------------------------------------------


def _copy_event(event: EvidenceRecord, *, evidence_id: str) -> EvidenceRecord:
    return EvidenceRecord(
        evidence_id=evidence_id,
        source=event.source,
        dimension=event.dimension,
        target=event.target,
        result=event.result,
        strength=event.strength,
        modality=event.modality,
        language=event.language,
        observation=event.observation,
        confidence=event.confidence,
        problem_id=event.problem_id,
        probe_id=event.probe_id,
        visual_id=event.visual_id,
        vocabulary_term=event.vocabulary_term,
        metadata=dict(event.metadata or {}),
    )


def merge_episode_evidence_v1_4(
    initial: EvidenceCollection,
    followup: EvidenceCollection,
) -> tuple[EvidenceCollection, dict[str, str]]:
    """
    Merge initial + probe-response evidence while guaranteeing unique IDs.

    V1.1 collections start at E001 independently. When a diagnostic episode
    contains multiple responses, V1.4 remaps follow-up IDs so references remain
    unambiguous in logs and teacher evidence.
    """
    merged_events = [_copy_event(e, evidence_id=e.evidence_id) for e in initial.evidence_events]
    used = {e.evidence_id for e in merged_events}
    next_index = 1
    for eid in used:
        if eid.startswith("E") and eid[1:].isdigit():
            next_index = max(next_index, int(eid[1:]) + 1)

    mapping: dict[str, str] = {}
    for event in followup.evidence_events:
        candidate = event.evidence_id
        if candidate in used or not candidate:
            while f"E{next_index:03d}" in used:
                next_index += 1
            candidate = f"E{next_index:03d}"
            next_index += 1
        used.add(candidate)
        mapping[event.evidence_id] = candidate
        merged_events.append(_copy_event(event, evidence_id=candidate))

    merged = EvidenceCollection(
        # The latest response/evaluation is most useful at the episode head.
        student_response=followup.student_response,
        answer_evaluation=followup.answer_evaluation,
        evidence_events=merged_events,
    )
    return merged, mapping


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------


def _events(
    collection: EvidenceCollection,
    *,
    dimension: str | None = None,
    result: str | None = None,
    strength: str | None = None,
) -> list[EvidenceRecord]:
    out = list(collection.evidence_events)
    if dimension is not None:
        out = [e for e in out if e.dimension == dimension]
    if result is not None:
        out = [e for e in out if e.result == result]
    if strength is not None:
        out = [e for e in out if e.strength == strength]
    return out


def _ids(events: Iterable[EvidenceRecord]) -> list[str]:
    return [e.evidence_id for e in events]


def _dedupe(items: Iterable[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        value = str(item or "").strip()
        if not value or value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out


def _has_validator_conflict(collection: EvidenceCollection) -> bool:
    if collection.answer_evaluation.validator_agreement == "conflict":
        return True
    return any(e.source == "validator_conflict" for e in collection.evidence_events)


def _math_events(collection: EvidenceCollection) -> list[EvidenceRecord]:
    return [e for e in collection.evidence_events if e.dimension == "concept"]


def _latest_math_result(collection: EvidenceCollection) -> tuple[bool | None, str, list[str]]:
    if _has_validator_conflict(collection):
        return None, "unknown", []
    correct = collection.answer_evaluation.math_correct
    math = _math_events(collection)
    if correct is True:
        positive = [e for e in math if e.result == "positive"]
        strength = "independent" if any(e.strength == "independent" for e in positive) else "supported"
        return True, strength, _ids(positive)
    if correct is False:
        negative = [e for e in math if e.result == "negative"]
        strength = "independent" if any(e.strength == "independent" for e in negative) else "supported"
        return False, strength, _ids(negative)
    return None, "unknown", []


def _remap_ids(ids: Iterable[str], mapping: dict[str, str]) -> list[str]:
    return [mapping.get(x, x) for x in ids]


def _updated_leading(records: list[HypothesisRecord]) -> tuple[str | None, float]:
    rank = {"confirmed": 5, "supported": 4, "active": 3, "possible": 2, "weakened": 1, "rejected": 0}
    eligible = [r for r in records if r.status not in {"rejected", "weakened"} and r.confidence > 0]
    if not eligible:
        return None, 0.0
    eligible.sort(key=lambda r: (rank.get(r.status, 0), r.confidence), reverse=True)
    return eligible[0].hypothesis_id, eligible[0].confidence


def _transition(
    h: HypothesisRecord,
    *,
    status: str | None = None,
    confidence: float | None = None,
    supporting: Iterable[str] = (),
    contradicting: Iterable[str] = (),
    reason_suffix: str = "",
) -> HypothesisRecord:
    return replace(
        h,
        status=status or h.status,
        confidence=clamp_confidence(h.confidence if confidence is None else confidence),
        supporting_evidence=_dedupe(list(h.supporting_evidence) + list(supporting)),
        contradicting_evidence=_dedupe(list(h.contradicting_evidence) + list(contradicting)),
        reason=(h.reason + (" " if h.reason and reason_suffix else "") + reason_suffix).strip(),
    )


# ---------------------------------------------------------------------------
# Hypothesis status update
# ---------------------------------------------------------------------------


def update_hypotheses_v1_4(
    prior: DifficultyHypothesis,
    probe: ProbeRecord,
    followup: EvidenceCollection,
    *,
    followup_id_map: dict[str, str] | None = None,
    policy: DiagnosisUpdatePolicyV1_4 = DEFAULT_POLICY,
) -> DifficultyHypothesis:
    mapping = followup_id_map or {}
    correct, strength, raw_math_ids = _latest_math_result(followup)
    math_ids = _remap_ids(raw_math_ids, mapping)
    conflict = _has_validator_conflict(followup)
    target_ids = set(probe.target_hypotheses or [])

    dim_events = {
        d: _events(followup, dimension=d)
        for d in ["vocabulary", "language", "representation", "unit_orientation", "answer_format"]
    }
    dim_ids = {d: _remap_ids(_ids(ev), mapping) for d, ev in dim_events.items()}

    updated: list[HypothesisRecord] = []
    for h in prior.hypotheses:
        targeted = not target_ids or h.hypothesis_id in target_ids

        if h.type == "validator_conflict":
            if conflict:
                updated.append(_transition(
                    h, status="active", confidence=max(h.confidence, 0.95),
                    reason_suffix="Follow-up validation still conflicts; mathematical inference remains blocked.",
                ))
            elif followup.answer_evaluation.math_correct is not None:
                updated.append(_transition(
                    h, status="rejected", confidence=policy.rejected_confidence_cap,
                    contradicting=math_ids,
                    reason_suffix="Follow-up validation resolved the evaluator conflict.",
                ))
            else:
                updated.append(h)
            continue

        if conflict:
            # Do not strengthen math hypotheses while evaluators disagree.
            updated.append(h)
            continue

        if not targeted:
            updated.append(h)
            continue

        if h.type == "vocabulary_access":
            if correct is True and probe.probe_type in {"rephrase", "term_clarification", "language_switch", "bilingual_support"}:
                updated.append(_transition(
                    h, status="supported", confidence=max(h.confidence, policy.supported_success_confidence),
                    supporting=math_ids + dim_ids["language"],
                    reason_suffix="Correct mathematics after wording/term support supports a vocabulary-access explanation without implying a concept deficit.",
                ))
            elif correct is False and probe.probe_type in {"rephrase", "term_clarification"}:
                updated.append(_transition(
                    h, status="weakened", confidence=min(h.confidence, policy.weakened_confidence_cap),
                    contradicting=math_ids,
                    reason_suffix="The student remained incorrect after the target term was reduced or clarified, so vocabulary alone is less likely to explain the difficulty.",
                ))
            elif correct is True and probe.probe_type == "retry_without_support" and strength == "independent":
                updated.append(_transition(
                    h, status="weakened", confidence=min(h.confidence, 0.28),
                    contradicting=math_ids,
                    reason_suffix="Independent success on a follow-up item reduces evidence for an ongoing vocabulary barrier.",
                ))
            else:
                updated.append(h)
            continue

        if h.type == "language_access":
            language_positive = [e for e in dim_events["language"] if e.result == "positive"]
            language_negative = [e for e in dim_events["language"] if e.result == "negative"]
            if correct is True and probe.probe_type in {"language_switch", "bilingual_support"}:
                updated.append(_transition(
                    h, status="supported", confidence=max(h.confidence, 0.86),
                    supporting=math_ids + _remap_ids(_ids(language_positive), mapping),
                    reason_suffix="Correct mathematics after alternate/bilingual language support supports language access as a meaningful pathway.",
                ))
            elif correct is False and probe.probe_type in {"language_switch", "bilingual_support"}:
                updated.append(_transition(
                    h, status="weakened", confidence=min(h.confidence, 0.42),
                    contradicting=math_ids + _remap_ids(_ids(language_negative), mapping),
                    reason_suffix="Alternate-language support did not resolve the mathematical response, so language alone is insufficient to explain the difficulty.",
                ))
            elif correct is True and probe.probe_type == "retry_without_support" and strength == "independent":
                updated.append(_transition(
                    h, status="weakened", confidence=min(h.confidence, 0.30),
                    contradicting=math_ids,
                    reason_suffix="Independent success on a parallel item shows the student can access the skill without the prior language support on this check.",
                ))
            elif correct is False and probe.probe_type == "retry_without_support" and h.status == "supported":
                updated.append(_transition(
                    h, status="supported", confidence=max(h.confidence, 0.88),
                    supporting=math_ids,
                    reason_suffix="Performance dropped again when language support was removed, strengthening the access-path hypothesis.",
                ))
            else:
                updated.append(h)
            continue

        if h.type == "representation_access":
            rep_positive = [e for e in dim_events["representation"] if e.result == "positive"]
            rep_negative = [e for e in dim_events["representation"] if e.result == "negative"]
            if correct is True and probe.probe_type in {"visual_support", "representation_switch"}:
                updated.append(_transition(
                    h, status="supported", confidence=max(h.confidence, 0.83),
                    supporting=math_ids + _remap_ids(_ids(rep_positive), mapping),
                    reason_suffix="Correct mathematics with an approved representation supports that representation as an effective access pathway.",
                ))
            elif correct is False and probe.probe_type in {"visual_support", "representation_switch"}:
                updated.append(_transition(
                    h, status="weakened", confidence=min(h.confidence, 0.45),
                    contradicting=math_ids + _remap_ids(_ids(rep_negative), mapping),
                    reason_suffix="The alternate approved representation did not resolve the response, so representation alone is less likely to explain the difficulty.",
                ))
            elif correct is True and probe.probe_type == "retry_without_support" and strength == "independent":
                updated.append(_transition(
                    h, status="weakened", confidence=min(h.confidence, 0.30),
                    contradicting=math_ids,
                    reason_suffix="Independent parallel-item success reduces evidence for an ongoing representation barrier.",
                ))
            elif correct is False and probe.probe_type == "retry_without_support" and h.status == "supported":
                updated.append(_transition(
                    h, status="supported", confidence=max(h.confidence, 0.86),
                    supporting=math_ids,
                    reason_suffix="Performance dropped when representation support was removed, strengthening the access-path hypothesis.",
                ))
            else:
                updated.append(h)
            continue

        if h.type == "unit_orientation":
            orient = dim_events["unit_orientation"]
            positive = [e for e in orient if e.result == "positive"]
            negative = [e for e in orient if e.result == "negative"]
            if positive and probe.probe_type == "orientation_check":
                updated.append(_transition(
                    h, status="supported", confidence=max(h.confidence, 0.84),
                    supporting=_remap_ids(_ids(positive), mapping),
                    reason_suffix="A targeted orientation check corrected/clarified the requested rate direction, supporting orientation as the prior sticking point.",
                ))
            elif negative and probe.probe_type == "orientation_check":
                updated.append(_transition(
                    h, status="supported", confidence=max(h.confidence, 0.92),
                    supporting=_remap_ids(_ids(negative), mapping),
                    reason_suffix="The student still reversed/misidentified the requested orientation during a direct orientation check.",
                ))
            else:
                updated.append(h)
            continue

        if h.type == "task_interpretation":
            if correct is True and probe.probe_type == "rephrase":
                updated.append(_transition(
                    h, status="supported", confidence=max(h.confidence, 0.80),
                    supporting=math_ids,
                    reason_suffix="Correct performance after a meaning-preserving restatement supports task interpretation as part of the original difficulty.",
                ))
            elif correct is False and probe.probe_type == "rephrase":
                updated.append(_transition(
                    h, status="weakened", confidence=min(h.confidence, 0.40),
                    contradicting=math_ids,
                    reason_suffix="A clearer restatement did not resolve the mathematical response, so interpretation alone is less likely.",
                ))
            else:
                updated.append(h)
            continue

        if h.type == "procedural_gap":
            if probe.target_dimension == "procedure" and probe.probe_type == "intermediate_step":
                if correct is False:
                    updated.append(_transition(
                        h, status="supported", confidence=max(h.confidence, policy.targeted_failure_confidence),
                        supporting=math_ids,
                        reason_suffix="The student was not able to complete the isolated next procedural step.",
                    ))
                elif correct is True:
                    updated.append(_transition(
                        h, status="weakened", confidence=min(h.confidence, policy.weakened_confidence_cap),
                        contradicting=math_ids,
                        reason_suffix="The isolated next procedural step was completed correctly, weakening a broad procedural-gap explanation.",
                    ))
                else:
                    updated.append(h)
            else:
                updated.append(h)
            continue

        if h.type == "arithmetic_error":
            if probe.target_dimension == "arithmetic" and probe.probe_type == "intermediate_step":
                if correct is False:
                    updated.append(_transition(
                        h, status="supported", confidence=max(h.confidence, policy.targeted_failure_confidence),
                        supporting=math_ids,
                        reason_suffix="The isolated computation step remained incorrect, supporting an arithmetic difficulty on this item.",
                    ))
                elif correct is True:
                    updated.append(_transition(
                        h, status="weakened", confidence=min(h.confidence, policy.weakened_confidence_cap),
                        contradicting=math_ids,
                        reason_suffix="The isolated computation step was correct, weakening arithmetic error as the primary explanation.",
                    ))
                else:
                    updated.append(h)
            else:
                updated.append(h)
            continue

        if h.type == "answer_format_or_semantic_parse":
            semantic = followup.answer_evaluation.semantic_match
            if semantic is True or correct is True:
                ids = dim_ids["answer_format"] + math_ids
                updated.append(_transition(
                    h, status="rejected", confidence=policy.rejected_confidence_cap,
                    contradicting=ids,
                    reason_suffix="The follow-up explanation/semantic validation resolved the response meaning, so the earlier parse concern should not be treated as student math error.",
                ))
            elif semantic is False:
                updated.append(_transition(
                    h, status="supported", confidence=max(h.confidence, 0.78),
                    supporting=dim_ids["answer_format"],
                    reason_suffix="The student's follow-up still could not be semantically aligned with the expected mathematical response.",
                ))
            else:
                updated.append(h)
            continue

        if h.type == "accidental_error":
            if probe.probe_type == "retry_without_support" and strength == "independent":
                if correct is True:
                    updated.append(_transition(
                        h, status="supported", confidence=max(h.confidence, 0.72),
                        supporting=math_ids,
                        reason_suffix="A clean self-check/parallel retry succeeded without support, consistent with a one-off slip rather than a stable conceptual gap.",
                    ))
                elif correct is False:
                    updated.append(_transition(
                        h, status="rejected", confidence=policy.rejected_confidence_cap,
                        contradicting=math_ids,
                        reason_suffix="The error persisted on an unsupported retry, making a one-off accidental explanation unlikely.",
                    ))
                else:
                    updated.append(h)
            else:
                updated.append(h)
            continue

        if h.type == "transfer_gap":
            if probe.probe_type in {"example", "retry_without_support"}:
                if correct is True:
                    updated.append(_transition(
                        h, status="weakened", confidence=min(h.confidence, 0.28),
                        contradicting=math_ids,
                        reason_suffix="Successful performance on the parallel/bridging task weakens a transfer-gap explanation.",
                    ))
                elif correct is False:
                    updated.append(_transition(
                        h, status="supported", confidence=max(h.confidence, 0.76),
                        supporting=math_ids,
                        reason_suffix="Difficulty persisted on a parallel/bridging task, supporting a transfer concern while not by itself proving a misconception.",
                    ))
                else:
                    updated.append(h)
            else:
                updated.append(h)
            continue

        if h.type == "concept_misconception":
            if correct is True:
                cap = 0.18 if strength == "independent" else 0.32
                updated.append(_transition(
                    h, status="weakened", confidence=min(h.confidence, cap),
                    contradicting=math_ids,
                    reason_suffix="Correct mathematical evidence weakens a broad concept-misconception explanation for this diagnostic episode.",
                ))
            elif correct is False and probe.probe_type in {"ask_explanation", "counterexample", "intermediate_step", "orientation_check"}:
                updated.append(_transition(
                    h, status="supported", confidence=max(h.confidence, 0.72),
                    supporting=math_ids,
                    reason_suffix="The difficulty persisted through a targeted diagnostic probe, supporting a concept-level concern but not confirming a named misconception.",
                ))
            else:
                updated.append(h)
            continue

        if h.type == "insufficient_evidence":
            if correct is not None or any(dim_events.values()):
                updated.append(_transition(
                    h, status="rejected", confidence=policy.rejected_confidence_cap,
                    contradicting=math_ids + sum(dim_ids.values(), []),
                    reason_suffix="The follow-up produced new diagnostic evidence, so 'insufficient evidence' no longer needs to lead.",
                ))
            else:
                updated.append(h)
            continue

        updated.append(h)

    lead_id, overall = _updated_leading(updated)
    return DifficultyHypothesis(
        hypotheses=updated,
        leading_hypothesis_id=lead_id,
        overall_confidence=overall,
    )


# ---------------------------------------------------------------------------
# Dimension assessments
# ---------------------------------------------------------------------------


def _assessment(status: str, confidence: float, evidence: Iterable[str] = (), *, note: str = "", languages: Iterable[str] = (), reps: Iterable[str] = ()) -> DimensionAssessment:
    return DimensionAssessment(
        status=status,
        confidence=confidence,
        evidence=_dedupe(evidence),
        successful_languages=_dedupe(languages),
        successful_representations=_dedupe(reps),
        note=note,
    )


def _build_dimensions(
    combined: EvidenceCollection,
    followup: EvidenceCollection,
    probe: ProbeRecord,
    *,
    id_map: dict[str, str],
    policy: DiagnosisUpdatePolicyV1_4,
) -> dict[str, DimensionAssessment]:
    correct, strength, raw_math_ids = _latest_math_result(followup)
    math_ids = _remap_ids(raw_math_ids, id_map)
    conflict = _has_validator_conflict(followup)

    dims: dict[str, DimensionAssessment] = {}

    # Concept understanding
    if conflict:
        dims["concept_understanding"] = _assessment("unclear", 0.10, note="Validator conflict blocks mathematical inference.")
    elif correct is True and strength == "independent":
        dims["concept_understanding"] = _assessment("strong", policy.independent_success_confidence, math_ids, note="Independent correct mathematical evidence was observed.")
    elif correct is True:
        dims["concept_understanding"] = _assessment("partial", policy.supported_success_confidence, math_ids, note="Correct mathematics was demonstrated with recorded support; treat as supported evidence, not independent mastery.")
    elif correct is False:
        dims["concept_understanding"] = _assessment("weak" if probe.target_dimension == "concept" else "partial", 0.70 if probe.target_dimension == "concept" else 0.58, math_ids, note="The follow-up remained incorrect; the reason still depends on the targeted diagnostic dimension.")
    else:
        dims["concept_understanding"] = _assessment("unclear", 0.10)

    # Vocabulary
    vocab_negative = _events(combined, dimension="vocabulary", result="negative")
    vocab_terms = _dedupe([e.vocabulary_term or e.target for e in vocab_negative])
    if vocab_terms:
        if correct is True and probe.probe_type in {"rephrase", "term_clarification", "language_switch", "bilingual_support"}:
            dims["vocabulary_understanding"] = _assessment("partial", 0.86, _ids(vocab_negative) + math_ids, note="Student accessed the mathematics after vocabulary/language support; academic terminology still needs support.")
        else:
            dims["vocabulary_understanding"] = _assessment("weak", 0.82, _ids(vocab_negative), note="Explicit academic-term difficulty was observed.")
    else:
        independent_terms = followup.student_response.academic_terms_used if correct is True and strength == "independent" else []
        if independent_terms:
            dims["vocabulary_understanding"] = _assessment("strong", 0.78, math_ids, note="Student used registered academic terminology during independent correct work.")
        else:
            dims["vocabulary_understanding"] = _assessment("unclear", 0.20)

    # Language access
    lang_pos = _events(followup, dimension="language", result="positive")
    lang_neg = _events(followup, dimension="language", result="negative")
    if lang_pos:
        langs = [e.language for e in lang_pos if e.language in {"en", "es", "zh"}]
        dims["language_access"] = _assessment("supported", 0.86, _remap_ids(_ids(lang_pos), id_map), languages=langs, note="Correct work followed recorded language-access support.")
    elif correct is True and strength == "independent":
        langs = [x for x in followup.student_response.detected_languages if x in {"en", "es", "zh"}]
        dims["language_access"] = _assessment("independent", 0.80, math_ids, languages=langs, note="The student completed the follow-up without language support.")
    elif lang_neg:
        dims["language_access"] = _assessment("unclear", 0.55, _remap_ids(_ids(lang_neg), id_map), note="Language support did not resolve the response; this does not prove language is the barrier.")
    else:
        dims["language_access"] = _assessment("unclear", 0.20)

    # Representation access
    rep_pos = _events(followup, dimension="representation", result="positive")
    rep_neg_follow = _events(followup, dimension="representation", result="negative")
    rep_neg_all = _events(combined, dimension="representation", result="negative")
    if rep_pos:
        reps = [e.target for e in rep_pos]
        dims["representation_access"] = _assessment("supported", 0.84, _remap_ids(_ids(rep_pos), id_map), reps=reps, note="An approved representation supported a correct response.")
    elif correct is True and strength == "independent":
        dims["representation_access"] = _assessment("independent", 0.76, math_ids, note="The student completed the follow-up without representation support.")
    elif len(_dedupe([e.target for e in rep_neg_all])) >= 2:
        dims["representation_access"] = _assessment("barrier", 0.72, _ids(rep_neg_all), note="The student remained unsuccessful across multiple distinct approved representations.")
    elif rep_neg_follow:
        dims["representation_access"] = _assessment("unclear", 0.55, _remap_ids(_ids(rep_neg_follow), id_map), note="One representation did not resolve the response; this is not enough to label a representation barrier.")
    else:
        dims["representation_access"] = _assessment("untested", 0.0)

    # Procedure / arithmetic
    if probe.probe_type == "intermediate_step" and probe.target_dimension == "procedure":
        dims["procedural_accuracy"] = _assessment("partial" if correct else "weak", 0.74 if correct else 0.79, math_ids, note="Assessment is based on an isolated procedural step, not the whole task.")
    elif correct is True and strength == "independent":
        dims["procedural_accuracy"] = _assessment("strong", 0.82, math_ids)
    else:
        dims["procedural_accuracy"] = _assessment("unclear", 0.20)

    if probe.probe_type == "intermediate_step" and probe.target_dimension == "arithmetic":
        dims["arithmetic_accuracy"] = _assessment("partial" if correct else "weak", 0.74 if correct else 0.79, math_ids, note="Assessment is based on an isolated computation step.")
    elif correct is True and strength == "independent":
        dims["arithmetic_accuracy"] = _assessment("strong", 0.82, math_ids)
    else:
        dims["arithmetic_accuracy"] = _assessment("unclear", 0.20)

    # Task interpretation
    if probe.probe_type == "rephrase" and probe.target_dimension == "task_interpretation":
        dims["task_interpretation"] = _assessment("partial" if correct else "weak", 0.78 if correct else 0.68, math_ids, note="A meaning-preserving restatement was used to test task interpretation.")
    elif correct is True and strength == "independent":
        dims["task_interpretation"] = _assessment("strong", 0.82, math_ids)
    else:
        dims["task_interpretation"] = _assessment("unclear", 0.20)

    # Transfer
    parallel = probe.probe_type == "retry_without_support" and bool(
        probe.strategy_params.get("source_policy") == "same_micro_skill_approved_pool"
        or probe.strategy_params.get("require_new_equivalent_item")
        or probe.strategy_params.get("do_not_repeat_solved_item")
        or probe.strategy_key == "parallel_independent_retry_after_supported_success"
    )
    if parallel and strength == "independent":
        dims["transfer"] = _assessment("demonstrated" if correct else "not_demonstrated", 0.86 if correct else 0.75, math_ids, note="Transfer was checked on a new approved item from the same micro-skill.")
    elif probe.probe_type == "example":
        dims["transfer"] = _assessment("demonstrated" if correct else "not_demonstrated", 0.72, math_ids, note="Transfer evidence came from an approved bridging/parallel example.")
    else:
        dims["transfer"] = _assessment("untested", 0.0)

    # Unit orientation as an extra V1.4 dimension (useful for R3/R4).
    orient_pos = _events(followup, dimension="unit_orientation", result="positive")
    orient_neg = _events(followup, dimension="unit_orientation", result="negative")
    if orient_pos:
        dims["unit_orientation"] = _assessment("strong" if strength == "independent" else "partial", 0.88, _remap_ids(_ids(orient_pos), id_map))
    elif orient_neg:
        dims["unit_orientation"] = _assessment("weak", 0.90, _remap_ids(_ids(orient_neg), id_map))
    else:
        dims["unit_orientation"] = _assessment("unclear", 0.0)

    return dims


# ---------------------------------------------------------------------------
# Vocabulary / misconception / mastery gate
# ---------------------------------------------------------------------------


def _vocabulary_updates(
    combined: EvidenceCollection,
    followup: EvidenceCollection,
    probe: ProbeRecord,
    *,
    policy: DiagnosisUpdatePolicyV1_4,
) -> list[VocabularyTermUpdate]:
    negative = _events(combined, dimension="vocabulary", result="negative")
    terms = _dedupe([e.vocabulary_term or e.target for e in negative])
    updates: list[VocabularyTermUpdate] = []
    correct, strength, _ = _latest_math_result(followup)

    for term in terms:
        term_events = [e for e in negative if (e.vocabulary_term or e.target) == term]
        support_count = len(term_events)
        if correct is True and strength == "independent" and term in followup.student_response.academic_terms_used:
            status = "uses_term_independently"
            independent_delta = 1
            support_delta = 0
        elif support_count >= policy.repeated_support_threshold or probe.probe_index >= policy.repeated_support_threshold:
            status = "repeated_support_needed"
            independent_delta = 0
            support_delta = 1
        else:
            status = "support_needed"
            independent_delta = 0
            support_delta = 1
        updates.append(VocabularyTermUpdate(
            term=term,
            status=status,
            evidence=_ids(term_events),
            support_event_count_delta=support_delta,
            independent_use_count_delta=independent_delta,
        ))
    return updates


def _confirmed_misconceptions(combined: EvidenceCollection) -> list[ConfirmedMisconception]:
    out: list[ConfirmedMisconception] = []
    seen: set[str] = set()
    allowed_methods = {"confirm_probe", "repeated_error_pattern", "student_explanation", "rule_based_match"}
    for event in combined.evidence_events:
        meta = event.metadata or {}
        mid = str(meta.get("misconception_id") or "").strip()
        if not mid or mid in seen:
            continue
        # Require explicit confirmation metadata; a generic negative concept
        # event is never enough.
        confirmed = bool(meta.get("misconception_confirmed") is True)
        method = str(meta.get("confirmation_method") or "rule_based_match")
        if not confirmed or method not in allowed_methods:
            continue
        seen.add(mid)
        out.append(ConfirmedMisconception(
            misconception_id=mid,
            description=str(meta.get("misconception_description") or mid),
            confirming_evidence=[event.evidence_id],
            confirmation_method=method,
        ))
    return out


def _mastery_gate(
    followup: EvidenceCollection,
    probe: ProbeRecord,
    *,
    id_map: dict[str, str],
    confirmed: list[ConfirmedMisconception],
) -> MasteryEvidenceGate:
    if _has_validator_conflict(followup):
        return MasteryEvidenceGate(
            eligible_for_mastery_engine=False,
            effect="none",
            evidence_ids=[],
            reason="Validator conflict must be resolved before this response can affect mastery.",
        )

    correct, strength, raw_ids = _latest_math_result(followup)
    ids = _remap_ids(raw_ids, id_map)

    if confirmed:
        return MasteryEvidenceGate(
            eligible_for_mastery_engine=True,
            effect="blocks_secure_pending_resolution",
            evidence_ids=_dedupe(ids + sum((m.confirming_evidence for m in confirmed), [])),
            reason="A named misconception has explicit confirming evidence; the rule engine may use it to block secure mastery according to the module policy.",
        )

    if correct is True and strength == "independent":
        return MasteryEvidenceGate(
            eligible_for_mastery_engine=True,
            effect="primary_evidence",
            evidence_ids=ids,
            reason="The student produced independently validated mathematics without language/visual/math support on this attempt.",
        )

    if correct is True and strength == "supported":
        return MasteryEvidenceGate(
            eligible_for_mastery_engine=True,
            effect="support_only",
            evidence_ids=ids,
            reason="The student produced correct mathematics with recorded support; this may be secondary evidence but must not independently establish mastery.",
        )

    if correct is False and probe.probe_type in {"orientation_check", "intermediate_step", "ask_explanation", "counterexample", "retry_without_support"}:
        return MasteryEvidenceGate(
            eligible_for_mastery_engine=True,
            effect="blocks_secure_pending_resolution",
            evidence_ids=ids,
            reason="A targeted diagnostic check remained unsuccessful; this may block secure mastery pending more evidence but does not assign a mastery score itself.",
        )

    return MasteryEvidenceGate(
        eligible_for_mastery_engine=False,
        effect="none",
        evidence_ids=ids,
        reason="This episode did not produce evidence strong/specific enough to send to the mastery rule engine.",
    )


def _next_action(
    updated: DifficultyHypothesis,
    followup: EvidenceCollection,
    probe: ProbeRecord,
    confirmed: list[ConfirmedMisconception],
) -> str:
    if _has_validator_conflict(followup):
        return "resolve_validator_conflict_internally"
    if confirmed:
        return "target_confirmed_misconception"
    correct, strength, _ = _latest_math_result(followup)
    active = [h for h in updated.hypotheses if h.status in {"active", "possible", "supported"} and h.type not in {"accidental_error"}]
    if correct is True and strength == "independent":
        return "continue_to_next_approved_item"
    if correct is True and strength == "supported":
        return "parallel_independent_check" if probe.remaining_probe_budget > 0 else "record_supported_success_and_continue"
    if active and probe.remaining_probe_budget > 0:
        return "select_next_probe"
    if active:
        return "provide_instructional_support_without_further_diagnostic_probe"
    return "continue_or_close_diagnostic_episode"


# ---------------------------------------------------------------------------
# Public V1.4 API
# ---------------------------------------------------------------------------


def build_diagnosis_update_v1_4(
    *,
    initial_evidence: EvidenceCollection,
    prior_hypotheses: DifficultyHypothesis,
    probe: ProbeRecord,
    followup_evidence: EvidenceCollection,
    policy: DiagnosisUpdatePolicyV1_4 = DEFAULT_POLICY,
) -> DiagnosisUpdateResultV1_4:
    combined, id_map = merge_episode_evidence_v1_4(initial_evidence, followup_evidence)
    updated_h = update_hypotheses_v1_4(
        prior_hypotheses,
        probe,
        followup_evidence,
        followup_id_map=id_map,
        policy=policy,
    )
    dimensions = _build_dimensions(
        combined,
        followup_evidence,
        probe,
        id_map=id_map,
        policy=policy,
    )
    confirmed = _confirmed_misconceptions(combined)
    rejected = [h.hypothesis_id for h in updated_h.hypotheses if h.status == "rejected"]
    uncertainty = [
        h.hypothesis_id for h in updated_h.hypotheses
        if h.status in {"possible", "active", "weakened"}
    ]
    update = DiagnosisUpdate(
        dimensions=dimensions,
        vocabulary_updates=_vocabulary_updates(combined, followup_evidence, probe, policy=policy),
        confirmed_misconceptions=confirmed,
        rejected_hypotheses=rejected,
        remaining_uncertainty=uncertainty,
        mastery_evidence_gate=_mastery_gate(followup_evidence, probe, id_map=id_map, confirmed=confirmed),
        next_tutor_action=_next_action(updated_h, followup_evidence, probe, confirmed),
        next_support_level=max(0, int(probe.probe_index)),
    )
    return DiagnosisUpdateResultV1_4(
        combined_evidence=combined,
        updated_hypotheses=updated_h,
        diagnosis_update=update,
        followup_evidence_id_map=id_map,
    )


def apply_and_attach_v1_4(
    diagnosis: AdaptiveDiagnosisV1,
    followup_evidence: EvidenceCollection,
    *,
    policy: DiagnosisUpdatePolicyV1_4 = DEFAULT_POLICY,
) -> AdaptiveDiagnosisV1:
    """
    Finish one diagnostic episode.

    The diagnosis object is updated to contain combined episode evidence,
    revised Layer-2 hypothesis statuses, and Layer-4 DiagnosisUpdate. Layer-3
    retains the probe that generated the follow-up evidence.
    """
    result = build_diagnosis_update_v1_4(
        initial_evidence=diagnosis.evidence_collection,
        prior_hypotheses=diagnosis.difficulty_hypothesis,
        probe=diagnosis.probe_selection,
        followup_evidence=followup_evidence,
        policy=policy,
    )
    diagnosis.evidence_collection = result.combined_evidence
    diagnosis.difficulty_hypothesis = result.updated_hypotheses
    diagnosis.diagnosis_update = result.diagnosis_update
    return diagnosis


def build_student_state_patch_v1_4(diagnosis: AdaptiveDiagnosisV1) -> dict[str, Any]:
    """
    Return a condensed patch suitable for later student-memory integration.

    This function does not write to Supabase and does not assign mastery. It is
    intentionally small so the persistent state stays simpler than the rich
    turn-level diagnostic log.
    """
    dims = diagnosis.diagnosis_update.dimensions
    micro = str(diagnosis.context.micro_skill_id or "unknown")

    def dim_status(name: str, default: str = "unclear") -> str:
        item = dims.get(name)
        return str(item.status) if item else default

    vocab: dict[str, Any] = {}
    for item in diagnosis.diagnosis_update.vocabulary_updates:
        vocab[item.term] = {
            "status": item.status,
            "support_event_count_delta": item.support_event_count_delta,
            "independent_use_count_delta": item.independent_use_count_delta,
        }

    language = dims.get("language_access")
    reps = dims.get("representation_access")
    return {
        "schema_version": V1_4_VERSION,
        "micro_skills": {
            micro: {
                "concept_status": dim_status("concept_understanding"),
                "procedural_status": dim_status("procedural_accuracy"),
                "transfer_status": dim_status("transfer", "untested"),
                "unit_orientation_status": dim_status("unit_orientation"),
                "last_confidence": (
                    dims.get("concept_understanding").confidence
                    if dims.get("concept_understanding") else 0.0
                ),
            }
        },
        "vocabulary": vocab,
        "language_access": {
            "status": language.status if language else "unclear",
            "successful_languages": list(language.successful_languages) if language else [],
        },
        "representation_evidence": {
            "status": reps.status if reps else "untested",
            "successful_representations": list(reps.successful_representations) if reps else [],
        },
        "mastery_evidence_gate": {
            "eligible_for_mastery_engine": diagnosis.diagnosis_update.mastery_evidence_gate.eligible_for_mastery_engine,
            "effect": diagnosis.diagnosis_update.mastery_evidence_gate.effect,
            "evidence_ids": list(diagnosis.diagnosis_update.mastery_evidence_gate.evidence_ids),
        },
    }


__all__ = [
    "V1_4_VERSION",
    "DiagnosisUpdatePolicyV1_4",
    "DEFAULT_POLICY",
    "DiagnosisUpdateResultV1_4",
    "merge_episode_evidence_v1_4",
    "update_hypotheses_v1_4",
    "build_diagnosis_update_v1_4",
    "apply_and_attach_v1_4",
    "build_student_state_patch_v1_4",
]
