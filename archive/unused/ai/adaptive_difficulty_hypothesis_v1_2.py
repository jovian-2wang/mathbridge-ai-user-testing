from __future__ import annotations

"""
MathBridge Adaptive Diagnosis — V1.2 Difficulty Hypothesis

Layer implemented here:
    Difficulty Hypothesis only.

Input:
    V1.1 EvidenceCollection

Output:
    V1 DifficultyHypothesis

This module does NOT:
- collect new evidence,
- select a probe,
- confirm a misconception,
- change mastery,
- call an LLM.

V1.2 design rules
-----------------
1. A hypothesis is a candidate explanation, never a diagnosis.
2. One ordinary wrong answer is not enough to declare a concept misconception.
3. Specific evidence (validator conflict, vocabulary request, language request,
   unit orientation, procedure/arithmetic evidence) outranks generic wrongness.
4. Positive supported evidence can weaken an alternative hypothesis without
   proving that the student has no difficulty elsewhere.
5. Validator conflict suppresses concept-error inference until the response is
   resolved.
6. All hypotheses produced here require later confirmation before they may be
   persisted as a confirmed misconception.
"""

from dataclasses import dataclass
from typing import Iterable

try:
    from ai.adaptive_diagnosis_schema_v1 import (
        AdaptiveDiagnosisV1,
        DifficultyHypothesis,
        EvidenceCollection,
        EvidenceRecord,
        HypothesisRecord,
        clamp_confidence,
    )
except ImportError:  # local/test fallback
    from ai.adaptive_diagnosis_schema_v1 import (
        AdaptiveDiagnosisV1,
        DifficultyHypothesis,
        EvidenceCollection,
        EvidenceRecord,
        HypothesisRecord,
        clamp_confidence,
    )

V1_2_VERSION = "1.2"


@dataclass(frozen=True)
class HypothesisPolicyV1_2:
    """Tunable confidence weights; changing these does not change the schema."""

    validator_conflict: float = 0.99
    explicit_vocabulary_gap: float = 0.92
    explicit_language_gap: float = 0.92
    unit_orientation_negative: float = 0.88
    task_interpretation_negative: float = 0.82
    procedure_negative: float = 0.82
    arithmetic_negative: float = 0.82
    transfer_negative: float = 0.80
    semantic_parse_negative: float = 0.76
    representation_negative: float = 0.72

    # Support succeeding is informative, but it does not by itself prove a
    # causal language/representation difficulty.
    language_support_success: float = 0.72
    representation_support_success: float = 0.58

    # One generic incorrect response remains ambiguous.
    generic_wrong_insufficient: float = 0.74
    generic_wrong_concept: float = 0.36
    generic_wrong_procedure: float = 0.30
    generic_wrong_arithmetic: float = 0.24
    generic_wrong_task_interpretation: float = 0.22
    generic_wrong_accidental: float = 0.16

    # If an error persists after recorded access support, concept/procedure
    # hypotheses become more plausible, but still require confirmation.
    wrong_after_support_concept: float = 0.58
    wrong_after_support_procedure: float = 0.48
    wrong_after_support_arithmetic: float = 0.30
    wrong_after_support_insufficient: float = 0.46

    # A correct supported response weakens a concept-misconception hypothesis.
    concept_weakened_after_supported_success: float = 0.08


DEFAULT_POLICY = HypothesisPolicyV1_2()


class _HypothesisIds:
    def __init__(self) -> None:
        self.counter = 0

    def next(self) -> str:
        self.counter += 1
        return f"H{self.counter:03d}"


class _Candidates:
    """Collect, merge and trace hypothesis candidates before assigning IDs."""

    def __init__(self) -> None:
        self._items: dict[tuple[str, str], dict] = {}
        self._order: list[tuple[str, str]] = []

    def add(
        self,
        *,
        type: str,
        target: str,
        confidence: float,
        status: str = "possible",
        supporting: Iterable[str] = (),
        contradicting: Iterable[str] = (),
        reason: str,
        requires_confirmation: bool = True,
    ) -> None:
        key = (type, target)
        confidence = clamp_confidence(confidence)
        if key not in self._items:
            self._order.append(key)
            self._items[key] = {
                "type": type,
                "target": target,
                "confidence": confidence,
                "status": status,
                "supporting": [],
                "contradicting": [],
                "reasons": [],
                "requires_confirmation": requires_confirmation,
            }
        item = self._items[key]
        item["confidence"] = max(item["confidence"], confidence)
        # Keep the more informative state when a later rule contributes.
        rank = {
            "rejected": 0,
            "weakened": 1,
            "possible": 2,
            "active": 3,
            "supported": 4,
            "confirmed": 5,
        }
        if rank.get(status, 2) > rank.get(item["status"], 2):
            item["status"] = status
        item["supporting"].extend(str(x) for x in supporting if x)
        item["contradicting"].extend(str(x) for x in contradicting if x)
        if reason and reason not in item["reasons"]:
            item["reasons"].append(reason)
        item["requires_confirmation"] = (
            item["requires_confirmation"] or requires_confirmation
        )

    def weaken(
        self,
        *,
        type: str,
        target: str,
        confidence: float,
        contradicting: Iterable[str],
        reason: str,
    ) -> None:
        key = (type, target)
        if key in self._items:
            item = self._items[key]
            item["confidence"] = min(item["confidence"], clamp_confidence(confidence))
            item["status"] = "weakened"
            item["contradicting"].extend(str(x) for x in contradicting if x)
            if reason and reason not in item["reasons"]:
                item["reasons"].append(reason)
        else:
            self.add(
                type=type,
                target=target,
                confidence=confidence,
                status="weakened",
                contradicting=contradicting,
                reason=reason,
            )

    def records(self) -> list[HypothesisRecord]:
        ids = _HypothesisIds()
        records: list[HypothesisRecord] = []
        for key in self._order:
            item = self._items[key]
            records.append(HypothesisRecord(
                hypothesis_id=ids.next(),
                type=item["type"],
                target=item["target"],
                confidence=item["confidence"],
                status=item["status"],
                supporting_evidence=_dedupe(item["supporting"]),
                contradicting_evidence=_dedupe(item["contradicting"]),
                reason=" ".join(item["reasons"]),
                requires_confirmation=item["requires_confirmation"],
            ))
        return records


def _dedupe(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        value = str(item).strip()
        if not value or value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out


def _events(
    collection: EvidenceCollection,
    *,
    dimension: str | None = None,
    result: str | None = None,
    source: str | None = None,
) -> list[EvidenceRecord]:
    out: list[EvidenceRecord] = []
    for event in collection.evidence_events:
        if dimension is not None and event.dimension != dimension:
            continue
        if result is not None and event.result != result:
            continue
        if source is not None and event.source != source:
            continue
        out.append(event)
    return out


def _ids(events: Iterable[EvidenceRecord]) -> list[str]:
    return [e.evidence_id for e in events]


def _math_target(collection: EvidenceCollection) -> str:
    concept_events = _events(collection, dimension="concept")
    if concept_events:
        return concept_events[0].target
    orientation = _events(collection, dimension="unit_orientation")
    if orientation:
        return orientation[0].target
    return "current_math_task"


def _has_validator_conflict(collection: EvidenceCollection) -> bool:
    return (
        collection.answer_evaluation.validator_agreement == "conflict"
        or bool(_events(collection, source="validator_conflict"))
    )


def _has_access_support(collection: EvidenceCollection) -> bool:
    return any(
        e.strength == "supported"
        and e.dimension in {"language", "representation", "concept"}
        for e in collection.evidence_events
    )


def _add_specific_evidence_hypotheses(
    c: _Candidates,
    collection: EvidenceCollection,
    policy: HypothesisPolicyV1_2,
) -> None:
    target_math = _math_target(collection)

    # Validator disagreement is an issue with system interpretation, not a
    # student concept inference.
    conflicts = _events(collection, source="validator_conflict")
    if conflicts or collection.answer_evaluation.validator_agreement == "conflict":
        c.add(
            type="validator_conflict",
            target=target_math,
            confidence=policy.validator_conflict,
            status="active",
            supporting=_ids(conflicts),
            reason=(
                "Available validators disagree, so the student's mathematical "
                "understanding should remain unresolved until the response is rechecked."
            ),
        )
        c.add(
            type="answer_format_or_semantic_parse",
            target=target_math,
            confidence=0.72,
            status="possible",
            supporting=_ids(conflicts),
            reason=(
                "A validator conflict may reflect answer formatting or semantic parsing "
                "rather than a mathematical error."
            ),
        )
        return

    vocab_negative = _events(collection, dimension="vocabulary", result="negative")
    vocab_targets = [e.target.strip() for e in vocab_negative if e.target.strip()]
    for e in vocab_negative:
        # V1.1 deliberately records visible registered terms.  When a student
        # asks about a compound term such as "unit rate", that can also surface
        # nested registry terms ("unit", "rate").  Prefer the longest explicit
        # phrase and keep nested terms as weakened alternatives instead of
        # pretending the student separately asked about all three.
        nested_in_longer = any(
            e.target.strip().casefold() != other.casefold()
            and e.target.strip().casefold() in other.casefold()
            for other in vocab_targets
        )
        c.add(
            type="vocabulary_access",
            target=e.target,
            confidence=(
                0.34
                if nested_in_longer
                else max(policy.explicit_vocabulary_gap, e.confidence * 0.95)
            ),
            status="weakened" if nested_in_longer else "active",
            supporting=[e.evidence_id],
            reason=(
                f"The student directly showed difficulty accessing the academic term "
                f"'{e.target}'."
                if not nested_in_longer
                else f"'{e.target}' appears inside a more specific academic phrase in the "
                     "same student statement, so it remains a secondary vocabulary candidate."
            ),
        )

    for e in _events(collection, dimension="language", result="negative"):
        explicit_request = e.source == "student_explicit_request" or e.strength == "direct"
        c.add(
            type="language_access",
            target=e.target,
            confidence=(
                max(policy.explicit_language_gap, e.confidence * 0.95)
                if explicit_request
                else 0.42
            ),
            status="active" if explicit_request else "possible",
            supporting=[e.evidence_id],
            reason=(
                "The student directly requested a different language or translation for "
                "access to the current task."
                if explicit_request
                else "The student remained incorrect after recorded language support. "
                     "Language access therefore remains possible, but the failed support "
                     "does not establish language as the cause."
            ),
        )

    # Correctness after language support is evidence that language access may
    # be materially affecting performance. It weakens a pure concept-only story.
    language_success = [
        e for e in _events(collection, dimension="language", result="positive")
        if e.strength == "supported"
    ]
    if language_success:
        langs = ", ".join(sorted({e.language for e in language_success}))
        c.add(
            type="language_access",
            target="task_language_access",
            confidence=policy.language_support_success,
            status="supported",
            supporting=_ids(language_success),
            reason=(
                f"The student produced correct mathematics after recorded language support"
                f" ({langs or 'supported language'}), making language access a plausible "
                "contributor to the earlier difficulty."
            ),
        )

    # Visual/representation evidence is interpreted conservatively: success
    # with support suggests the representation may improve access, but does not
    # prove the original difficulty was visual/representational.
    for e in _events(collection, dimension="representation"):
        if e.result == "negative":
            c.add(
                type="representation_access",
                target=e.target,
                confidence=max(policy.representation_negative, e.confidence * 0.8),
                status="active",
                supporting=[e.evidence_id],
                reason=(
                    f"The student remained unsuccessful while using the recorded "
                    f"representation '{e.target}', so representation access remains a "
                    "candidate difficulty."
                ),
            )
        elif e.result == "positive" and e.strength == "supported":
            c.add(
                type="representation_access",
                target=e.target,
                confidence=policy.representation_support_success,
                status="possible",
                supporting=[e.evidence_id],
                reason=(
                    f"The student succeeded with the recorded representation '{e.target}'. "
                    "This suggests that representation may be an effective access path, "
                    "but the cause of the original difficulty is not yet established."
                ),
            )

    mappings = [
        ("unit_orientation", "unit_orientation", policy.unit_orientation_negative),
        ("task_interpretation", "task_interpretation", policy.task_interpretation_negative),
        ("procedure", "procedural_gap", policy.procedure_negative),
        ("arithmetic", "arithmetic_error", policy.arithmetic_negative),
        ("transfer", "transfer_gap", policy.transfer_negative),
    ]
    for dimension, hypothesis_type, base_conf in mappings:
        for e in _events(collection, dimension=dimension, result="negative"):
            c.add(
                type=hypothesis_type,
                target=e.target,
                confidence=max(base_conf, e.confidence * 0.9),
                status="active",
                supporting=[e.evidence_id],
                reason=(
                    f"Observed negative evidence in the '{dimension}' dimension makes "
                    f"{hypothesis_type.replace('_', ' ')} a specific candidate explanation."
                ),
            )

    # Semantic mismatch is treated as a parsing/interpretation possibility,
    # not automatically as a concept failure.
    semantic_negative = _events(collection, source="semantic_validation")
    semantic_negative = [e for e in semantic_negative if e.result == "negative"]
    if semantic_negative:
        c.add(
            type="answer_format_or_semantic_parse",
            target=target_math,
            confidence=policy.semantic_parse_negative,
            status="active",
            supporting=_ids(semantic_negative),
            reason=(
                "The semantic validator did not recognize the student's response, so "
                "answer expression or parsing remains a plausible source of difficulty."
            ),
        )


def _add_generic_wrong_hypotheses(
    c: _Candidates,
    collection: EvidenceCollection,
    policy: HypothesisPolicyV1_2,
) -> None:
    if _has_validator_conflict(collection):
        return

    negative_concept = _events(collection, dimension="concept", result="negative")
    if not negative_concept:
        return

    target = negative_concept[0].target or _math_target(collection)
    evidence_ids = _ids(negative_concept)
    supported_error = any(e.strength == "supported" for e in negative_concept)
    access_support = _has_access_support(collection)

    # If a more specific orientation/procedure/arithmetic/task interpretation
    # event already exists, generic concept confidence stays conservative.
    specific_negative = any(
        _events(collection, dimension=d, result="negative")
        for d in (
            "unit_orientation", "task_interpretation", "procedure",
            "arithmetic", "transfer",
        )
    )

    if supported_error or access_support:
        concept_conf = policy.wrong_after_support_concept
        procedure_conf = policy.wrong_after_support_procedure
        arithmetic_conf = policy.wrong_after_support_arithmetic
        insufficient_conf = policy.wrong_after_support_insufficient
        reason_suffix = (
            "The error persisted despite recorded support, increasing concern about "
            "mathematical reasoning while still leaving multiple causes possible."
        )
    else:
        concept_conf = policy.generic_wrong_concept
        procedure_conf = policy.generic_wrong_procedure
        arithmetic_conf = policy.generic_wrong_arithmetic
        insufficient_conf = policy.generic_wrong_insufficient
        reason_suffix = (
            "A single wrong response is compatible with several causes and is not enough "
            "to identify a misconception."
        )

    if specific_negative:
        concept_conf *= 0.82
        insufficient_conf *= 0.9

    c.add(
        type="insufficient_evidence",
        target=target,
        confidence=insufficient_conf,
        status="active" if not specific_negative else "possible",
        supporting=evidence_ids,
        reason=reason_suffix,
    )
    c.add(
        type="concept_misconception",
        target=target,
        confidence=concept_conf,
        status="possible",
        supporting=evidence_ids,
        reason=(
            "A mathematical misconception is one possible explanation for the incorrect "
            "response, but V1.2 does not confirm it from this evidence alone."
        ),
    )
    c.add(
        type="procedural_gap",
        target=target,
        confidence=procedure_conf,
        status="possible",
        supporting=evidence_ids,
        reason=(
            "The student may understand the relationship but be missing or misapplying a "
            "procedure; no procedure-specific evidence has confirmed this yet."
        ),
    )
    c.add(
        type="arithmetic_error",
        target=target,
        confidence=arithmetic_conf,
        status="possible",
        supporting=evidence_ids,
        reason=(
            "A calculation error remains possible when the final response is wrong and "
            "intermediate work has not isolated the source."
        ),
    )
    c.add(
        type="task_interpretation",
        target=target,
        confidence=policy.generic_wrong_task_interpretation,
        status="possible",
        supporting=evidence_ids,
        reason=(
            "The student may have interpreted the requested quantities or comparison "
            "differently; the current evidence does not rule this out."
        ),
    )
    c.add(
        type="accidental_error",
        target=target,
        confidence=policy.generic_wrong_accidental,
        status="possible",
        supporting=evidence_ids,
        reason=(
            "A one-off slip remains possible until the pattern is repeated or a follow-up "
            "probe distinguishes it from a stable difficulty."
        ),
    )


def _apply_positive_evidence_weakening(
    c: _Candidates,
    collection: EvidenceCollection,
    policy: HypothesisPolicyV1_2,
) -> None:
    target = _math_target(collection)
    positive_concept = _events(collection, dimension="concept", result="positive")
    if not positive_concept:
        return

    supported = [e for e in positive_concept if e.strength == "supported"]
    independent = [e for e in positive_concept if e.strength == "independent"]

    if independent:
        # Independent correct evidence normally means no active concept-difficulty
        # hypothesis is needed for this turn. If another rule already added one,
        # explicitly weaken it rather than deleting traceability.
        c.weaken(
            type="concept_misconception",
            target=target,
            confidence=0.03,
            contradicting=_ids(independent),
            reason=(
                "Independent correct mathematical evidence contradicts a concept-"
                "misconception explanation for this turn."
            ),
        )
    elif supported:
        c.weaken(
            type="concept_misconception",
            target=target,
            confidence=policy.concept_weakened_after_supported_success,
            contradicting=_ids(supported),
            reason=(
                "Correct mathematics after recorded support weakens a pure concept-"
                "misconception explanation; the support pathway itself should be examined."
            ),
        )


def _choose_leading(records: list[HypothesisRecord]) -> tuple[str | None, float]:
    # Rejected/weakened records are useful for traceability but should not lead.
    eligible = [r for r in records if r.status not in {"rejected", "weakened"}]
    if not eligible:
        return None, 0.0
    priority = {
        "validator_conflict": 100,
        "vocabulary_access": 90,
        "language_access": 88,
        "unit_orientation": 86,
        "task_interpretation": 82,
        "procedural_gap": 80,
        "arithmetic_error": 78,
        "transfer_gap": 76,
        "answer_format_or_semantic_parse": 74,
        "representation_access": 72,
        "insufficient_evidence": 70,
        "concept_misconception": 68,
        "accidental_error": 50,
    }
    eligible.sort(
        key=lambda r: (r.confidence, priority.get(r.type, 0)),
        reverse=True,
    )
    lead = eligible[0]
    return lead.hypothesis_id, lead.confidence


def generate_hypotheses_v1_2(
    collection: EvidenceCollection,
    *,
    policy: HypothesisPolicyV1_2 = DEFAULT_POLICY,
) -> DifficultyHypothesis:
    """Generate candidate explanations from V1.1 evidence only."""
    c = _Candidates()

    _add_specific_evidence_hypotheses(c, collection, policy)

    # Validator conflict is a hard inference boundary for this layer.
    if not _has_validator_conflict(collection):
        _add_generic_wrong_hypotheses(c, collection, policy)
        _apply_positive_evidence_weakening(c, collection, policy)

    records = c.records()

    # Avoid inventing a difficulty when the turn contains only independent
    # positive evidence. A weakened concept record created solely for
    # traceability is also unnecessary in that clean case.
    independent_positive = [
        e for e in _events(collection, dimension="concept", result="positive")
        if e.strength == "independent"
    ]
    has_negative_or_specific = any(
        e.result in {"negative", "mixed"}
        for e in collection.evidence_events
    )
    if independent_positive and not has_negative_or_specific:
        records = []

    leading_id, overall = _choose_leading(records)
    return DifficultyHypothesis(
        hypotheses=records,
        leading_hypothesis_id=leading_id,
        overall_confidence=overall,
    )


def attach_hypotheses_to_diagnosis(
    diagnosis: AdaptiveDiagnosisV1,
    hypotheses: DifficultyHypothesis,
) -> AdaptiveDiagnosisV1:
    """Update Layer 2 only; Layer 1, Layer 3 and Layer 4 remain untouched."""
    diagnosis.difficulty_hypothesis = hypotheses
    return diagnosis


def generate_and_attach_v1_2(
    diagnosis: AdaptiveDiagnosisV1,
    *,
    policy: HypothesisPolicyV1_2 = DEFAULT_POLICY,
) -> AdaptiveDiagnosisV1:
    """Read diagnosis.evidence_collection and populate Layer 2 only."""
    return attach_hypotheses_to_diagnosis(
        diagnosis,
        generate_hypotheses_v1_2(diagnosis.evidence_collection, policy=policy),
    )


__all__ = [
    "V1_2_VERSION",
    "HypothesisPolicyV1_2",
    "DEFAULT_POLICY",
    "generate_hypotheses_v1_2",
    "attach_hypotheses_to_diagnosis",
    "generate_and_attach_v1_2",
]
