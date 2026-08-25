from __future__ import annotations

"""
MathBridge Adaptive Diagnosis Schema V1

Data shape:
    evidence collection
      -> difficulty hypothesis
      -> probe selection
      -> diagnosis update

This module defines data structures only. It does not judge correctness,
choose probes, confirm misconceptions, or update mastery.

Rollout compatibility:
    current_signals["adaptive_diagnosis"] = AdaptiveDiagnosisV1(...).to_dict()

Existing keys such as concept, misconception, hints_used, engagement,
next_support, evidence, and skill_diagnosis can remain unchanged.
"""

from dataclasses import asdict, dataclass, field
import json
from typing import Any, Literal

SCHEMA_VERSION = "1.1"

InterfaceLanguage = Literal["en", "es", "zh", "en_es", "en_zh"]
LanguageCode = Literal["en", "es", "zh", "mixed", "unknown"]

EvidenceDimension = Literal[
    "concept", "vocabulary", "language", "task_interpretation",
    "representation", "procedure", "arithmetic", "unit_orientation",
    "transfer", "answer_format", "prerequisite",
]
EvidenceResult = Literal["positive", "negative", "mixed", "unknown"]
EvidenceStrength = Literal["independent", "supported", "direct", "indirect", "weak"]
EvidenceModality = Literal[
    "text", "speech", "visual", "table", "number_line",
    "diagram", "worked_step", "mixed",
]

HypothesisType = Literal[
    "vocabulary_access", "language_access", "task_interpretation",
    "representation_access", "concept_misconception", "procedural_gap",
    "arithmetic_error", "unit_orientation", "transfer_gap",
    "answer_format_or_semantic_parse", "validator_conflict",
    "accidental_error", "insufficient_evidence", "prerequisite_gap",
]
HypothesisStatus = Literal[
    "possible", "active", "supported", "weakened", "rejected", "confirmed"
]

ProbeType = Literal[
    "rephrase", "term_clarification", "language_switch", "bilingual_support",
    "visual_support", "representation_switch", "intermediate_step",
    "ask_explanation", "example", "counterexample", "orientation_check",
    "unit_check", "retry_without_support", "prerequisite_check",
]
RepresentationType = Literal[
    "ratio_table", "double_number_line", "fraction_bar", "number_line",
    "fraction_number_line", "tape_diagram", "area_model",
    "counted_objects", "proportional_graph",
    "array_equal_groups", "coordinate_plane",
    "place_value_chart", "geometric_figure", "none",
]

VocabularyStatus = Literal[
    "no_support_observed", "support_needed",
    "repeated_support_needed", "uses_term_independently",
]
MasteryEvidenceEffect = Literal[
    "none", "support_only", "primary_evidence",
    "blocks_secure_pending_resolution",
]

PrerequisiteStatus = Literal[
    "not_checked", "possible", "probe_passed", "support_needed",
    "remediating", "independent_check_needed", "cleared",
]


def clamp_confidence(value: float | int | None) -> float:
    if value is None:
        return 0.0
    try:
        return round(max(0.0, min(1.0, float(value))), 4)
    except (TypeError, ValueError):
        return 0.0


@dataclass
class DiagnosticContext:
    student_id: str
    session_id: str
    turn_id: str
    task_id: str | None = None
    source_task_id: str | None = None
    problem_id: str | None = None
    micro_skill_id: str | None = None
    teks: list[str] = field(default_factory=list)
    topic: str = "proportional_reasoning"

    interface_language: InterfaceLanguage = "en"
    response_languages: list[LanguageCode] = field(default_factory=list)

    support_level_before: int = 0
    probe_count_for_task: int = 0
    max_probe_budget: int = 3

    def __post_init__(self) -> None:
        self.support_level_before = max(0, int(self.support_level_before))
        self.probe_count_for_task = max(0, int(self.probe_count_for_task))
        self.max_probe_budget = max(1, int(self.max_probe_budget))


# Layer 1 --------------------------------------------------------------------

@dataclass
class StudentResponseRecord:
    raw_text: str = ""
    detected_languages: list[LanguageCode] = field(default_factory=list)
    semantic_answer: Any = None
    answer_status: Literal[
        "correct", "incorrect", "partial", "unresolved", "not_an_answer"
    ] = "unresolved"
    reasoning_steps: list[str] = field(default_factory=list)
    academic_terms_used: list[str] = field(default_factory=list)
    units_found: list[str] = field(default_factory=list)
    orientation_found: str | None = None


@dataclass
class AnswerEvaluation:
    math_correct: bool | None = None
    semantic_match: bool | None = None
    deterministic_validator: dict[str, Any] | None = None
    llm_validator: dict[str, Any] | None = None
    validator_agreement: Literal[
        "agree", "conflict", "single_source", "insufficient_evidence"
    ] = "insufficient_evidence"
    validator_confidence: float = 0.0

    def __post_init__(self) -> None:
        self.validator_confidence = clamp_confidence(self.validator_confidence)


@dataclass
class EvidenceRecord:
    evidence_id: str
    source: str
    dimension: EvidenceDimension
    target: str
    result: EvidenceResult = "unknown"
    strength: EvidenceStrength = "weak"
    modality: EvidenceModality = "text"
    language: LanguageCode = "unknown"
    observation: str = ""
    confidence: float = 0.0

    problem_id: str | None = None
    probe_id: str | None = None
    visual_id: str | None = None
    vocabulary_term: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.confidence = clamp_confidence(self.confidence)


@dataclass
class EvidenceCollection:
    student_response: StudentResponseRecord = field(default_factory=StudentResponseRecord)
    answer_evaluation: AnswerEvaluation = field(default_factory=AnswerEvaluation)
    evidence_events: list[EvidenceRecord] = field(default_factory=list)

    def add(self, event: EvidenceRecord) -> None:
        self.evidence_events.append(event)


# Layer 2 --------------------------------------------------------------------

@dataclass
class HypothesisRecord:
    hypothesis_id: str
    type: HypothesisType
    target: str
    confidence: float = 0.0
    status: HypothesisStatus = "possible"
    supporting_evidence: list[str] = field(default_factory=list)
    contradicting_evidence: list[str] = field(default_factory=list)
    reason: str = ""
    requires_confirmation: bool = True

    def __post_init__(self) -> None:
        self.confidence = clamp_confidence(self.confidence)


@dataclass
class DifficultyHypothesis:
    hypotheses: list[HypothesisRecord] = field(default_factory=list)
    leading_hypothesis_id: str | None = None
    overall_confidence: float = 0.0

    def __post_init__(self) -> None:
        self.overall_confidence = clamp_confidence(self.overall_confidence)


# Layer 3 --------------------------------------------------------------------

@dataclass
class ProbeFallback:
    probe_type: ProbeType
    language: InterfaceLanguage | LanguageCode = "en"
    representation_type: RepresentationType = "none"
    strategy_key: str | None = None


@dataclass
class ProbeRecord:
    probe_needed: bool = False
    probe_id: str | None = None
    probe_type: ProbeType | None = None
    target_hypotheses: list[str] = field(default_factory=list)
    target_dimension: EvidenceDimension | None = None

    language: InterfaceLanguage | LanguageCode = "en"
    representation_type: RepresentationType = "none"
    strategy_key: str | None = None
    strategy_params: dict[str, Any] = field(default_factory=dict)

    math_demand_preserved: bool = True
    reveals_final_answer: bool = False

    selection_reason: str = ""
    expected_evidence_dimension: EvidenceDimension | None = None
    expected_student_action: str = ""
    fallback_options: list[ProbeFallback] = field(default_factory=list)

    probe_index: int = 0
    remaining_probe_budget: int = 3

    def __post_init__(self) -> None:
        self.probe_index = max(0, int(self.probe_index))
        self.remaining_probe_budget = max(0, int(self.remaining_probe_budget))


# Layer 4 --------------------------------------------------------------------

@dataclass
class DimensionAssessment:
    status: str = "unclear"
    confidence: float = 0.0
    evidence: list[str] = field(default_factory=list)
    successful_languages: list[LanguageCode] = field(default_factory=list)
    successful_representations: list[RepresentationType] = field(default_factory=list)
    note: str = ""

    def __post_init__(self) -> None:
        self.confidence = clamp_confidence(self.confidence)


@dataclass
class VocabularyTermUpdate:
    term: str
    status: VocabularyStatus = "no_support_observed"
    evidence: list[str] = field(default_factory=list)
    support_event_count_delta: int = 0
    independent_use_count_delta: int = 0


@dataclass
class ConfirmedMisconception:
    misconception_id: str
    description: str
    confirming_evidence: list[str] = field(default_factory=list)
    confirmation_method: Literal[
        "confirm_probe", "repeated_error_pattern",
        "student_explanation", "rule_based_match"
    ] = "confirm_probe"


@dataclass
class MasteryEvidenceGate:
    """
    Does not assign mastery.
    It only tells a separate rule engine whether this turn generated
    evidence that is allowed to affect mastery.
    """
    eligible_for_mastery_engine: bool = False
    effect: MasteryEvidenceEffect = "none"
    evidence_ids: list[str] = field(default_factory=list)
    reason: str = ""


@dataclass
class PrerequisiteDiagnosisUpdate:
    """Structured prerequisite state; does not choose or confirm a gap."""
    prerequisite_micro_skill_id: str | None = None
    prerequisite_id: str | None = None
    status: PrerequisiteStatus = "not_checked"
    probe_id: str | None = None
    evidence: list[str] = field(default_factory=list)
    remediation_micro_skill_id: str | None = None
    fallback_prerequisite_micro_skill_id: str | None = None
    return_target_micro_skill_id: str | None = None
    note: str = ""


@dataclass
class DiagnosisUpdate:
    # Recommended V1 keys:
    # concept_understanding, vocabulary_understanding, language_access,
    # representation_access, procedural_accuracy, arithmetic_accuracy,
    # task_interpretation, transfer
    dimensions: dict[str, DimensionAssessment] = field(default_factory=dict)

    vocabulary_updates: list[VocabularyTermUpdate] = field(default_factory=list)
    confirmed_misconceptions: list[ConfirmedMisconception] = field(default_factory=list)
    rejected_hypotheses: list[str] = field(default_factory=list)
    remaining_uncertainty: list[str] = field(default_factory=list)

    prerequisite_update: PrerequisiteDiagnosisUpdate = field(
        default_factory=PrerequisiteDiagnosisUpdate
    )

    mastery_evidence_gate: MasteryEvidenceGate = field(default_factory=MasteryEvidenceGate)

    next_tutor_action: str | None = None
    next_support_level: int | None = None


@dataclass
class AdaptiveDiagnosisV1:
    context: DiagnosticContext
    evidence_collection: EvidenceCollection = field(default_factory=EvidenceCollection)
    difficulty_hypothesis: DifficultyHypothesis = field(default_factory=DifficultyHypothesis)
    probe_selection: ProbeRecord = field(default_factory=ProbeRecord)
    diagnosis_update: DiagnosisUpdate = field(default_factory=DiagnosisUpdate)
    schema_version: str = SCHEMA_VERSION

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self, *, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)


def attach_to_signals(
    signals: dict[str, Any] | None,
    diagnosis: AdaptiveDiagnosisV1,
) -> dict[str, Any]:
    """Nest V1 under signals without removing any current signal keys."""
    merged = dict(signals or {})
    merged["adaptive_diagnosis"] = diagnosis.to_dict()
    return merged


def empty_v1(
    *,
    student_id: str,
    session_id: str,
    turn_id: str,
    task_id: str | None = None,
    source_task_id: str | None = None,
    problem_id: str | None = None,
    micro_skill_id: str | None = None,
    teks: list[str] | None = None,
    interface_language: InterfaceLanguage = "en",
    response_languages: list[LanguageCode] | None = None,
    support_level_before: int = 0,
    probe_count_for_task: int = 0,
    max_probe_budget: int = 3,
) -> AdaptiveDiagnosisV1:
    return AdaptiveDiagnosisV1(
        context=DiagnosticContext(
            student_id=student_id,
            session_id=session_id,
            turn_id=turn_id,
            task_id=task_id,
            source_task_id=source_task_id,
            problem_id=problem_id,
            micro_skill_id=micro_skill_id,
            teks=list(teks or []),
            interface_language=interface_language,
            response_languages=list(response_languages or []),
            support_level_before=support_level_before,
            probe_count_for_task=probe_count_for_task,
            max_probe_budget=max_probe_budget,
        )
    )


__all__ = [
    "SCHEMA_VERSION", "AdaptiveDiagnosisV1", "DiagnosticContext",
    "StudentResponseRecord", "AnswerEvaluation", "EvidenceRecord",
    "EvidenceCollection", "HypothesisRecord", "DifficultyHypothesis",
    "ProbeFallback", "ProbeRecord", "DimensionAssessment",
    "VocabularyTermUpdate", "ConfirmedMisconception", "MasteryEvidenceGate",
    "PrerequisiteDiagnosisUpdate", "PrerequisiteStatus",
    "DiagnosisUpdate", "attach_to_signals", "empty_v1",
]
