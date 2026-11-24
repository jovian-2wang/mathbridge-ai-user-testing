from __future__ import annotations

"""
MathBridge Adaptive Diagnosis — V1.1 Evidence Collection

Layer implemented here:
    Evidence Collection only.

This module converts observable runtime inputs into the V1 schema without
creating difficulty hypotheses, choosing probes, confirming misconceptions,
or changing mastery.

Design rules
------------
1. Record observations before interpretation.
2. Validator disagreement never becomes negative concept evidence.
3. Vocabulary support is separate from mathematical correctness.
4. English, Spanish, Chinese, and mixed-language responses are accepted.
5. A correct response after language/visual support is recorded as supported
   evidence, not as independent evidence.
6. Merely using an academic term is not proof that the student understands it.
"""

from dataclasses import dataclass, field
import json
from pathlib import Path
import re
from typing import Any, Iterable

try:
    from ai.adaptive_diagnosis_schema_v1 import (
        AdaptiveDiagnosisV1,
        AnswerEvaluation,
        EvidenceCollection,
        EvidenceRecord,
        StudentResponseRecord,
        clamp_confidence,
    )
except ImportError:  # standalone / local test fallback
    from ai.adaptive_diagnosis_schema_v1 import (
        AdaptiveDiagnosisV1,
        AnswerEvaluation,
        EvidenceCollection,
        EvidenceRecord,
        StudentResponseRecord,
        clamp_confidence,
    )


V1_1_VERSION = "1.1"


# ---------------------------------------------------------------------------
# Runtime input bundle
# ---------------------------------------------------------------------------

@dataclass
class EvidenceInputBundle:
    """All information Layer 1 is allowed to observe for one student turn."""

    student_text: str
    current_problem_text: str = ""

    # Existing MathBridge tutor payload. Current student.py commonly exposes
    # fields such as is_answer_attempt / is_correct_answer / answer / concept.
    response_payload: dict[str, Any] = field(default_factory=dict)

    # Optional explicit validator outputs. These are intentionally generic so
    # the adapter can sit in front of source_task_validator or another checker.
    deterministic_validator: dict[str, Any] | None = None
    llm_validator: dict[str, Any] | None = None

    # Optional current approved-task/runtime metadata.
    task_context: dict[str, Any] = field(default_factory=dict)

    # If the student is responding to a diagnostic probe, pass what support
    # was actually shown. Example:
    # {"probe_id":"P002", "language":"es", "probe_type":"language_switch"}
    probe_context: dict[str, Any] | None = None

    # If a source-controlled visual/representation was shown on the turn.
    # Example: {"visual_id":"VIS_R4_001", "representation_type":"ratio_table"}
    representation_context: dict[str, Any] | None = None

    interface_language: str = "en"
    problem_id: str | None = None
    micro_skill_id: str | None = None

    # Loaded vocabulary rows from the G6M2 registry or another approved module.
    vocabulary_registry: list[dict[str, Any]] = field(default_factory=list)

    # Optional localized aliases without changing the source registry.
    # Shape: {"unit rate": {"es": ["tasa unitaria"], "zh": ["单位率"]}}
    vocabulary_alias_overrides: dict[str, dict[str, list[str]]] = field(
        default_factory=dict
    )


# ---------------------------------------------------------------------------
# Vocabulary registry helpers
# ---------------------------------------------------------------------------


def load_vocabulary_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load vocabulary rows while ignoring metadata or malformed lines."""
    rows: list[dict[str, Any]] = []
    path = Path(path)
    if not path.exists():
        return rows

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line:
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row.get("record_type") == "metadata":
            continue
        if row.get("canonical_term"):
            rows.append(row)
    return rows


def vocabulary_for_micro_skill(
    registry: Iterable[dict[str, Any]],
    micro_skill_id: str | None,
) -> list[dict[str, Any]]:
    """Keep terms relevant to the current micro-skill when that metadata exists."""
    rows = list(registry)
    if not micro_skill_id:
        return rows

    selected: list[dict[str, Any]] = []
    for row in rows:
        mapping = row.get("micro_skills") or {}
        if not mapping or micro_skill_id in mapping:
            selected.append(row)
    return selected


# ---------------------------------------------------------------------------
# Conservative language detection
# ---------------------------------------------------------------------------

_SPANISH_MARKERS = {
    "que", "qué", "como", "cómo", "por", "para", "cada", "significa",
    "entiendo", "entiendes", "tasa", "razon", "razón", "unidad", "unidades",
    "hora", "horas", "dolar", "dólar", "dolares", "dólares", "millas",
    "precio", "cuesta", "cuánto", "cuanto", "entre", "multiplicar",
}

_ENGLISH_MARKERS = {
    "what", "how", "why", "means", "mean", "understand", "ratio", "rate",
    "unit", "per", "hour", "hours", "mile", "miles", "dollar", "dollars",
    "each", "every", "multiply", "divide", "because", "answer",
}


def detect_response_languages(text: str) -> list[str]:
    """
    Lightweight deterministic language observation.

    This is deliberately not a translation or proficiency classifier. It only
    records which language signals are visibly present in the response.
    """
    text = str(text or "").strip()
    if not text:
        return []

    found: list[str] = []

    if re.search(r"[\u3400-\u4dbf\u4e00-\u9fff]", text):
        found.append("zh")

    tokens = re.findall(r"[A-Za-zÀ-ÖØ-öø-ÿ']+", text.lower())
    token_set = set(tokens)

    spanish_score = len(token_set & _SPANISH_MARKERS)
    english_score = len(token_set & _ENGLISH_MARKERS)

    # Accented Spanish characters are strong direct evidence.
    if re.search(r"[áéíóúüñ¿¡]", text.lower()) or spanish_score >= 2:
        found.append("es")

    # English is only added when there is visible English lexical evidence.
    if english_score >= 1:
        found.append("en")

    # If Latin script is present but neither lexicon fired, keep it unresolved
    # instead of forcing an English label.
    if not found and re.search(r"[A-Za-z]", text):
        found.append("unknown")

    return _dedupe(found)


# ---------------------------------------------------------------------------
# Academic-term observation
# ---------------------------------------------------------------------------


def _normalize_space(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _latin_phrase_present(text_lower: str, phrase: str) -> bool:
    phrase = _normalize_space(phrase).lower()
    if not phrase:
        return False
    pattern = r"(?<!\w)" + re.escape(phrase) + r"(?!\w)"
    return bool(re.search(pattern, text_lower, flags=re.IGNORECASE))


def _phrase_present(text: str, phrase: str) -> bool:
    phrase = _normalize_space(phrase)
    if not phrase:
        return False
    if re.search(r"[\u3400-\u4dbf\u4e00-\u9fff]", phrase):
        return phrase in text
    return _latin_phrase_present(text.lower(), phrase)


def _term_aliases(
    row: dict[str, Any],
    overrides: dict[str, dict[str, list[str]]],
) -> list[str]:
    canonical = str(row.get("canonical_term") or "").strip()
    aliases: list[str] = [canonical] if canonical else []

    for key, value in row.items():
        if key.startswith("aliases_") and isinstance(value, list):
            aliases.extend(str(item).strip() for item in value if str(item).strip())

    localized = overrides.get(canonical, {}) if canonical else {}
    for values in localized.values():
        aliases.extend(str(item).strip() for item in values if str(item).strip())

    return _dedupe([x for x in aliases if x])


def find_academic_terms(
    text: str,
    registry: Iterable[dict[str, Any]],
    overrides: dict[str, dict[str, list[str]]] | None = None,
) -> list[str]:
    """Return canonical terms visibly referenced in the student's message."""
    overrides = overrides or {}
    found: list[str] = []
    for row in registry:
        canonical = str(row.get("canonical_term") or "").strip()
        if not canonical:
            continue
        if any(_phrase_present(text, alias) for alias in _term_aliases(row, overrides)):
            found.append(canonical)
    return _dedupe(found)


_CONFUSION_PATTERNS = (
    # English
    r"\bwhat\s+does\b.*\bmean\b",
    r"\bwhat\s+is\b",
    r"\bi\s+(?:do\s+not|don't)\s+understand\b",
    r"\bi\s+(?:do\s+not|don't)\s+know\s+what\b.*\bmeans?\b",
    # Spanish
    r"\bqu[eé]\s+significa\b",
    r"\bno\s+s[eé]\s+qu[eé]\s+significa\b",
    r"\bno\s+entiendo\b",
    # Chinese
    r"什么意思",
    r"是什么意思",
    r"不知道.*意思",
    r"不懂",
    r"看不懂",
)

_TRANSLATION_PATTERNS = (
    r"\btranslate\b",
    r"\bin\s+spanish\b",
    r"\bin\s+chinese\b",
    r"\ben\s+espa[nñ]ol\b",
    r"翻译",
    r"西班牙语",
    r"中文",
)


def is_explicit_meaning_confusion(text: str) -> bool:
    normalized = _normalize_space(text).lower()
    return any(re.search(pattern, normalized, flags=re.IGNORECASE) for pattern in _CONFUSION_PATTERNS)


def is_explicit_translation_request(text: str) -> bool:
    normalized = _normalize_space(text).lower()
    return any(re.search(pattern, normalized, flags=re.IGNORECASE) for pattern in _TRANSLATION_PATTERNS)


# ---------------------------------------------------------------------------
# Validator adaptation
# ---------------------------------------------------------------------------

_CORRECT_KEYS = (
    "is_correct",
    "is_correct_answer",
    "correct",
    "math_correct",
    "validated_correct",
    "accepted",
)

_SEMANTIC_KEYS = (
    "semantic_match",
    "meaning_match",
    "equivalent",
    "semantically_correct",
)

_CONFIDENCE_KEYS = (
    "confidence",
    "score",
    "probability",
)


def _first_bool(data: dict[str, Any] | None, keys: Iterable[str]) -> bool | None:
    if not isinstance(data, dict):
        return None
    for key in keys:
        value = data.get(key)
        if isinstance(value, bool):
            return value
        if value in (0, 1) and not isinstance(value, str):
            return bool(value)
    return None


def _first_confidence(data: dict[str, Any] | None) -> float | None:
    if not isinstance(data, dict):
        return None
    for key in _CONFIDENCE_KEYS:
        value = data.get(key)
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            # If a validator reports 0-100, normalize it.
            if value > 1.0 and value <= 100.0:
                value = value / 100.0
            return clamp_confidence(value)
    return None


def _validator_summary(data: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(data, dict):
        return None
    # Preserve the full result for traceability, but make a shallow copy so
    # downstream code cannot mutate the caller's object by accident.
    return dict(data)


def build_answer_evaluation(bundle: EvidenceInputBundle) -> AnswerEvaluation:
    det = bundle.deterministic_validator
    llm = bundle.llm_validator

    det_correct = _first_bool(det, _CORRECT_KEYS)
    llm_correct = _first_bool(llm, _CORRECT_KEYS)

    # Compatibility fallback: the current tutor payload can still be the only
    # available correctness source during staged rollout.
    payload_correct = _first_bool(bundle.response_payload, _CORRECT_KEYS)

    sources = [x for x in (det_correct, llm_correct) if x is not None]

    if det_correct is not None and llm_correct is not None:
        if det_correct == llm_correct:
            agreement = "agree"
            math_correct: bool | None = det_correct
        else:
            agreement = "conflict"
            math_correct = None
    elif len(sources) == 1:
        agreement = "single_source"
        math_correct = sources[0]
    elif payload_correct is not None:
        agreement = "single_source"
        math_correct = payload_correct
    else:
        agreement = "insufficient_evidence"
        math_correct = None

    det_semantic = _first_bool(det, _SEMANTIC_KEYS)
    llm_semantic = _first_bool(llm, _SEMANTIC_KEYS)
    semantic_values = [x for x in (det_semantic, llm_semantic) if x is not None]

    if len(semantic_values) == 2 and semantic_values[0] != semantic_values[1]:
        semantic_match = None
    elif semantic_values:
        semantic_match = semantic_values[0]
    else:
        semantic_match = _first_bool(bundle.response_payload, _SEMANTIC_KEYS)

    confidence_values = [
        x for x in (
            _first_confidence(det),
            _first_confidence(llm),
            _first_confidence(bundle.response_payload),
        )
        if x is not None
    ]

    if agreement == "conflict":
        # Confidence in a resolved correctness judgement should remain low
        # until the conflict is resolved, regardless of individual scores.
        validator_confidence = min(confidence_values) if confidence_values else 0.0
        validator_confidence = min(validator_confidence, 0.49)
    elif confidence_values:
        validator_confidence = sum(confidence_values) / len(confidence_values)
    elif math_correct is not None:
        validator_confidence = 0.7
    else:
        validator_confidence = 0.0

    return AnswerEvaluation(
        math_correct=math_correct,
        semantic_match=semantic_match,
        deterministic_validator=_validator_summary(det),
        llm_validator=_validator_summary(llm),
        validator_agreement=agreement,
        validator_confidence=validator_confidence,
    )


# ---------------------------------------------------------------------------
# Student-response parsing
# ---------------------------------------------------------------------------

_RATIO_PATTERN = re.compile(r"(?<!\d)(-?\d+(?:\.\d+)?)\s*:\s*(-?\d+(?:\.\d+)?)(?!\d)")
_NUMBER_WITH_UNIT_PATTERN = re.compile(
    r"(-?\d+(?:\.\d+)?)\s*([A-Za-zÀ-ÖØ-öø-ÿ]+(?:\s+[A-Za-zÀ-ÖØ-öø-ÿ]+){0,2})"
)


def _semantic_answer(text: str, evaluation: AnswerEvaluation) -> Any:
    text = _normalize_space(text)
    ratio = _RATIO_PATTERN.search(text)
    if ratio:
        return {
            "type": "ratio",
            "left": ratio.group(1),
            "right": ratio.group(2),
            "raw": ratio.group(0),
        }

    numeric = re.fullmatch(r"\s*(-?\d+(?:\.\d+)?)\s*", text)
    if numeric:
        return {"type": "number", "value": numeric.group(1)}

    # Prefer validator-provided semantic parsing when available.
    for validator in (
        evaluation.deterministic_validator,
        evaluation.llm_validator,
    ):
        if isinstance(validator, dict):
            for key in ("semantic_answer", "parsed_answer", "normalized_answer"):
                if validator.get(key) is not None:
                    return validator.get(key)

    return None


def _extract_units(text: str) -> list[str]:
    units: list[str] = []
    # Keep this conservative; source_task_validator remains the authoritative
    # interpreter for task-specific units.
    known = (
        "dollar", "dollars", "dólar", "dólares",
        "mile", "miles", "milla", "millas",
        "hour", "hours", "hora", "horas",
        "minute", "minutes", "minuto", "minutos",
        "ounce", "ounces", "onza", "onzas",
        "gallon", "gallons", "galón", "galones",
        "pound", "pounds", "libra", "libras",
        "元", "美元", "英里", "小时", "分钟", "盎司", "加仑", "磅",
    )
    lower = text.lower()
    for unit in known:
        if unit in lower:
            units.append(unit)
    return _dedupe(units)


def build_student_response_record(
    bundle: EvidenceInputBundle,
    evaluation: AnswerEvaluation,
) -> StudentResponseRecord:
    text = str(bundle.student_text or "")
    languages = detect_response_languages(text)

    is_answer_attempt = _first_bool(bundle.response_payload, ("is_answer_attempt",))

    if is_answer_attempt is False:
        answer_status = "not_an_answer"
    elif evaluation.validator_agreement == "conflict":
        answer_status = "unresolved"
    elif evaluation.math_correct is True:
        answer_status = "correct"
    elif evaluation.math_correct is False:
        answer_status = "incorrect"
    elif is_explicit_meaning_confusion(text) or is_explicit_translation_request(text):
        answer_status = "not_an_answer"
    else:
        answer_status = "unresolved"

    relevant_registry = vocabulary_for_micro_skill(
        bundle.vocabulary_registry,
        bundle.micro_skill_id,
    )
    terms = find_academic_terms(
        text,
        relevant_registry,
        bundle.vocabulary_alias_overrides,
    )

    orientation = None
    for source in (
        bundle.deterministic_validator,
        bundle.llm_validator,
        bundle.response_payload,
    ):
        if isinstance(source, dict):
            orientation = (
                source.get("student_orientation")
                or source.get("orientation_found")
                or source.get("orientation")
            )
            if orientation:
                break

    reasoning_steps: list[str] = []
    for source in (
        bundle.deterministic_validator,
        bundle.llm_validator,
        bundle.response_payload,
    ):
        if not isinstance(source, dict):
            continue
        value = source.get("reasoning_steps")
        if isinstance(value, list):
            reasoning_steps = [str(item) for item in value if str(item).strip()]
            if reasoning_steps:
                break

    return StudentResponseRecord(
        raw_text=text,
        detected_languages=languages,
        semantic_answer=_semantic_answer(text, evaluation),
        answer_status=answer_status,
        reasoning_steps=reasoning_steps,
        academic_terms_used=terms,
        units_found=_extract_units(text),
        orientation_found=str(orientation) if orientation else None,
    )


# ---------------------------------------------------------------------------
# Evidence event builders
# ---------------------------------------------------------------------------


class _EvidenceIds:
    def __init__(self, prefix: str = "E") -> None:
        self.prefix = prefix
        self.counter = 0

    def next(self) -> str:
        self.counter += 1
        return f"{self.prefix}{self.counter:03d}"


def _primary_language(languages: list[str]) -> str:
    if not languages:
        return "unknown"
    if len(languages) == 1:
        return languages[0]
    return "mixed"


def _event(
    ids: _EvidenceIds,
    *,
    source: str,
    dimension: str,
    target: str,
    result: str,
    strength: str,
    modality: str,
    language: str,
    observation: str,
    confidence: float,
    bundle: EvidenceInputBundle,
    vocabulary_term: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> EvidenceRecord:
    probe_id = None
    if isinstance(bundle.probe_context, dict):
        probe_id = bundle.probe_context.get("probe_id")

    visual_id = None
    if isinstance(bundle.representation_context, dict):
        visual_id = bundle.representation_context.get("visual_id")

    return EvidenceRecord(
        evidence_id=ids.next(),
        source=source,
        dimension=dimension,
        target=target,
        result=result,
        strength=strength,
        modality=modality,
        language=language,
        observation=observation,
        confidence=confidence,
        problem_id=bundle.problem_id,
        probe_id=str(probe_id) if probe_id else None,
        visual_id=str(visual_id) if visual_id else None,
        vocabulary_term=vocabulary_term,
        metadata=dict(metadata or {}),
    )


def _support_strength(bundle: EvidenceInputBundle) -> str:
    # A retry_without_support probe is diagnostic bookkeeping only: the student
    # receives no mathematical/language/visual support on that attempt. Treat
    # its mathematical evidence as independent even though probe_context is
    # present so V1.4 can use it as primary evidence when appropriate.
    probe = bundle.probe_context or {}
    if str(probe.get("probe_type") or "") == "retry_without_support":
        return "independent"
    if bundle.probe_context or bundle.representation_context:
        return "supported"
    return "independent"


def _support_modality(bundle: EvidenceInputBundle) -> str:
    rep = bundle.representation_context or {}
    rep_type = str(rep.get("representation_type") or "").lower()
    if rep_type == "ratio_table":
        return "table"
    if rep_type in {"double_number_line", "number_line"}:
        return "number_line"
    if rep_type and rep_type != "none":
        return "visual"
    return "text"


def _add_validator_events(
    collection: EvidenceCollection,
    ids: _EvidenceIds,
    bundle: EvidenceInputBundle,
) -> None:
    evaluation = collection.answer_evaluation
    language = _primary_language(collection.student_response.detected_languages)
    target = bundle.micro_skill_id or str(bundle.task_context.get("skill_id") or "current_math_task")

    if evaluation.validator_agreement == "conflict":
        collection.add(_event(
            ids,
            source="validator_conflict",
            dimension="answer_format",
            target=target,
            result="mixed",
            strength="direct",
            modality="text",
            language=language,
            observation=(
                "Available validators disagree about the student's response; "
                "no negative concept evidence is created until the conflict is resolved."
            ),
            confidence=0.99,
            bundle=bundle,
            metadata={"agreement": "conflict"},
        ))
        return

    if evaluation.math_correct is True:
        collection.add(_event(
            ids,
            source="answer_validation",
            dimension="concept",
            target=target,
            result="positive",
            strength=_support_strength(bundle),
            modality=_support_modality(bundle),
            language=language,
            observation="The student's mathematical response was validated as correct for the current task.",
            confidence=max(0.7, evaluation.validator_confidence),
            bundle=bundle,
            metadata={"validator_agreement": evaluation.validator_agreement},
        ))
    elif evaluation.math_correct is False:
        collection.add(_event(
            ids,
            source="answer_validation",
            dimension="concept",
            target=target,
            result="negative",
            strength=_support_strength(bundle),
            modality=_support_modality(bundle),
            language=language,
            observation=(
                "The submitted mathematical response was not accepted by the available validator. "
                "This is answer evidence only; it does not identify the reason for the error."
            ),
            confidence=max(0.55, evaluation.validator_confidence),
            bundle=bundle,
            metadata={"validator_agreement": evaluation.validator_agreement},
        ))

    if evaluation.semantic_match is True:
        collection.add(_event(
            ids,
            source="semantic_validation",
            dimension="answer_format",
            target=target,
            result="positive",
            strength="direct",
            modality="text",
            language=language,
            observation="The response was recognized as a semantic match even if surface wording or format differed.",
            confidence=max(0.7, evaluation.validator_confidence),
            bundle=bundle,
        ))
    elif evaluation.semantic_match is False:
        collection.add(_event(
            ids,
            source="semantic_validation",
            dimension="answer_format",
            target=target,
            result="negative",
            strength="direct",
            modality="text",
            language=language,
            observation="The response was not recognized as a semantic match by the available semantic validator.",
            confidence=max(0.55, evaluation.validator_confidence),
            bundle=bundle,
        ))


def _add_vocabulary_events(
    collection: EvidenceCollection,
    ids: _EvidenceIds,
    bundle: EvidenceInputBundle,
) -> None:
    response = collection.student_response
    if not is_explicit_meaning_confusion(response.raw_text):
        return

    language = _primary_language(response.detected_languages)

    # Only create term-specific vocabulary evidence when a registered term is
    # actually present. A generic "I don't understand" is not enough to infer
    # which academic word caused the difficulty.
    for term in response.academic_terms_used:
        collection.add(_event(
            ids,
            source="student_explicit_statement",
            dimension="vocabulary",
            target=term,
            result="negative",
            strength="direct",
            modality="text",
            language=language,
            observation=f"Student explicitly indicated difficulty with the academic term '{term}'.",
            confidence=0.97,
            bundle=bundle,
            vocabulary_term=term,
        ))


def _add_language_request_event(
    collection: EvidenceCollection,
    ids: _EvidenceIds,
    bundle: EvidenceInputBundle,
) -> None:
    response = collection.student_response
    if not is_explicit_translation_request(response.raw_text):
        return

    collection.add(_event(
        ids,
        source="student_explicit_request",
        dimension="language",
        target="task_language_access",
        result="negative",
        strength="direct",
        modality="text",
        language=_primary_language(response.detected_languages),
        observation="Student explicitly requested translation or a different language for access to the current task.",
        confidence=0.95,
        bundle=bundle,
    ))


def _add_probe_support_events(
    collection: EvidenceCollection,
    ids: _EvidenceIds,
    bundle: EvidenceInputBundle,
) -> None:
    probe = bundle.probe_context or {}
    if not probe:
        return

    evaluation = collection.answer_evaluation
    if evaluation.math_correct is None:
        return

    probe_type = str(probe.get("probe_type") or "")
    probe_language = str(probe.get("language") or "unknown")

    if probe_type in {"language_switch", "bilingual_support", "rephrase", "term_clarification"}:
        result = "positive" if evaluation.math_correct else "negative"
        collection.add(_event(
            ids,
            source="probe_response",
            dimension="language",
            target="task_language_access",
            result=result,
            strength="supported",
            modality="text",
            language=probe_language if probe_language in {"en", "es", "zh"} else "mixed",
            observation=(
                "Student responded correctly after language-access support."
                if evaluation.math_correct
                else "Student remained incorrect after the recorded language-access support."
            ),
            confidence=max(0.7, evaluation.validator_confidence),
            bundle=bundle,
            metadata={"probe_type": probe_type},
        ))


def _add_representation_events(
    collection: EvidenceCollection,
    ids: _EvidenceIds,
    bundle: EvidenceInputBundle,
) -> None:
    rep = bundle.representation_context or {}
    if not rep:
        return

    evaluation = collection.answer_evaluation
    if evaluation.math_correct is None:
        return

    rep_type = str(rep.get("representation_type") or "visual")
    language = _primary_language(collection.student_response.detected_languages)

    collection.add(_event(
        ids,
        source="representation_response",
        dimension="representation",
        target=rep_type,
        result="positive" if evaluation.math_correct else "negative",
        strength="supported",
        modality=_support_modality(bundle),
        language=language,
        observation=(
            f"Student produced a correct response while using the recorded {rep_type} support."
            if evaluation.math_correct
            else f"Student remained incorrect while using the recorded {rep_type} support."
        ),
        confidence=max(0.7, evaluation.validator_confidence),
        bundle=bundle,
        metadata={"representation_type": rep_type},
    ))


def _add_unit_orientation_event(
    collection: EvidenceCollection,
    ids: _EvidenceIds,
    bundle: EvidenceInputBundle,
) -> None:
    expected = bundle.task_context.get("expected_orientation")
    found = collection.student_response.orientation_found
    if not expected or not found:
        return

    matches = _normalize_space(str(expected)).lower() == _normalize_space(str(found)).lower()
    collection.add(_event(
        ids,
        source="orientation_observation",
        dimension="unit_orientation",
        target=bundle.micro_skill_id or "current_math_task",
        result="positive" if matches else "negative",
        strength=_support_strength(bundle),
        modality=_support_modality(bundle),
        language=_primary_language(collection.student_response.detected_languages),
        observation=(
            "Student response orientation matches the task's requested rate orientation."
            if matches
            else "Student response orientation differs from the task's requested rate orientation."
        ),
        confidence=0.9,
        bundle=bundle,
        metadata={"expected_orientation": expected, "observed_orientation": found},
    ))


# ---------------------------------------------------------------------------
# Public V1.1 API
# ---------------------------------------------------------------------------


def collect_evidence_v1_1(bundle: EvidenceInputBundle) -> EvidenceCollection:
    """Create one V1 EvidenceCollection from observable runtime inputs."""
    evaluation = build_answer_evaluation(bundle)
    response = build_student_response_record(bundle, evaluation)

    collection = EvidenceCollection(
        student_response=response,
        answer_evaluation=evaluation,
        evidence_events=[],
    )
    ids = _EvidenceIds()

    _add_validator_events(collection, ids, bundle)
    _add_vocabulary_events(collection, ids, bundle)
    _add_language_request_event(collection, ids, bundle)
    _add_probe_support_events(collection, ids, bundle)
    _add_representation_events(collection, ids, bundle)
    _add_unit_orientation_event(collection, ids, bundle)

    return collection


def attach_evidence_to_diagnosis(
    diagnosis: AdaptiveDiagnosisV1,
    collection: EvidenceCollection,
) -> AdaptiveDiagnosisV1:
    """
    Update Layer 1 only. Other V1 layers remain untouched.

    This makes V1.1 safe to introduce before V1.2 hypothesis generation.
    """
    diagnosis.evidence_collection = collection
    return diagnosis


def collect_and_attach_v1_1(
    diagnosis: AdaptiveDiagnosisV1,
    bundle: EvidenceInputBundle,
) -> AdaptiveDiagnosisV1:
    return attach_evidence_to_diagnosis(
        diagnosis,
        collect_evidence_v1_1(bundle),
    )


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def _dedupe(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for item in items:
        item = str(item).strip()
        if not item:
            continue
        key = item.casefold()
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


__all__ = [
    "V1_1_VERSION",
    "EvidenceInputBundle",
    "load_vocabulary_jsonl",
    "vocabulary_for_micro_skill",
    "detect_response_languages",
    "find_academic_terms",
    "is_explicit_meaning_confusion",
    "is_explicit_translation_request",
    "build_answer_evaluation",
    "build_student_response_record",
    "collect_evidence_v1_1",
    "attach_evidence_to_diagnosis",
    "collect_and_attach_v1_1",
]
