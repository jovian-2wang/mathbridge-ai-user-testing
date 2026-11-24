from __future__ import annotations

"""
MathBridge Adaptive Diagnosis — V1.3 Probe Selection

Layer implemented here:
    Probe Selection only.

Input:
    V1 DiagnosticContext
    V1.1 EvidenceCollection
    V1.2 DifficultyHypothesis

Output:
    V1 ProbeRecord

This module does NOT:
- collect new evidence,
- change hypothesis confidence,
- render the student-facing probe text,
- confirm a misconception,
- update diagnosis dimensions,
- update mathematical mastery.

Design rules
------------
1. Select at most ONE probe for the next student turn.
2. Preserve the mathematical demand; never embed the final answer in the probe.
3. A system-side validator conflict should not burden the student with a new
   probe until the conflict is resolved.
4. Successful language/visual support should usually be followed by an
   independent *parallel* retry from the same approved micro-skill pool, not
   by endlessly adding more support.
5. Language is a channel, not a diagnosis. English, Spanish, Chinese and
   bilingual support are selected independently of the mathematical skill.
6. Visual/representation probes request only approved representations. V1.3
   never asks an LLM to invent a free-form diagram.
7. Probe history is used to avoid repeating the same intervention.
"""

from dataclasses import dataclass, field
from typing import Any, Iterable

try:
    from ai.adaptive_diagnosis_schema_v1 import (
        AdaptiveDiagnosisV1,
        DiagnosticContext,
        DifficultyHypothesis,
        EvidenceCollection,
        HypothesisRecord,
        ProbeFallback,
        ProbeRecord,
    )
except ImportError:  # local/test fallback
    from ai.adaptive_diagnosis_schema_v1 import (
        AdaptiveDiagnosisV1,
        DiagnosticContext,
        DifficultyHypothesis,
        EvidenceCollection,
        HypothesisRecord,
        ProbeFallback,
        ProbeRecord,
    )

V1_3_VERSION = "1.3"


DEFAULT_REPRESENTATIONS_BY_MICRO_SKILL: dict[str, list[str]] = {
    # Approved representation *types* only. The runtime still has to retrieve
    # the actual approved/textbook visual for the active task.
    "G6.M2.R1": ["tape_diagram", "ratio_table"],
    "G6.M2.R2": ["ratio_table", "double_number_line"],
    "G6.M2.R3": ["double_number_line", "ratio_table"],
    "G6.M2.R4": ["double_number_line", "ratio_table"],
}


@dataclass(frozen=True)
class ProbeSelectionPolicyV1_3:
    max_fallbacks: int = 3
    prefer_rephrase_before_definition: bool = True
    prefer_independent_check_after_supported_success: bool = True
    require_parallel_item_after_supported_success: bool = True
    textbook_visual_first: bool = True
    avoid_repeat_strategy: bool = True


DEFAULT_POLICY = ProbeSelectionPolicyV1_3()


@dataclass
class ProbeSelectionContextV1_3:
    """Runtime options that do not belong in the persistent V1 schema."""

    # Ordered student-specific support languages when known. Do not populate
    # this from demographic assumptions; use explicit user/profile preference.
    preferred_support_languages: list[str] = field(default_factory=list)
    available_support_languages: list[str] = field(
        default_factory=lambda: ["en", "es", "zh"]
    )

    # Optional task-specific approved representation types. If omitted, V1.3
    # falls back to the controlled micro-skill map above.
    approved_representations: list[str] = field(default_factory=list)

    # Optional externally tracked probe history. Evidence-linked history is
    # merged with this list.
    prior_probes: list[dict[str, Any]] = field(default_factory=list)

    allow_language_support: bool = True
    allow_visual_support: bool = True
    allow_parallel_retry: bool = True


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _dedupe(items: Iterable[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        value = str(item).strip()
        if not value or value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out


def _active_hypotheses(hypotheses: DifficultyHypothesis) -> list[HypothesisRecord]:
    return [
        h for h in hypotheses.hypotheses
        if h.status not in {"rejected"} and h.confidence > 0.0
    ]


def _leading(hypotheses: DifficultyHypothesis) -> HypothesisRecord | None:
    if hypotheses.leading_hypothesis_id:
        for h in hypotheses.hypotheses:
            if h.hypothesis_id == hypotheses.leading_hypothesis_id:
                return h
    active = _active_hypotheses(hypotheses)
    if not active:
        return None
    status_rank = {
        "confirmed": 5,
        "supported": 4,
        "active": 3,
        "possible": 2,
        "weakened": 1,
        "rejected": 0,
    }
    return max(active, key=lambda h: (status_rank.get(h.status, 0), h.confidence))


def _hypothesis_ids(hypotheses: DifficultyHypothesis, *types: str) -> list[str]:
    allowed = set(types)
    return [h.hypothesis_id for h in hypotheses.hypotheses if h.type in allowed]


def _probe_history_from_evidence(collection: EvidenceCollection) -> list[dict[str, Any]]:
    history: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str, str]] = set()
    for e in collection.evidence_events:
        probe_id = str(e.probe_id or "")
        metadata = e.metadata or {}
        probe_type = str(metadata.get("probe_type") or "")
        language = str(e.language or "")
        representation = str(e.target or "") if e.dimension == "representation" else ""
        if not probe_id and not probe_type:
            continue
        key = (probe_id, probe_type, language, representation)
        if key in seen:
            continue
        seen.add(key)
        history.append({
            "probe_id": probe_id or None,
            "probe_type": probe_type or None,
            "language": language or None,
            "representation_type": representation or None,
        })
    return history


def _history(
    collection: EvidenceCollection,
    selection_context: ProbeSelectionContextV1_3,
) -> list[dict[str, Any]]:
    return _probe_history_from_evidence(collection) + list(selection_context.prior_probes)


def _used_probe_type(history: list[dict[str, Any]], probe_type: str) -> bool:
    return any(str(x.get("probe_type") or "") == probe_type for x in history)


def _used_language(history: list[dict[str, Any]], language: str) -> bool:
    return any(
        str(x.get("language") or "") == language
        and str(x.get("probe_type") or "") in {"language_switch", "bilingual_support"}
        for x in history
    )


def _used_representation(history: list[dict[str, Any]], representation: str) -> bool:
    return any(str(x.get("representation_type") or "") == representation for x in history)


def _requested_language_from_text(text: str) -> str | None:
    value = (text or "").casefold()
    if any(token in value for token in ("spanish", "español", "espanol", "en español", "en espanol")):
        return "es"
    if any(token in value for token in ("chinese", "中文", "汉语", "漢語", "用中文")):
        return "zh"
    if any(token in value for token in ("english", "英语", "英文", "inglés", "ingles")):
        return "en"
    return None


def _observed_alternate_language(
    collection: EvidenceCollection,
    context: DiagnosticContext,
) -> str | None:
    interface_base = str(context.interface_language).split("_")[0]
    for lang in collection.student_response.detected_languages:
        if lang in {"en", "es", "zh"} and lang != interface_base:
            return lang
    return None


def _choose_language(
    collection: EvidenceCollection,
    context: DiagnosticContext,
    selection_context: ProbeSelectionContextV1_3,
    history: list[dict[str, Any]],
) -> str | None:
    if not selection_context.allow_language_support:
        return None

    available = [x for x in selection_context.available_support_languages if x in {"en", "es", "zh"}]
    explicit = _requested_language_from_text(collection.student_response.raw_text)
    if explicit in available and not _used_language(history, explicit):
        return explicit

    for lang in selection_context.preferred_support_languages:
        if lang in available and not _used_language(history, lang):
            return lang

    observed = _observed_alternate_language(collection, context)
    if observed in available and not _used_language(history, observed):
        return observed

    return None


def _approved_representations(
    context: DiagnosticContext,
    selection_context: ProbeSelectionContextV1_3,
) -> list[str]:
    if selection_context.approved_representations:
        raw = selection_context.approved_representations
    else:
        raw = DEFAULT_REPRESENTATIONS_BY_MICRO_SKILL.get(
            str(context.micro_skill_id or ""), []
        )
    allowed = {
        "ratio_table", "double_number_line", "fraction_bar", "number_line",
        "tape_diagram", "area_model", "array_equal_groups", "coordinate_plane",
        "place_value_chart", "geometric_figure",
    }
    return [x for x in _dedupe(raw) if x in allowed]


def _choose_representation(
    context: DiagnosticContext,
    selection_context: ProbeSelectionContextV1_3,
    history: list[dict[str, Any]],
    *,
    avoid: str | None = None,
) -> str | None:
    if not selection_context.allow_visual_support:
        return None
    reps = _approved_representations(context, selection_context)
    for rep in reps:
        if avoid and rep == avoid:
            continue
        if not _used_representation(history, rep):
            return rep
    return None


def _probe_budget(context: DiagnosticContext) -> tuple[int, int]:
    used = max(0, int(context.probe_count_for_task))
    total = max(1, int(context.max_probe_budget))
    return used + 1, max(0, total - used - 1)


def _no_probe(
    context: DiagnosticContext,
    *,
    reason: str,
    strategy_key: str | None = None,
    target_hypotheses: list[str] | None = None,
) -> ProbeRecord:
    used = max(0, int(context.probe_count_for_task))
    total = max(1, int(context.max_probe_budget))
    return ProbeRecord(
        probe_needed=False,
        probe_id=None,
        probe_type=None,
        target_hypotheses=list(target_hypotheses or []),
        target_dimension=None,
        language=context.interface_language,
        representation_type="none",
        strategy_key=strategy_key,
        strategy_params={},
        math_demand_preserved=True,
        reveals_final_answer=False,
        selection_reason=reason,
        expected_evidence_dimension=None,
        expected_student_action="",
        fallback_options=[],
        probe_index=used,
        remaining_probe_budget=max(0, total - used),
    )


def _fallbacks(
    *,
    primary_type: str,
    collection: EvidenceCollection,
    context: DiagnosticContext,
    hypotheses: DifficultyHypothesis,
    selection_context: ProbeSelectionContextV1_3,
    history: list[dict[str, Any]],
    primary_language: str,
    primary_representation: str,
    policy: ProbeSelectionPolicyV1_3,
) -> list[ProbeFallback]:
    out: list[ProbeFallback] = []

    def add(probe_type: str, *, language: str = "en", representation: str = "none", strategy_key: str | None = None) -> None:
        if probe_type == primary_type and language == primary_language and representation == primary_representation:
            return
        key = (probe_type, language, representation, strategy_key or "")
        if any((x.probe_type, x.language, x.representation_type, x.strategy_key or "") == key for x in out):
            return
        out.append(ProbeFallback(
            probe_type=probe_type,
            language=language,
            representation_type=representation,
            strategy_key=strategy_key,
        ))

    language = _choose_language(collection, context, selection_context, history)
    rep = _choose_representation(context, selection_context, history, avoid=primary_representation if primary_representation != "none" else None)

    if primary_type in {"rephrase", "term_clarification"}:
        if language:
            add("language_switch", language=language, strategy_key="same_math_demand_language_switch")
        if rep:
            add("visual_support", language=str(context.interface_language), representation=rep, strategy_key="approved_representation_support")
        add("ask_explanation", language=str(context.interface_language), strategy_key="student_reasoning_explanation")
    elif primary_type in {"language_switch", "bilingual_support"}:
        if rep:
            add("visual_support", language=primary_language, representation=rep, strategy_key="approved_representation_support")
        add("ask_explanation", language=primary_language, strategy_key="student_reasoning_explanation")
    elif primary_type in {"visual_support", "representation_switch"}:
        add("ask_explanation", language=primary_language, strategy_key="student_reasoning_explanation")
        add("intermediate_step", language=primary_language, strategy_key="isolate_next_math_step")
    elif primary_type == "orientation_check":
        add("unit_check", language=primary_language, strategy_key="identify_requested_units")
        add("ask_explanation", language=primary_language, strategy_key="student_reasoning_explanation")
    elif primary_type == "intermediate_step":
        if rep:
            add("visual_support", language=primary_language, representation=rep, strategy_key="approved_representation_support")
        add("ask_explanation", language=primary_language, strategy_key="student_reasoning_explanation")
    elif primary_type in {"example", "counterexample"}:
        add("retry_without_support", language=primary_language, strategy_key="parallel_independent_retry")
    elif primary_type == "retry_without_support":
        add("ask_explanation", language=primary_language, strategy_key="student_reasoning_explanation")
        if rep:
            add("visual_support", language=primary_language, representation=rep, strategy_key="approved_representation_support")
    else:
        add("intermediate_step", language=primary_language, strategy_key="isolate_next_math_step")
        if rep:
            add("visual_support", language=primary_language, representation=rep, strategy_key="approved_representation_support")

    return out[: max(0, int(policy.max_fallbacks))]


def _record(
    *,
    context: DiagnosticContext,
    collection: EvidenceCollection,
    hypotheses: DifficultyHypothesis,
    selection_context: ProbeSelectionContextV1_3,
    policy: ProbeSelectionPolicyV1_3,
    probe_type: str,
    target_hypotheses: list[str],
    target_dimension: str,
    language: str,
    representation_type: str = "none",
    strategy_key: str,
    strategy_params: dict[str, Any] | None = None,
    selection_reason: str,
    expected_evidence_dimension: str,
    expected_student_action: str,
) -> ProbeRecord:
    index, remaining = _probe_budget(context)
    history = _history(collection, selection_context)
    probe_id = f"P{index:03d}"
    fallbacks = _fallbacks(
        primary_type=probe_type,
        collection=collection,
        context=context,
        hypotheses=hypotheses,
        selection_context=selection_context,
        history=history,
        primary_language=language,
        primary_representation=representation_type,
        policy=policy,
    )
    params = dict(strategy_params or {})
    params.setdefault("answer_reveal_policy", "never")
    params.setdefault("math_demand_policy", "preserve")
    return ProbeRecord(
        probe_needed=True,
        probe_id=probe_id,
        probe_type=probe_type,
        target_hypotheses=target_hypotheses,
        target_dimension=target_dimension,
        language=language,
        representation_type=representation_type,
        strategy_key=strategy_key,
        strategy_params=params,
        math_demand_preserved=True,
        reveals_final_answer=False,
        selection_reason=selection_reason,
        expected_evidence_dimension=expected_evidence_dimension,
        expected_student_action=expected_student_action,
        fallback_options=fallbacks,
        probe_index=index,
        remaining_probe_budget=remaining,
    )


# ---------------------------------------------------------------------------
# Selection rules
# ---------------------------------------------------------------------------


def select_probe_v1_3(
    *,
    context: DiagnosticContext,
    evidence_collection: EvidenceCollection,
    difficulty_hypothesis: DifficultyHypothesis,
    selection_context: ProbeSelectionContextV1_3 | None = None,
    policy: ProbeSelectionPolicyV1_3 = DEFAULT_POLICY,
) -> ProbeRecord:
    """Select at most one next probe without changing any other layer."""

    sc = selection_context or ProbeSelectionContextV1_3()
    history = _history(evidence_collection, sc)
    active = _active_hypotheses(difficulty_hypothesis)

    if not active:
        return _no_probe(
            context,
            reason="No active difficulty hypothesis requires a diagnostic probe.",
            strategy_key="no_probe_needed",
        )

    if context.probe_count_for_task >= context.max_probe_budget:
        return _no_probe(
            context,
            reason=(
                "The per-task diagnostic probe budget has been exhausted. V1.3 will not "
                "stack additional diagnostic prompts on this task."
            ),
            strategy_key="probe_budget_exhausted",
            target_hypotheses=[h.hypothesis_id for h in active],
        )

    # Hard system boundary: do not ask the student to repair our validator.
    conflict_ids = _hypothesis_ids(difficulty_hypothesis, "validator_conflict")
    if conflict_ids:
        return _no_probe(
            context,
            reason=(
                "Validator conflict must be resolved by the system before a student-facing "
                "probe is selected; the student should not be penalized or asked to repeat "
                "work because evaluators disagree."
            ),
            strategy_key="resolve_validator_conflict_internally",
            target_hypotheses=conflict_ids,
        )

    lead = _leading(difficulty_hypothesis)
    if lead is None:
        return _no_probe(
            context,
            reason="No leading hypothesis is available for probe selection.",
            strategy_key="no_leading_hypothesis",
        )

    interface_language = str(context.interface_language)
    base_language = interface_language if interface_language in {"en", "es", "zh", "en_es", "en_zh"} else "en"

    # Supported-success hypotheses: test independence on a parallel approved
    # item rather than repeating the now-known answer to the same item.
    #
    # V1.2 intentionally keeps successful representation access conservative
    # (often status="possible"), because success with a visual does not prove
    # that representation caused the original difficulty. Therefore V1.3 also
    # checks the underlying V1.1 supported-positive evidence directly.
    supported_access_success = False
    if lead.type == "language_access":
        supported_access_success = lead.status == "supported" or any(
            e.dimension == "language" and e.result == "positive" and e.strength == "supported"
            for e in evidence_collection.evidence_events
        )
    elif lead.type == "representation_access":
        supported_access_success = any(
            e.dimension == "representation"
            and e.result == "positive"
            and e.strength == "supported"
            and (not lead.target or e.target == lead.target)
            for e in evidence_collection.evidence_events
        )

    if (
        policy.prefer_independent_check_after_supported_success
        and supported_access_success
        and lead.type in {"language_access", "representation_access"}
        and sc.allow_parallel_retry
    ):
        return _record(
            context=context,
            collection=evidence_collection,
            hypotheses=difficulty_hypothesis,
            selection_context=sc,
            policy=policy,
            probe_type="retry_without_support",
            target_hypotheses=[lead.hypothesis_id],
            target_dimension="concept",
            language=base_language,
            strategy_key="parallel_independent_retry_after_supported_success",
            strategy_params={
                "require_new_equivalent_item": bool(policy.require_parallel_item_after_supported_success),
                "source_policy": "same_micro_skill_approved_pool",
                "do_not_repeat_solved_item": True,
                "remove_previous_support_channel": lead.type,
            },
            selection_reason=(
                "The student succeeded after support. A parallel approved item without that "
                "support is now more informative than adding another hint."
            ),
            expected_evidence_dimension="concept",
            expected_student_action=(
                "Solve a different approved item from the same micro-skill independently so "
                "the system can distinguish supported access from independent understanding."
            ),
        )

    if lead.type == "vocabulary_access":
        # First preference: preserve the math while removing the blocking term.
        if policy.prefer_rephrase_before_definition and not _used_probe_type(history, "rephrase"):
            return _record(
                context=context,
                collection=evidence_collection,
                hypotheses=difficulty_hypothesis,
                selection_context=sc,
                policy=policy,
                probe_type="rephrase",
                target_hypotheses=[lead.hypothesis_id] + _hypothesis_ids(difficulty_hypothesis, "concept_misconception"),
                target_dimension="vocabulary",
                language=base_language,
                strategy_key="rephrase_without_blocking_academic_term",
                strategy_params={
                    "target_term": lead.target,
                    "definition_source": "controlled_vocabulary_registry",
                    "remove_target_term_from_probe": True,
                    "keep_numbers_relationships_and_requested_quantity": True,
                },
                selection_reason=(
                    "Removing the blocking academic term while preserving the mathematics can "
                    "separate vocabulary access from mathematical understanding."
                ),
                expected_evidence_dimension="concept",
                expected_student_action="Solve the same mathematical demand using student-friendly wording.",
            )

        language = _choose_language(evidence_collection, context, sc, history)
        if language:
            return _record(
                context=context,
                collection=evidence_collection,
                hypotheses=difficulty_hypothesis,
                selection_context=sc,
                policy=policy,
                probe_type="language_switch",
                target_hypotheses=[lead.hypothesis_id] + _hypothesis_ids(difficulty_hypothesis, "language_access"),
                target_dimension="language",
                language=language,
                strategy_key="same_math_demand_language_switch",
                strategy_params={
                    "target_term": lead.target,
                    "translation_source": "controlled_vocabulary_registry",
                },
                selection_reason=(
                    "A known or explicitly requested support language is available after the "
                    "first wording probe, so the same mathematical demand can be tested through "
                    "a different language channel."
                ),
                expected_evidence_dimension="concept",
                expected_student_action="Respond to the same mathematical demand in the selected support language.",
            )

        return _record(
            context=context,
            collection=evidence_collection,
            hypotheses=difficulty_hypothesis,
            selection_context=sc,
            policy=policy,
            probe_type="term_clarification",
            target_hypotheses=[lead.hypothesis_id],
            target_dimension="vocabulary",
            language=base_language,
            strategy_key="controlled_term_clarification_then_apply",
            strategy_params={
                "target_term": lead.target,
                "definition_source": "controlled_vocabulary_registry",
                "require_student_application": True,
            },
            selection_reason=(
                "The wording probe has already been used and no specific alternate language is "
                "known; a controlled term clarification followed by application is the next "
                "least-revealing vocabulary probe."
            ),
            expected_evidence_dimension="vocabulary",
            expected_student_action="Use the clarified term meaning to continue the mathematical task.",
        )

    if lead.type == "language_access":
        language = _choose_language(evidence_collection, context, sc, history)
        if language:
            return _record(
                context=context,
                collection=evidence_collection,
                hypotheses=difficulty_hypothesis,
                selection_context=sc,
                policy=policy,
                probe_type="language_switch",
                target_hypotheses=[lead.hypothesis_id],
                target_dimension="language",
                language=language,
                strategy_key="same_math_demand_language_switch",
                strategy_params={
                    "translation_source": "controlled_task_and_vocabulary_content",
                    "preserve_mathematical_symbols": True,
                },
                selection_reason=(
                    "The evidence points to language access and a specific support language is "
                    "available, so a language switch is more diagnostic than a mathematical hint."
                ),
                expected_evidence_dimension="concept",
                expected_student_action="Attempt the same mathematical demand in the selected support language.",
            )

        if base_language in {"en_es", "en_zh"}:
            return _record(
                context=context,
                collection=evidence_collection,
                hypotheses=difficulty_hypothesis,
                selection_context=sc,
                policy=policy,
                probe_type="bilingual_support",
                target_hypotheses=[lead.hypothesis_id],
                target_dimension="language",
                language=base_language,
                strategy_key="same_math_demand_bilingual_support",
                strategy_params={"preserve_mathematical_symbols": True},
                selection_reason="The current interface is bilingual, so the same task can be restated bilingually without changing the math.",
                expected_evidence_dimension="concept",
                expected_student_action="Attempt the same mathematical demand using the bilingual wording.",
            )

        return _record(
            context=context,
            collection=evidence_collection,
            hypotheses=difficulty_hypothesis,
            selection_context=sc,
            policy=policy,
            probe_type="rephrase",
            target_hypotheses=[lead.hypothesis_id],
            target_dimension="language",
            language=base_language,
            strategy_key="simplify_language_preserve_math",
            strategy_params={"simplify_syntax_not_math": True},
            selection_reason=(
                "No specific alternate language is known, so the safest first language-access "
                "probe is simpler wording in the current interface language."
            ),
            expected_evidence_dimension="concept",
            expected_student_action="Attempt the same mathematical demand with simpler wording.",
        )

    if lead.type == "unit_orientation":
        return _record(
            context=context,
            collection=evidence_collection,
            hypotheses=difficulty_hypothesis,
            selection_context=sc,
            policy=policy,
            probe_type="orientation_check",
            target_hypotheses=[lead.hypothesis_id],
            target_dimension="unit_orientation",
            language=base_language,
            strategy_key="identify_requested_rate_orientation",
            strategy_params={
                "ask_which_quantity_is_per_one": True,
                "do_not_supply_division_order": True,
            },
            selection_reason=(
                "The strongest evidence concerns rate orientation, so the next probe should ask "
                "the student to identify the requested quantities/units before doing more arithmetic."
            ),
            expected_evidence_dimension="unit_orientation",
            expected_student_action="Identify which quantity is being measured per one unit of the other quantity.",
        )

    if lead.type == "task_interpretation":
        return _record(
            context=context,
            collection=evidence_collection,
            hypotheses=difficulty_hypothesis,
            selection_context=sc,
            policy=policy,
            probe_type="rephrase",
            target_hypotheses=[lead.hypothesis_id],
            target_dimension="task_interpretation",
            language=base_language,
            strategy_key="restate_task_preserve_quantities_and_order",
            strategy_params={
                "preserve_quantities": True,
                "preserve_ratio_or_rate_order": True,
                "do_not_name_operation": True,
            },
            selection_reason="The evidence points to task interpretation, so wording should be clarified without changing the mathematical relationship.",
            expected_evidence_dimension="task_interpretation",
            expected_student_action="State or solve what the problem is asking after a clearer restatement.",
        )

    if lead.type == "representation_access":
        # If representation was not a success story, try a different approved
        # representation rather than repeating the same one.
        rep = _choose_representation(context, sc, history, avoid=lead.target)
        if rep:
            return _record(
                context=context,
                collection=evidence_collection,
                hypotheses=difficulty_hypothesis,
                selection_context=sc,
                policy=policy,
                probe_type="representation_switch",
                target_hypotheses=[lead.hypothesis_id],
                target_dimension="representation",
                language=base_language,
                representation_type=rep,
                strategy_key="approved_representation_switch",
                strategy_params={
                    "visual_source_policy": "approved_textbook_or_curated_first",
                    "do_not_generate_free_form_visual": True,
                },
                selection_reason=(
                    "The current representation may not be providing access. A different approved "
                    "representation can test whether the difficulty is representation-specific."
                ),
                expected_evidence_dimension="representation",
                expected_student_action="Use the alternate approved representation to reason about the same mathematical relationship.",
            )
        return _record(
            context=context,
            collection=evidence_collection,
            hypotheses=difficulty_hypothesis,
            selection_context=sc,
            policy=policy,
            probe_type="ask_explanation",
            target_hypotheses=[lead.hypothesis_id],
            target_dimension="concept",
            language=base_language,
            strategy_key="student_reasoning_explanation",
            strategy_params={"do_not_supply_method": True},
            selection_reason="No unused approved representation is available, so asking the student to explain their reasoning is more informative than repeating the same visual.",
            expected_evidence_dimension="concept",
            expected_student_action="Explain how the quantities are related in their own words or steps.",
        )

    if lead.type in {"procedural_gap", "arithmetic_error"}:
        target_dimension = "procedure" if lead.type == "procedural_gap" else "arithmetic"
        return _record(
            context=context,
            collection=evidence_collection,
            hypotheses=difficulty_hypothesis,
            selection_context=sc,
            policy=policy,
            probe_type="intermediate_step",
            target_hypotheses=[lead.hypothesis_id],
            target_dimension=target_dimension,
            language=base_language,
            strategy_key="isolate_next_math_step" if lead.type == "procedural_gap" else "isolate_computation_step",
            strategy_params={
                "ask_one_step_only": True,
                "do_not_supply_operation_result": True,
            },
            selection_reason=(
                "An intermediate-step probe can separate a procedure/calculation problem from a "
                "broader concept problem without giving the final answer."
            ),
            expected_evidence_dimension=target_dimension,
            expected_student_action="Show only the next relevant mathematical or calculation step.",
        )

    if lead.type == "transfer_gap":
        return _record(
            context=context,
            collection=evidence_collection,
            hypotheses=difficulty_hypothesis,
            selection_context=sc,
            policy=policy,
            probe_type="example",
            target_hypotheses=[lead.hypothesis_id],
            target_dimension="transfer",
            language=base_language,
            strategy_key="approved_parallel_example_bridge",
            strategy_params={
                "source_policy": "same_micro_skill_approved_pool",
                "use_different_values_and_context": True,
                "do_not_solve_current_item": True,
            },
            selection_reason=(
                "A separate approved example can test whether the student can connect a known pattern "
                "to the current context without exposing the current answer."
            ),
            expected_evidence_dimension="transfer",
            expected_student_action="Compare the approved example to the current task and identify the transferable relationship.",
        )

    if lead.type == "answer_format_or_semantic_parse":
        return _record(
            context=context,
            collection=evidence_collection,
            hypotheses=difficulty_hypothesis,
            selection_context=sc,
            policy=policy,
            probe_type="ask_explanation",
            target_hypotheses=[lead.hypothesis_id],
            target_dimension="answer_format",
            language=base_language,
            strategy_key="explain_answer_semantics_without_reformatting",
            strategy_params={"accept_multilingual_equivalent_expression": True},
            selection_reason=(
                "The system may not have understood the student's expression. Asking what the answer "
                "means is safer than declaring it mathematically wrong."
            ),
            expected_evidence_dimension="answer_format",
            expected_student_action="Explain the meaning of the submitted answer in their own words, symbols, Spanish, Chinese, or mixed language.",
        )

    if lead.type == "accidental_error":
        return _record(
            context=context,
            collection=evidence_collection,
            hypotheses=difficulty_hypothesis,
            selection_context=sc,
            policy=policy,
            probe_type="retry_without_support",
            target_hypotheses=[lead.hypothesis_id],
            target_dimension="concept",
            language=base_language,
            strategy_key="self_check_same_item_no_hint",
            strategy_params={"allow_self_correction": True, "add_no_new_content": True},
            selection_reason="A low-confidence accidental-error hypothesis is best tested with one clean self-check before adding instructional support.",
            expected_evidence_dimension="concept",
            expected_student_action="Check the existing response once more without receiving a new mathematical hint.",
        )

    # Broad uncertainty or a generic concept hypothesis should elicit reasoning,
    # not force a specific intervention prematurely.
    if lead.type in {"insufficient_evidence", "concept_misconception"}:
        return _record(
            context=context,
            collection=evidence_collection,
            hypotheses=difficulty_hypothesis,
            selection_context=sc,
            policy=policy,
            probe_type="ask_explanation",
            target_hypotheses=[lead.hypothesis_id] + _hypothesis_ids(
                difficulty_hypothesis,
                "concept_misconception", "procedural_gap", "arithmetic_error",
                "task_interpretation", "accidental_error",
            ),
            target_dimension="concept",
            language=base_language,
            strategy_key="student_reasoning_explanation",
            strategy_params={
                "request_reasoning_not_answer_repetition": True,
                "allow_words_symbols_or_mixed_language": True,
            },
            selection_reason=(
                "The current evidence is too broad to choose a targeted hint. Student reasoning is "
                "the highest-information next probe for separating concept, procedure, arithmetic, "
                "interpretation, and accidental-error possibilities."
            ),
            expected_evidence_dimension="concept",
            expected_student_action="Explain how they decided on the answer using words, symbols, a short step, Spanish, Chinese, or mixed language.",
        )

    # Conservative catch-all for future hypothesis types.
    return _record(
        context=context,
        collection=evidence_collection,
        hypotheses=difficulty_hypothesis,
        selection_context=sc,
        policy=policy,
        probe_type="ask_explanation",
        target_hypotheses=[lead.hypothesis_id],
        target_dimension="concept",
        language=base_language,
        strategy_key="student_reasoning_explanation",
        strategy_params={"future_hypothesis_type": lead.type},
        selection_reason="No more specific V1.3 probe rule matched, so the system requests student reasoning without changing the mathematical demand.",
        expected_evidence_dimension="concept",
        expected_student_action="Explain the mathematical reasoning in their own form of expression.",
    )


def attach_probe_to_diagnosis(
    diagnosis: AdaptiveDiagnosisV1,
    probe: ProbeRecord,
) -> AdaptiveDiagnosisV1:
    """Update Layer 3 only; Layers 1, 2 and 4 remain untouched."""
    diagnosis.probe_selection = probe
    return diagnosis


def select_and_attach_v1_3(
    diagnosis: AdaptiveDiagnosisV1,
    *,
    selection_context: ProbeSelectionContextV1_3 | None = None,
    policy: ProbeSelectionPolicyV1_3 = DEFAULT_POLICY,
) -> AdaptiveDiagnosisV1:
    """Read Layers 1–2 and populate Layer 3 only."""
    return attach_probe_to_diagnosis(
        diagnosis,
        select_probe_v1_3(
            context=diagnosis.context,
            evidence_collection=diagnosis.evidence_collection,
            difficulty_hypothesis=diagnosis.difficulty_hypothesis,
            selection_context=selection_context,
            policy=policy,
        ),
    )


__all__ = [
    "V1_3_VERSION",
    "DEFAULT_REPRESENTATIONS_BY_MICRO_SKILL",
    "ProbeSelectionPolicyV1_3",
    "ProbeSelectionContextV1_3",
    "DEFAULT_POLICY",
    "select_probe_v1_3",
    "attach_probe_to_diagnosis",
    "select_and_attach_v1_3",
]
