from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Mapping

from ai.hints import tutor_chain as _tutor_llm
from ai.visuals.visual_renderer_registry_v1_1 import RENDERERS


_POLICY_PATH = Path(__file__).with_name("visual_representation_policy_v1.json")


def _load_policy() -> dict[str, Any]:
    try:
        data = json.loads(_POLICY_PATH.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def _fallback(reason: str) -> dict[str, Any]:
    return {
        "selector_status": "fallback",
        "mathematical_structure": {},
        "instructional_goal": "",
        "recommended_representation": "",
        "representation_parameters": {},
        "renderer_name": "",
        "renderer_available": False,
        "confidence": 0.0,
        "reason": reason,
        "disclosure_policy": {
            "student_action": "Show your next step.",
            "protected_relations": [],
            "answer_status": "not_applicable",
        },
        "safe_alternative": {},
    }


def _safe_json(raw: str) -> dict[str, Any]:
    text = str(raw or "").strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].strip()
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else {}
    except Exception:
        first, last = text.find("{"), text.rfind("}")
        if first >= 0 and last > first:
            try:
                value = json.loads(text[first:last + 1])
                return value if isinstance(value, dict) else {}
            except Exception:
                return {}
        return {}


def select_visual_representation(
    *,
    problem_text: str,
    student_message: str = "",
    tutor_reply: str = "",
    inferred_concept: str = "",
    instructional_goal: str = "",
    curriculum_constraints: str = "",
    avoid_representation: str = "",
    disclosure_policy: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    problem_text = str(problem_text or "").strip()
    if not problem_text:
        return _fallback("No problem text was provided.")

    policy = _load_policy()
    reps = policy.get("representations")
    if not isinstance(reps, list) or not reps:
        return _fallback("Representation policy is unavailable.")

    allowed_ids = {
        str(item.get("representation_id") or "")
        for item in reps
        if isinstance(item, Mapping)
    }

    system_prompt = """
You are a mathematical representation selector for a K-6 tutoring system.

Do NOT solve the problem for the student.
Do NOT choose a visual from surface keywords, object names, colors, task IDs,
grade IDs, lesson IDs, or curriculum IDs.

First infer the mathematical structure and instructional goal.
Then choose the single best representation ONLY from the supplied policy.
Finally extract ONLY the structured parameters required by that policy entry.

Important distinctions:
- A finite set of countable groups is not automatically a tape diagram.
- A fraction bar represents one or more equal-sized wholes partitioned into
  equal parts. For each fraction bar, extract numerator and denominator.
- A tape diagram uses segment structure to represent quantity relationships.
- A ratio table is strongest for repeated paired values, scaling, or missing
  proportional values.
- A double number line is strongest for aligned covarying quantities, rates,
  conversions, or percent relationships.
- ``fraction_number_line`` is ONLY for actual fraction magnitude, fraction
  ordering, equivalent fractions/positions, or fraction-decimal connections.
  Do NOT use ``fraction_number_line`` for whole-number division, equal groups,
  repeated jumps, quotient reasoning, or ordinary whole-number arithmetic.
  A slash such as ``600/20`` is NOT by itself evidence that the task is about
  fraction magnitude. If the supplied policy has no suitable whole-number
  number-line representation, return an empty representation instead of
  forcing ``fraction_number_line``.
- If no representation is appropriate, return an empty representation and
  empty parameters.
- Do not invent quantities not supported by the current problem.
- When a prior representation is supplied, prefer a different policy
  representation if it is mathematically safe and supports the same current
  problem. Do not force a different representation when that would distort
  the math.
- Infer the learner's next action from the current tutoring step. If the
  tutor is asking the learner to determine a relationship or result, mark that
  relation as protected and keep its answer withheld in the image.
- If a tutor disclosure policy is supplied, preserve it exactly; do not
  perform a second pedagogical analysis.
- Return one different, mathematically relevant safe alternative and its
  structured parameters in the same response. Its declared visible relations
  must not include a protected relation.
- Never use reasoning_frame as the primary or safe alternative. When a student
  asks for a diagram, the alternative must still depict the same math with a
  different safe representation. If no listed representation can do that,
  return an empty alternative instead of a generic work frame.
- Do not place answer-bearing values, markers, or completed relationships in
  the safe alternative.

Return ONLY valid JSON:
{
  "mathematical_structure": {
    "quantity_type": "",
    "relationship_type": "",
    "discrete_or_continuous": "",
    "equal_partition_required": false,
    "covarying_quantities": false,
    "multiple_paired_values_useful": false
  },
  "instructional_goal": "",
  "recommended_representation": "",
  "representation_parameters": {},
  "disclosure_policy": {
    "student_action": "",
    "protected_relations": [],
    "answer_status": "withheld | revealed | not_applicable"
  },
  "safe_alternative": {
    "representation_id": "",
    "representation_parameters": {}
  },
  "confidence": 0.0,
  "reason": ""
}
""".strip()

    payload = {
        "problem_text": problem_text,
        "student_message": str(student_message or ""),
        "tutor_reply": str(tutor_reply or ""),
        "inferred_concept": str(inferred_concept or ""),
        "requested_instructional_goal": str(instructional_goal or ""),
        "curriculum_math_constraints": str(curriculum_constraints or ""),
        "previous_representation_to_avoid_if_safe": str(avoid_representation or ""),
        "tutor_disclosure_policy": (
            dict(disclosure_policy)
            if isinstance(disclosure_policy, Mapping)
            else {}
        ),
        "representation_policy": policy,
        "available_disclosure_relations": sorted({
            str(relation)
            for item in reps
            if isinstance(item, Mapping)
            for relation in (item.get("reveals_relations") or [])
        }),
    }

    try:
        llm = _tutor_llm.ChatOpenAI(
            model=_tutor_llm.LLM_MODEL,
            temperature=0,
        )
        response = llm.invoke([
            _tutor_llm.SystemMessage(content=system_prompt),
            _tutor_llm.HumanMessage(
                content=json.dumps(payload, ensure_ascii=False, default=str)
            ),
        ])
        data = _safe_json(getattr(response, "content", ""))
    except Exception as exc:
        return _fallback(
            f"Representation selector failed: {type(exc).__name__}: {exc}"
        )

    rep_id = str(data.get("recommended_representation") or "").strip()
    if rep_id and rep_id not in allowed_ids:
        return _fallback(
            f"Selector returned a representation outside policy: {rep_id!r}."
        )

    mathematical_structure = (
        dict(data.get("mathematical_structure"))
        if isinstance(data.get("mathematical_structure"), Mapping)
        else {}
    )
    selector_goal = str(data.get("instructional_goal") or "")
    selector_reason = str(data.get("reason") or "")

    # Semantic safety gate:
    # The policy currently has a fraction number line but no generic
    # whole-number repeated-jumps number line. Do not force the fraction
    # renderer simply because a division expression uses "/".
    if rep_id == "fraction_number_line":
        semantic_text = " ".join(
            [
                str(problem_text or ""),
                str(student_message or ""),
                str(tutor_reply or ""),
                str(inferred_concept or ""),
                str(instructional_goal or ""),
                str(curriculum_constraints or ""),
                str(avoid_representation or ""),
                selector_goal,
                selector_reason,
                " ".join(
                    str(value or "")
                    for value in mathematical_structure.values()
                ),
            ]
        ).casefold()

        fraction_semantics = any(
            token in semantic_text
            for token in (
                "fraction",
                "fractional",
                "numerator",
                "denominator",
                "mixed number",
                "proper fraction",
                "improper fraction",
                "equivalent fraction",
            )
        )
        whole_number_division_semantics = any(
            token in semantic_text
            for token in (
                "equal group",
                "equal jump",
                "repeated jump",
                "quotient",
                "whole-number division",
                "whole number division",
                "groups of",
            )
        )

        if (
            not fraction_semantics
            or (
                whole_number_division_semantics
                and not any(
                    token in semantic_text
                    for token in (
                        "divide fractions",
                        "division of fractions",
                        "fraction division",
                    )
                )
            )
        ):
            return _fallback(
                "Rejected fraction_number_line because the current structure "
                "does not support a fraction-magnitude number line."
            )

    chosen = {}
    for item in reps:
        if isinstance(item, Mapping) and str(item.get("representation_id") or "") == rep_id:
            chosen = dict(item)
            break

    renderer_name = str(chosen.get("renderer_name") or "")
    renderer_available = bool(renderer_name and renderer_name in RENDERERS)

    raw_params = data.get("representation_parameters")
    representation_parameters = (
        dict(raw_params)
        if isinstance(raw_params, Mapping)
        else {}
    )

    supplied_disclosure = payload.get("tutor_disclosure_policy")
    disclosure_raw = (
        supplied_disclosure
        if isinstance(supplied_disclosure, Mapping) and supplied_disclosure
        else data.get("disclosure_policy")
    )
    disclosure_raw = disclosure_raw if isinstance(disclosure_raw, Mapping) else {}
    available_relations = set(payload["available_disclosure_relations"])
    raw_protected = disclosure_raw.get("protected_relations")
    protected_relations = (
        sorted({str(x).strip() for x in raw_protected if str(x).strip()} & available_relations)
        if isinstance(raw_protected, list)
        else []
    )
    answer_status = str(disclosure_raw.get("answer_status") or "withheld").casefold()
    if answer_status not in {"withheld", "revealed", "not_applicable"}:
        answer_status = "withheld"
    disclosure_policy = {
        "student_action": str(disclosure_raw.get("student_action") or selector_goal or "Show your next step.")[:180],
        "protected_relations": protected_relations,
        "answer_status": answer_status,
    }

    alternative_raw = data.get("safe_alternative")
    alternative_raw = alternative_raw if isinstance(alternative_raw, Mapping) else {}
    alternative_id = str(alternative_raw.get("representation_id") or "").strip()
    alternative_spec = next(
        (
            dict(item)
            for item in reps
            if isinstance(item, Mapping)
            and str(item.get("representation_id") or "") == alternative_id
        ),
        {},
    )
    alternative_params = alternative_raw.get("representation_parameters")
    if not isinstance(alternative_params, Mapping):
        alternative_params = {}
    alternative = {
        "representation_id": alternative_id,
        "representation_parameters": dict(alternative_params),
        "renderer_name": str(alternative_spec.get("renderer_name") or ""),
        "reveals_relations": list(alternative_spec.get("reveals_relations") or []),
        "renderer_available": str(alternative_spec.get("renderer_name") or "") in RENDERERS,
    }

    try:
        confidence = float(data.get("confidence", 0.0))
    except Exception:
        confidence = 0.0
    confidence = max(0.0, min(confidence, 1.0))

    return {
        "selector_status": "ok",
        "mathematical_structure": mathematical_structure,
        "instructional_goal": selector_goal,
        "recommended_representation": rep_id,
        "representation_parameters": representation_parameters,
        "renderer_name": renderer_name,
        "renderer_available": renderer_available,
        "representation_status": str(chosen.get("status") or ""),
        "required_semantics": list(chosen.get("required_semantics") or []),
        "confidence": confidence,
        "reason": selector_reason,
        "disclosure_policy": disclosure_policy,
        "safe_alternative": alternative,
        # Echo the prior style so the deterministic candidate gate can enforce
        # the redraw constraint. The selector's prompt alone is not a gate.
        "previous_visual_representation": str(avoid_representation or "").strip(),
    }


__all__ = ["select_visual_representation"]
