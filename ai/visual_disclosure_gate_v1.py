from __future__ import annotations

"""Deterministic Free Mode answer-disclosure checks.

The gate uses the selected representation's declared semantics and rendered
SVG. It never calls an LLM.
"""

from typing import Any, Mapping
from xml.etree import ElementTree

def _candidate(
    *,
    representation_id: Any,
    parameters: Any,
    catalog: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any] | None:
    rep_id = str(representation_id or "").strip()
    spec = catalog.get(rep_id)
    if not rep_id or not isinstance(spec, Mapping):
        return None
    renderer = str(spec.get("renderer_name") or "").strip()
    params = dict(parameters) if isinstance(parameters, Mapping) else {}
    if not renderer or not params or str(spec.get("status") or "") != "implemented":
        return None
    if rep_id == "reasoning_frame":
        # A generic work frame is not a math diagram. The selector must return
        # a second, mathematically relevant representation when its first
        # choice would expose the answer.
        return None
    return {
        "representation_id": rep_id,
        "renderer_name": renderer,
        "representation_parameters": params,
        "reveals_relations": list(spec.get("reveals_relations") or []),
    }


def choose_disclosure_safe_candidate(
    selector_result: Mapping[str, Any],
    representation_policy: Mapping[str, Any],
) -> dict[str, Any]:
    """Choose a safe mathematical representation without inventing a frame."""
    raw_catalog = representation_policy.get("representations")
    catalog = {
        str(item.get("representation_id") or ""): item
        for item in raw_catalog
        if isinstance(item, Mapping) and item.get("representation_id")
    } if isinstance(raw_catalog, list) else {}

    disclosure = selector_result.get("disclosure_policy")
    disclosure = disclosure if isinstance(disclosure, Mapping) else {}
    previous_representations = {
        str(value).strip().casefold()
        for value in (
            selector_result.get("previous_visual_representations") or []
        )
        if str(value).strip()
    } if isinstance(selector_result.get("previous_visual_representations"), list) else set()
    previous_representation = str(
        selector_result.get("previous_visual_representation")
        or selector_result.get("avoid_representation")
        or ""
    ).strip().casefold()
    if previous_representation:
        previous_representations.add(previous_representation)
    answer_status = str(disclosure.get("answer_status") or "withheld").casefold()
    protected = {
        str(value).strip()
        for value in disclosure.get("protected_relations", [])
        if str(value).strip()
    } if isinstance(disclosure.get("protected_relations"), list) else set()

    primary = _candidate(
        representation_id=selector_result.get("recommended_representation"),
        parameters=selector_result.get("representation_parameters"),
        catalog=catalog,
    )
    alternative_raw = selector_result.get("safe_alternative")
    alternative_raw = alternative_raw if isinstance(alternative_raw, Mapping) else {}
    alternative = _candidate(
        representation_id=alternative_raw.get("representation_id"),
        parameters=alternative_raw.get("representation_parameters"),
        catalog=catalog,
    )

    def is_safe(candidate: Mapping[str, Any] | None) -> bool:
        if not candidate:
            return False
        if previous_representations & {
            str(candidate.get("representation_id") or "").strip().casefold(),
            str(candidate.get("renderer_name") or "").strip().casefold(),
        }:
            return False
        if answer_status not in {"withheld", "not_yet_revealed"}:
            return True
        exposed = {str(x) for x in candidate.get("reveals_relations", [])}
        if not protected:
            return not exposed
        return not bool(protected & exposed)

    if is_safe(primary):
        return {
            **primary,
            "candidate_source": "primary",
            "disclosure_policy": dict(disclosure),
            "gate_passed": True,
        }
    if is_safe(alternative):
        return {
            **alternative,
            "candidate_source": "safe_alternative",
            "disclosure_policy": dict(disclosure),
            "gate_passed": True,
        }

    return {
        "representation_id": "",
        "renderer_name": "",
        "representation_parameters": {},
        "reveals_relations": [],
        "candidate_source": "no_safe_mathematical_candidate",
        "disclosure_policy": dict(disclosure),
        "gate_passed": False,
    }


def inspect_rendered_visual(
    plan: Mapping[str, Any],
    selected_candidate: Mapping[str, Any],
) -> dict[str, Any]:
    """Verify the actual SVG exists and its declared representation is safe."""
    data = plan.get("visual_data")
    svg = str(data.get("svg") or "") if isinstance(data, Mapping) else ""
    disclosure = selected_candidate.get("disclosure_policy")
    disclosure = disclosure if isinstance(disclosure, Mapping) else {}
    protected = {
        str(value).strip()
        for value in disclosure.get("protected_relations", [])
        if str(value).strip()
    } if isinstance(disclosure.get("protected_relations"), list) else set()
    exposed = {str(value) for value in selected_candidate.get("reveals_relations", [])}

    try:
        root = ElementTree.fromstring(svg)
        svg_valid = root.tag.rsplit("}", 1)[-1].lower() == "svg"
        svg_parse_error = "" if svg_valid else "root_element_is_not_svg"
    except Exception as exc:
        svg_valid = False
        svg_parse_error = str(exc)[:200]

    actual_rep = str(plan.get("representation_type") or "").strip()
    expected_rep = str(selected_candidate.get("renderer_name") or "").strip()
    representation_matches = not actual_rep or actual_rep == expected_rep
    relation_safe = not (
        str(disclosure.get("answer_status") or "withheld").casefold()
        in {"withheld", "not_yet_revealed"}
        and protected & exposed
    )
    passed = bool(
        plan.get("needs_visual")
        and svg_valid
        and representation_matches
        and relation_safe
    )
    return {
        "passed": passed,
        "svg_present": bool(svg.strip()),
        "svg_valid": svg_valid,
        "svg_parse_error": svg_parse_error,
        "representation_matches": representation_matches,
        "protected_relations": sorted(protected),
        "declared_visible_relations": sorted(exposed),
        "candidate_source": selected_candidate.get("candidate_source"),
        "method": "structured_contract_and_rendered_svg",
    }


def enforce_free_mode_disclosure(
    plan: Mapping[str, Any],
    disclosure_policy: Mapping[str, Any] | None,
    representation_policy: Mapping[str, Any],
    *,
    fallback_to_scaffold: bool = False,
) -> dict[str, Any]:
    """Audit a Free Mode SVG; never replace a math diagram with a blank frame.

    ``fallback_to_scaffold`` remains accepted for older callers, but is
    intentionally ignored. A failed candidate is returned as unavailable so
    the router can try another math-specific representation.
    """
    result = dict(plan)
    if not result.get("needs_visual"):
        # The disclosure gate validates requested/recommended diagrams; it
        # must not manufacture a placeholder when the visual router declined.
        return result

    raw_policy = disclosure_policy if isinstance(disclosure_policy, Mapping) else {}
    answer_status = str(raw_policy.get("answer_status") or "withheld").casefold()
    protected = [
        str(value).strip()
        for value in raw_policy.get("protected_relations", [])
        if str(value).strip()
    ] if isinstance(raw_policy.get("protected_relations"), list) else []
    actual_rep = str(result.get("representation_type") or "").strip()
    raw_catalog = representation_policy.get("representations")
    catalog = [item for item in raw_catalog if isinstance(item, Mapping)] if isinstance(raw_catalog, list) else []
    # Deterministic SVG templates have their own declarative disclosure
    # registry. Keep them separate from selector/contract renderers so the
    # LLM selector cannot choose a local-only template as a contract renderer.
    local_catalog = representation_policy.get("deterministic_templates")
    local_catalog = (
        [item for item in local_catalog if isinstance(item, Mapping)]
        if isinstance(local_catalog, list)
        else []
    )
    generated_by = str(result.get("generated_by") or "").strip()
    is_local_template = generated_by.startswith(
        (
            "Deterministic Visual Template",
            "Deterministic Fraction Bar Runtime V1",
        )
    )
    search_catalog = local_catalog if is_local_template else catalog
    spec = next(
        (
            item
            for item in search_catalog
            if actual_rep
            in {
                str(item.get("renderer_name") or ""),
                str(item.get("representation_id") or ""),
            }
        ),
        None,
    )
    if spec is None and is_local_template:
        spec = next(
            (
                item
                for item in catalog
                if actual_rep
                in {
                    str(item.get("renderer_name") or ""),
                    str(item.get("representation_id") or ""),
                }
            ),
            None,
        )

    is_llm_generated = generated_by in {
        "LLM Visual Drawing Agent",
        "LLM Tutor SVG",
    }
    dynamic_relations_valid = False
    if is_llm_generated:
        relation_catalog = {
            str(value).strip()
            for value in representation_policy.get("disclosure_relation_types", [])
            if str(value).strip()
        } if isinstance(representation_policy.get("disclosure_relation_types"), list) else set()
        raw_relations = result.get("visible_relations")
        dynamic_relations_valid = bool(
            isinstance(raw_relations, list)
            and all(str(value).strip() in relation_catalog for value in raw_relations)
        )
        visible_relations = [
            str(value).strip()
            for value in raw_relations
            if str(value).strip()
        ] if isinstance(raw_relations, list) else ["unknown_visual_semantics"]
    elif spec is None:
        visible_relations = ["unknown_visual_semantics"]
    else:
        visible_relations = list(spec.get("reveals_relations") or [])
    svg_data = result.get("visual_data")
    svg = str(svg_data.get("svg") or "") if isinstance(svg_data, Mapping) else ""
    image_is_valid = False
    try:
        root = ElementTree.fromstring(svg)
        image_is_valid = root.tag.rsplit("}", 1)[-1].lower() == "svg"
    except Exception:
        pass

    unsafe = bool(
        result.get("needs_visual")
        and answer_status in {"withheld", "not_yet_revealed"}
        and (
            (spec is None and not (is_llm_generated and dynamic_relations_valid))
            or (is_llm_generated and not dynamic_relations_valid)
            or (not protected and bool(visible_relations))
            or bool(set(protected) & {str(x) for x in visible_relations})
            or (is_llm_generated and bool(result.get("reveals_answer")))
        )
    )
    if result.get("needs_visual") and image_is_valid and not unsafe:
        result["disclosure_gate"] = {
            "passed": True,
            "protected_relations": protected,
            "declared_visible_relations": visible_relations,
            "representation": actual_rep,
            "method": "rendered_svg_plus_representation_policy",
        }
        return result

    result.update({
        "needs_visual": False,
        "visual_type": "none",
        "visual_data": {},
        "generated_by": "Free Mode Visual Gate",
        "visual_contract_attached": False,
        "disclosure_gate": {
            "passed": False,
            "candidate_representation": actual_rep,
            "candidate_image_valid": image_is_valid,
            "candidate_was_unsafe": unsafe,
            "protected_relations": protected,
            "declared_visible_relations": visible_relations,
            "method": "rendered_svg_plus_representation_policy",
        },
    })
    return result


__all__ = [
    "choose_disclosure_safe_candidate",
    "inspect_rendered_visual",
    "enforce_free_mode_disclosure",
]
