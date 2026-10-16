from __future__ import annotations

"""Deterministic Free Mode answer-disclosure checks.

The gate uses the selected representation's declared semantics and rendered
SVG. It never calls an LLM.
"""

from typing import Any, Mapping
from xml.etree import ElementTree

from ai.visual_quality_gate_v1_1 import evaluate_visual_quality
from ai.visual_renderer_registry_v1_1 import render_registered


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
        # Never trust generated text in a supposedly answer-neutral scaffold.
        params = {
            "title": "Your Turn",
            "student_action": "Show your next step.",
            "slot_labels": ["First step", "Next step", "Your conclusion"],
        }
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
    """Choose primary, safe alternative, or a generic blank reasoning frame."""
    raw_catalog = representation_policy.get("representations")
    catalog = {
        str(item.get("representation_id") or ""): item
        for item in raw_catalog
        if isinstance(item, Mapping) and item.get("representation_id")
    } if isinstance(raw_catalog, list) else {}

    disclosure = selector_result.get("disclosure_policy")
    disclosure = disclosure if isinstance(disclosure, Mapping) else {}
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

    # Last deterministic option: a topic-neutral work frame. It contains no
    # target values or plotted relationships, but still returns a visual.
    frame_spec = catalog.get("reasoning_frame", {})
    action = str(disclosure.get("student_action") or "Show your next step.")
    return {
        "representation_id": "reasoning_frame",
        "renderer_name": str(frame_spec.get("renderer_name") or "reasoning_frame"),
        "representation_parameters": {
            "title": "Your Turn",
            "student_action": action,
            "slot_labels": ["First step", "Next step", "Your conclusion"],
        },
        "reveals_relations": list(frame_spec.get("reveals_relations") or []),
        "candidate_source": "generic_scaffold",
        "disclosure_policy": dict(disclosure),
        "gate_passed": True,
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
    fallback_to_scaffold: bool = True,
) -> dict[str, Any]:
    """Audit a Free Mode SVG and optionally replace failures with a work frame."""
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
    spec = next(
        (item for item in catalog if actual_rep in {str(item.get("renderer_name") or ""), str(item.get("representation_id") or "")}),
        None,
    )

    if spec is None:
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
            spec is None
            or (not protected and bool(visible_relations))
            or bool(set(protected) & {str(x) for x in visible_relations})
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

    if not fallback_to_scaffold:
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

    # Do not suppress a requested visual for pedagogical reasons. Replace a
    # leaking or uninspectable candidate with a topic-neutral, blank scaffold.
    action = "Show your next step."
    params = {
        "title": "Your Turn",
        "student_action": action,
        "slot_labels": ["First step", "Next step", "Your conclusion"],
    }
    scaffold_svg = render_registered("reasoning_frame", params)
    scaffold_contract = {
        "representation": {"renderer": "reasoning_frame", "parameters": params},
        "quality_gate": {
            "enabled": True,
            "checks": ["safe_svg", "valid_viewbox", "text_bounds"],
            "max_text_nodes": 12,
        },
    }
    quality = evaluate_visual_quality(scaffold_svg, scaffold_contract)
    result.update({
        "needs_visual": bool(scaffold_svg and quality.passed),
        "visual_type": "llm_svg" if scaffold_svg and quality.passed else "none",
        "visual_data": {"svg": scaffold_svg, "caption": "Work through the next step."} if scaffold_svg and quality.passed else {},
        "visual_id": "FREE.REASONING_FRAME",
        "representation_type": "reasoning_frame",
        "generated_by": "Free Mode Disclosure Scaffold",
        "visual_contract_attached": True,
        "quality_gate": quality.to_dict(),
        "disclosure_gate": {
            "passed": bool(scaffold_svg and quality.passed),
            "fallback_used": "reasoning_frame",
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
