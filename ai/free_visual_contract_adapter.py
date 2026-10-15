from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

from ai.visual_disclosure_gate_v1 import choose_disclosure_safe_candidate
from ai.visual_representation_selector import _load_policy
from ai.visual_contract_v1_1 import transient_visual_to_v1_1


def _legacy_parameters(
    legacy_visual_plan: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if not isinstance(legacy_visual_plan, Mapping):
        return {}

    data = (
        legacy_visual_plan.get("visual_data")
        if isinstance(legacy_visual_plan.get("visual_data"), Mapping)
        else {}
    )

    if isinstance(data.get("parameters"), Mapping):
        return deepcopy(data.get("parameters"))

    excluded = {"svg", "caption", "image", "image_url", "html"}
    return {
        str(key): deepcopy(value)
        for key, value in data.items()
        if str(key) not in excluded
    }


def build_free_visual_contract(
    *,
    selector_result: Mapping[str, Any] | None,
    legacy_visual_plan: Mapping[str, Any] | None,
) -> dict[str, Any]:
    if not isinstance(selector_result, Mapping):
        return {}

    if str(selector_result.get("selector_status") or "") != "ok":
        return {}

    representation_policy = _load_policy()
    selected = choose_disclosure_safe_candidate(
        selector_result,
        representation_policy,
    )
    representation_id = str(selected.get("representation_id") or "").strip()
    renderer_name = str(selected.get("renderer_name") or "").strip()

    if not representation_id or not renderer_name:
        return {}

    selector_params = selected.get("representation_parameters")
    params = deepcopy(dict(selector_params)) if isinstance(selector_params, Mapping) else {}
    if not params and selected.get("candidate_source") == "primary":
        params = _legacy_parameters(legacy_visual_plan)

    if not params:
        return {}

    caption = ""
    if isinstance(legacy_visual_plan, Mapping):
        data = legacy_visual_plan.get("visual_data")
        if isinstance(data, Mapping):
            caption = str(data.get("caption") or "")

    contract = {
        "schema_version": "visual_contract.v1.1",
        "visual_id": "FREE." + representation_id.upper(),
        "role": "support",
        "caption": caption,
        "representation": {
            "renderer": renderer_name,
            "parameters": params,
        },
        "asset": {},
        "display_policy": {"when": {"const": True}},
        "source_policy": {
            "priority": [
                "approved_renderer",
                "constrained_llm_renderer",
            ]
        },
        "llm_render_policy": {
            # Free Mode representations are rendered from the selected
            # structured parameters. The disclosure gate must not trigger a
            # second LLM render or repair call.
            "allowed": False,
            "mode": "registered_renderer_only",
            "max_repair_attempts": 0,
        },
        "quality_gate": {
            "enabled": True,
            "checks": [
                "safe_svg",
                "valid_viewbox",
                "text_bounds",
                "label_length",
                "numeric_text_consistency",
            ],
            "max_text_nodes": 32,
            "max_label_chars": 64,
            "allow_extra_numeric_text": False,
        },
        "metadata": {
            "contract_origin": "free_mode_selector",
            "representation_id": representation_id,
            "selector_confidence": selector_result.get("confidence"),
            "selector_reason": str(selector_result.get("reason") or ""),
            "instructional_goal": str(selector_result.get("instructional_goal") or ""),
            "disclosure_guard": {
                "enabled": True,
                "passed": bool(selected.get("gate_passed")),
                "candidate_source": selected.get("candidate_source"),
                "student_action": str(
                    (selected.get("disclosure_policy") or {}).get("student_action") or ""
                ),
                "answer_status": str(
                    (selected.get("disclosure_policy") or {}).get("answer_status") or "withheld"
                ),
                "protected_relations": list(
                    (selected.get("disclosure_policy") or {}).get("protected_relations") or []
                ),
                "visible_relations": list(selected.get("reveals_relations") or []),
            },
            "mathematical_structure": (
                dict(selector_result.get("mathematical_structure"))
                if isinstance(
                    selector_result.get("mathematical_structure"),
                    Mapping,
                )
                else {}
            ),
            "parameters_origin": str(selected.get("candidate_source") or "selector"),
        },
    }

    return transient_visual_to_v1_1(contract)


__all__ = ["build_free_visual_contract"]
