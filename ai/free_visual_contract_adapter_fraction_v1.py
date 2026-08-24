from __future__ import annotations

from copy import deepcopy
from typing import Any, Mapping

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

    representation_id = str(
        selector_result.get("recommended_representation") or ""
    ).strip()
    renderer_name = str(
        selector_result.get("renderer_name") or ""
    ).strip()

    if not representation_id or not renderer_name:
        return {}

    selector_params = selector_result.get("representation_parameters")
    params = (
        deepcopy(dict(selector_params))
        if isinstance(selector_params, Mapping) and selector_params
        else _legacy_parameters(legacy_visual_plan)
    )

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
            "allowed": True,
            "mode": "constrained",
            "max_repair_attempts": 1,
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
            "instructional_goal": str(
                selector_result.get("instructional_goal") or ""
            ),
            "mathematical_structure": (
                dict(selector_result.get("mathematical_structure"))
                if isinstance(
                    selector_result.get("mathematical_structure"),
                    Mapping,
                )
                else {}
            ),
            "parameters_origin": (
                "selector"
                if isinstance(selector_params, Mapping) and selector_params
                else "legacy_plan_fallback"
            ),
        },
    }

    return transient_visual_to_v1_1(contract)


__all__ = ["build_free_visual_contract"]
