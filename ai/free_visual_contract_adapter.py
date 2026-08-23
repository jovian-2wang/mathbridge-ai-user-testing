from __future__ import annotations

"""
Adapter from free-mode representation selection into Visual Contract V1.1.

Important:
- It does NOT choose the representation.
- It does NOT parse curriculum/task IDs.
- It does NOT contain content-specific rules.
- It does NOT render SVG.
- It reuses structured values already produced by the existing free visual
  planner as parameter evidence, while the new selector owns representation
  choice.
"""

from copy import deepcopy
from typing import Any, Mapping

from ai.visual_contract_v1_1 import (
    transient_visual_to_v1_1,
)


def _structured_parameters_from_legacy_plan(
    legacy_visual_plan: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Recover only structured parameter evidence from the legacy plan.

    The legacy plan is allowed to keep deciding whether a visual is useful
    during this compatibility phase.  Its *visual type* is ignored.  Only
    structured quantities/labels already extracted from the problem are
    reused as contract parameters.
    """
    if not isinstance(
        legacy_visual_plan,
        Mapping,
    ):
        return {}

    data = (
        legacy_visual_plan.get("visual_data")
        if isinstance(
            legacy_visual_plan.get(
                "visual_data"
            ),
            Mapping,
        )
        else {}
    )

    if isinstance(
        data.get("parameters"),
        Mapping,
    ):
        return deepcopy(
            data.get("parameters")
        )

    # SVG/caption/image payload is presentation output, not semantic input.
    excluded = {
        "svg",
        "caption",
        "image",
        "image_url",
        "html",
    }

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
    """Create a transient V1.1 contract from selector + structured evidence.

    Returns {} when the selector did not produce a usable representation or
    when no structured parameters are available.  In that case the caller can
    safely retain the existing free-form fallback.
    """
    if not isinstance(
        selector_result,
        Mapping,
    ):
        return {}

    if str(
        selector_result.get(
            "selector_status"
        )
        or ""
    ) != "ok":
        return {}

    representation_id = str(
        selector_result.get(
            "recommended_representation"
        )
        or ""
    ).strip()

    renderer_name = str(
        selector_result.get(
            "renderer_name"
        )
        or ""
    ).strip()

    if (
        not representation_id
        or not renderer_name
    ):
        return {}

    params = (
        _structured_parameters_from_legacy_plan(
            legacy_visual_plan
        )
    )

    if not params:
        return {}

    confidence = (
        selector_result.get(
            "confidence"
        )
    )

    reason = str(
        selector_result.get(
            "reason"
        )
        or ""
    )

    instructional_goal = str(
        selector_result.get(
            "instructional_goal"
        )
        or ""
    )

    mathematical_structure = (
        dict(
            selector_result.get(
                "mathematical_structure"
            )
        )
        if isinstance(
            selector_result.get(
                "mathematical_structure"
            ),
            Mapping,
        )
        else {}
    )

    contract = {
        "schema_version": (
            "visual_contract.v1.1"
        ),
        "visual_id": (
            "FREE."
            + representation_id.upper()
        ),
        "role": "support",
        "caption": str(
            legacy_visual_plan.get(
                "visual_data",
                {},
            ).get(
                "caption",
                ""
            )
            if isinstance(
                legacy_visual_plan,
                Mapping,
            )
            and isinstance(
                legacy_visual_plan.get(
                    "visual_data"
                ),
                Mapping,
            )
            else ""
        ),
        "representation": {
            "renderer": renderer_name,
            "parameters": params,
        },
        "asset": {},
        # The old free visual planner already decided a visual is useful.
        # Therefore this transient contract is active for this resolved turn.
        "display_policy": {
            "when": {
                "const": True,
            }
        },
        "source_policy": {
            "priority": [
                "approved_renderer",
                "constrained_llm_renderer",
            ],
        },
        "llm_render_policy": {
            "allowed": True,
            "mode": "constrained",
            "max_repair_attempts": 1,
        },
        "metadata": {
            "contract_origin": (
                "free_mode_selector"
            ),
            "representation_id": (
                representation_id
            ),
            "selector_confidence": (
                confidence
            ),
            "selector_reason": reason,
            "instructional_goal": (
                instructional_goal
            ),
            "mathematical_structure": (
                mathematical_structure
            ),
            "legacy_plan_used_only_for_parameters": True,
        },
    }

    return transient_visual_to_v1_1(
        contract
    )


__all__ = [
    "build_free_visual_contract",
]
