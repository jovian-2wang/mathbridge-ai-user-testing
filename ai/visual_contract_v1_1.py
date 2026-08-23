from __future__ import annotations

"""
MathBridge Visual Contract V1.1

Owns:
- generic visual-contract normalization
- generic runtime condition evaluation
- legacy visual-spec migration
- normalization of transient/free-mode contracts into the SAME V1.1 schema

Does NOT own curriculum decisions, task IDs, micro-skills, or representation choice.
"""

from copy import deepcopy
from typing import Any, Mapping

SCHEMA_VERSION = "visual_contract.v1.1"


def _get_path(data: Mapping[str, Any] | None, path: str, default: Any = None) -> Any:
    cur: Any = data or {}
    for part in str(path or "").split("."):
        if not part:
            continue
        if not isinstance(cur, Mapping) or part not in cur:
            return default
        cur = cur[part]
    return cur


def _compare(actual: Any, op: str, expected: Any) -> bool:
    op = str(op or "eq").strip().casefold()
    try:
        if op in {"eq", "=="}: return actual == expected
        if op in {"ne", "!="}: return actual != expected
        if op in {"gt", ">"}: return actual > expected
        if op in {"gte", ">="}: return actual >= expected
        if op in {"lt", "<"}: return actual < expected
        if op in {"lte", "<="}: return actual <= expected
        if op == "in": return actual in expected
        if op == "contains": return expected in actual
        if op == "exists": return actual is not None
        if op == "truthy": return bool(actual)
        if op == "falsy": return not bool(actual)
    except (TypeError, ValueError):
        return False
    return False


def evaluate_condition(
    condition: Any,
    runtime_state: Mapping[str, Any] | None,
) -> bool:
    if condition is None:
        return False
    if isinstance(condition, bool):
        return condition
    if not isinstance(condition, Mapping):
        return False
    if "const" in condition:
        return bool(condition.get("const"))
    if "all" in condition:
        items = condition.get("all") or []
        return bool(items) and all(
            evaluate_condition(x, runtime_state)
            for x in items
        )
    if "any" in condition:
        items = condition.get("any") or []
        return bool(items) and any(
            evaluate_condition(x, runtime_state)
            for x in items
        )
    if "not" in condition:
        return not evaluate_condition(
            condition.get("not"),
            runtime_state,
        )
    path = str(condition.get("path") or "")
    if not path:
        return False
    return _compare(
        _get_path(runtime_state, path),
        str(condition.get("op") or "eq"),
        condition.get("value"),
    )


def evaluate_display_policy(
    contract: Mapping[str, Any],
    runtime_state: Mapping[str, Any] | None,
) -> bool:
    policy = (
        contract.get("display_policy")
        if isinstance(contract.get("display_policy"), Mapping)
        else {}
    )
    return evaluate_condition(
        policy.get("when"),
        runtime_state,
    )


def _defaults() -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "visual_id": "",
        "role": "support",
        "caption": "",
        "representation": {
            "renderer": "",
            "parameters": {},
        },
        "asset": {},
        "display_policy": {
            "when": {
                "const": False,
            }
        },
        "source_policy": {
            "priority": [
                "task_asset",
                "approved_renderer",
                "constrained_llm_renderer",
            ],
        },
        "llm_render_policy": {
            "allowed": True,
            "mode": "constrained",
            "must_preserve": [
                "representation_type",
                "quantities",
                "labels",
                "units",
                "ordering",
                "mathematical_relationship",
            ],
            "may_change": [
                "layout",
                "spacing",
                "font_size",
                "annotation_position",
                "visual_polish",
            ],
            "max_repair_attempts": 1,
            "temperature": 0.1,
            "style_constraints": [
                "clean",
                "balanced",
                "student-readable",
                "no overlapping labels",
                "no clipped labels",
            ],
        },
        "quality_gate": {
            "enabled": True,
            "checks": [
                "safe_svg",
                "valid_viewbox",
                "text_bounds",
                "text_overlap",
                "label_length",
                "numeric_text_consistency",
            ],
            "max_text_nodes": 28,
            "max_label_chars": 64,
            "allow_extra_numeric_text": False,
            "required_text": [],
            "allowed_extra_numeric_text": [],
        },
        "metadata": {},
    }


def normalize_contract(
    value: Mapping[str, Any],
) -> dict[str, Any]:
    out = _defaults()
    out["schema_version"] = SCHEMA_VERSION
    out["visual_id"] = str(
        value.get("visual_id")
        or ""
    )
    out["role"] = str(
        value.get("role")
        or "support"
    )
    out["caption"] = str(
        value.get("caption")
        or ""
    )

    rep = (
        value.get("representation")
        if isinstance(
            value.get("representation"),
            Mapping,
        )
        else {}
    )
    out["representation"] = {
        "renderer": str(
            rep.get("renderer")
            or ""
        ),
        "parameters": deepcopy(
            rep.get("parameters")
            if isinstance(
                rep.get("parameters"),
                Mapping,
            )
            else {}
        ),
    }

    for key in (
        "asset",
        "display_policy",
        "source_policy",
        "llm_render_policy",
        "quality_gate",
        "metadata",
    ):
        if isinstance(value.get(key), Mapping):
            merged = (
                deepcopy(out[key])
                if isinstance(out.get(key), Mapping)
                else {}
            )
            merged.update(
                deepcopy(value[key])
            )
            out[key] = merged

    return out


def transient_visual_to_v1_1(
    value: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Normalize a free-mode/transient visual into the native V1.1 contract.

    This function is intentionally generic.  It does not inspect problem text,
    colors, curriculum IDs, micro-skills, grades, or representation names.
    """
    if not isinstance(value, Mapping):
        return {}

    contract = normalize_contract(value)

    metadata = (
        contract.get("metadata")
        if isinstance(
            contract.get("metadata"),
            Mapping,
        )
        else {}
    )
    contract["metadata"] = {
        **dict(metadata),
        "contract_origin": str(
            metadata.get("contract_origin")
            or "transient"
        ),
        "transient": True,
    }

    return contract


def _legacy_show_to_policy(
    show: str,
) -> dict[str, Any]:
    rule = str(
        show or ""
    ).strip().casefold()

    if rule in {
        "always",
        "on_load",
        "on_task_start",
    }:
        return {
            "when": {
                "const": True,
            }
        }

    if rule in {
        "on_hint_level_3_or_request",
        "hint_level_3_or_request",
        "on_hint_3_or_request",
    }:
        return {
            "when": {
                "any": [
                    {
                        "path": "events.student_requests_visual",
                        "op": "eq",
                        "value": True,
                    },
                    {
                        "path": "metrics.support_level",
                        "op": "gte",
                        "value": 3,
                    },
                ]
            }
        }

    if rule in {
        "on_request",
        "request_only",
    }:
        return {
            "when": {
                "path": "events.student_requests_visual",
                "op": "eq",
                "value": True,
            }
        }

    return {
        "when": {
            "const": False,
        }
    }


def _legacy_display_policy(
    *,
    entry: Mapping[str, Any],
    spec: Mapping[str, Any],
    visual_id: str,
) -> dict[str, Any]:
    legacy_show = str(
        spec.get("show")
        or entry.get("show")
        or ""
    ).strip()

    if legacy_show:
        return _legacy_show_to_policy(
            legacy_show
        )

    if visual_id:
        return {
            "when": {
                "path": "visual_selection.visual_id",
                "op": "eq",
                "value": visual_id,
            }
        }

    return {
        "when": {
            "const": False,
        }
    }


def legacy_visual_to_v1_1(
    entry: Mapping[str, Any],
) -> dict[str, Any]:
    spec = (
        entry.get("visual_spec")
        if isinstance(
            entry.get("visual_spec"),
            Mapping,
        )
        else entry
    )

    visual_id = str(
        entry.get("visual_id")
        or spec.get("visual_id")
        or spec.get("renderer")
        or ""
    ).strip()

    renderer = str(
        spec.get("renderer")
        or spec.get("visual_id")
        or visual_id
        or ""
    ).strip()

    # Preserve structured renderer inputs from legacy records.
    if isinstance(
        spec.get("parameters"),
        Mapping,
    ):
        params = deepcopy(
            spec.get("parameters")
        )
    else:
        params = deepcopy(spec)

    asset: dict[str, Any] = {}
    if str(
        spec.get("svg")
        or ""
    ).strip():
        asset["inline_svg"] = str(
            spec.get("svg")
        ).strip()

    legacy_show = str(
        spec.get("show")
        or entry.get("show")
        or ""
    ).strip()

    return normalize_contract({
        "visual_id": (
            visual_id
            or renderer
        ),
        "role": str(
            entry.get("visual_role")
            or "support"
        ),
        "caption": str(
            spec.get("caption")
            or entry.get("caption")
            or ""
        ),
        "representation": {
            "renderer": renderer,
            "parameters": params,
        },
        "asset": asset,
        "display_policy": _legacy_display_policy(
            entry=entry,
            spec=spec,
            visual_id=(
                visual_id
                or renderer
            ),
        ),
        "source_policy": {
            "priority": [
                "task_asset",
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
            "migrated_from_legacy_visual": True,
            "legacy_show": legacy_show,
        },
    })


def visual_entry_to_contract(
    entry: Mapping[str, Any],
) -> dict[str, Any]:
    if not isinstance(entry, Mapping):
        return {}

    if isinstance(
        entry.get("visual_contract"),
        Mapping,
    ):
        contract = normalize_contract(
            entry["visual_contract"]
        )

        representation = (
            contract.get("representation")
            if isinstance(
                contract.get("representation"),
                Mapping,
            )
            else {}
        )
        existing_params = (
            representation.get("parameters")
            if isinstance(
                representation.get("parameters"),
                Mapping,
            )
            else {}
        )

        legacy_spec = (
            entry.get("visual_spec")
            if isinstance(
                entry.get("visual_spec"),
                Mapping,
            )
            else {}
        )

        if (
            not existing_params
            and legacy_spec
        ):
            if isinstance(
                legacy_spec.get("parameters"),
                Mapping,
            ):
                migrated_params = deepcopy(
                    legacy_spec.get("parameters")
                )
            else:
                migrated_params = deepcopy(
                    legacy_spec
                )

            contract["representation"] = {
                **dict(representation),
                "parameters": migrated_params,
            }

        return contract

    if str(
        entry.get("schema_version")
        or ""
    ) in {
        SCHEMA_VERSION,
        "visual_contract.v1",
    }:
        return normalize_contract(entry)

    return legacy_visual_to_v1_1(
        entry
    )


def task_visual_contracts(
    task: Mapping[str, Any] | None,
) -> list[dict[str, Any]]:
    if not isinstance(task, Mapping):
        return []

    result = []
    for entry in (
        task.get("visuals")
        or []
    ):
        if not isinstance(entry, Mapping):
            continue

        contract = (
            visual_entry_to_contract(
                entry
            )
        )

        representation = (
            contract.get(
                "representation",
                {},
            )
            if isinstance(
                contract.get(
                    "representation",
                    {},
                ),
                Mapping,
            )
            else {}
        )

        if (
            contract.get("visual_id")
            or representation.get(
                "renderer"
            )
        ):
            result.append(contract)

    return result


__all__ = [
    "SCHEMA_VERSION",
    "evaluate_condition",
    "evaluate_display_policy",
    "legacy_visual_to_v1_1",
    "normalize_contract",
    "task_visual_contracts",
    "transient_visual_to_v1_1",
    "visual_entry_to_contract",
]
