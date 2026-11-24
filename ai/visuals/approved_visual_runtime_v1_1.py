from __future__ import annotations

"""
Visual Contract V1.1 executor.

Structure owns semantics.
Resolvers own rendering implementations.
Every resolved SVG must pass the Quality Gate before display.

V1.2 compatibility addition:
- accepts one transient Visual Contract for Free Mode
- keeps the existing task-attached Course Mode path unchanged
"""

from typing import Any, Callable, Mapping

from ai.visuals.visual_contract_v1_1 import evaluate_display_policy
from ai.visuals.visual_contract_v1_1 import task_visual_contracts
from ai.visuals.visual_contract_v1_1 import transient_visual_to_v1_1
from ai.visuals.visual_renderer_registry_v1_1 import render_registered
from ai.visuals.visual_color_palette import colorize_svg_if_monochrome
from ai.visuals.visual_quality_gate_v1_1 import evaluate_visual_quality
from ai.visuals.visual_quality_gate_v1_1 import sanitize_svg
from ai.visuals.constrained_llm_visual_renderer_v1_1 import render_constrained_llm
from ai.visuals.constrained_llm_visual_renderer_v1_1 import repair_constrained_llm


Resolver = Callable[
    [
        Mapping[str, Any],
        Mapping[str, Any],
    ],
    dict[str, Any] | None,
]


def _base(
    reason: str = "",
) -> dict[str, Any]:
    return {
        "needs_visual": False,
        "visual_type": "none",
        "visual_data": {},
        "reason": reason,
        "reveals_answer": False,
        "generated_by": (
            "Visual Contract V1.1"
        ),
        "visual_id": None,
        "representation_type": "none",
        "visual_contract_attached": False,
        "display_policy_active": False,
        "source_resolver": None,
        "quality_gate": {},
        "contract": {},
        "caller_may_use_freeform_fallback": False,
    }


def _candidate(
    contract,
    svg,
    caption,
    resolver,
):
    rep = (
        contract.get("representation")
        if isinstance(
            contract.get("representation"),
            Mapping,
        )
        else {}
    )
    return {
        "svg": colorize_svg_if_monochrome(
            sanitize_svg(str(svg or ""))
        ),
        "caption": str(
            caption
            or contract.get("caption")
            or ""
        ),
        "resolver": resolver,
        "representation_type": str(
            rep.get("renderer")
            or ""
        ),
    }


def _task_asset(
    contract,
    runtime_state,
):
    del runtime_state
    asset = (
        contract.get("asset")
        if isinstance(
            contract.get("asset"),
            Mapping,
        )
        else {}
    )
    svg = str(
        asset.get("inline_svg")
        or ""
    ).strip()
    return (
        _candidate(
            contract,
            svg,
            contract.get("caption"),
            "task_asset",
        )
        if svg
        else None
    )


def _approved_renderer(
    contract,
    runtime_state,
):
    del runtime_state
    rep = (
        contract.get("representation")
        if isinstance(
            contract.get("representation"),
            Mapping,
        )
        else {}
    )
    renderer = str(
        rep.get("renderer")
        or ""
    )
    params = (
        rep.get("parameters")
        if isinstance(
            rep.get("parameters"),
            Mapping,
        )
        else {}
    )
    svg = render_registered(
        renderer,
        params,
    )
    return (
        _candidate(
            contract,
            svg,
            contract.get("caption"),
            "approved_renderer",
        )
        if svg
        else None
    )


def _constrained_llm(
    contract,
    runtime_state,
):
    result = (
        render_constrained_llm(
            contract,
            runtime_state,
        )
    )
    if not result:
        return None
    return _candidate(
        contract,
        result.get("svg"),
        result.get("caption"),
        "constrained_llm_renderer",
    )


DEFAULT_RESOLVERS: dict[
    str,
    Resolver,
] = {
    "task_asset": _task_asset,
    "approved_renderer": (
        _approved_renderer
    ),
    "constrained_llm_renderer": (
        _constrained_llm
    ),
}


def _select(
    contracts,
    state,
):
    selection = (
        state.get("visual_selection")
        if isinstance(
            state.get(
                "visual_selection"
            ),
            Mapping,
        )
        else {}
    )
    visual_id = str(
        selection.get("visual_id")
        or ""
    )
    role = str(
        selection.get("role")
        or ""
    )

    if visual_id:
        for contract in contracts:
            if str(
                contract.get("visual_id")
                or ""
            ) == visual_id:
                return contract

    if role:
        for contract in contracts:
            if str(
                contract.get("role")
                or ""
            ) == role:
                return contract

    return (
        contracts[0]
        if contracts
        else None
    )


def _final_plan(
    contract,
    candidate,
    quality,
):
    metadata = (
        contract.get("metadata")
        if isinstance(
            contract.get("metadata"),
            Mapping,
        )
        else {}
    )

    return {
        "needs_visual": True,
        "visual_type": "llm_svg",
        "visual_data": {
            "svg": candidate["svg"],
            "caption": (
                candidate["caption"]
            ),
        },
        "reason": (
            "Visual Contract V1.1 "
            f"resolved through "
            f"{candidate['resolver']} "
            "and passed the quality gate."
        ),
        "reveals_answer": False,
        "generated_by": (
            "Visual Contract V1.1"
        ),
        "visual_id": str(
            contract.get("visual_id")
            or ""
        ),
        "representation_type": (
            candidate[
                "representation_type"
            ]
        ),
        "visual_contract_attached": True,
        "display_policy_active": True,
        "source_resolver": (
            candidate["resolver"]
        ),
        "quality_gate": (
            quality.to_dict()
        ),
        "contract": dict(contract),
        "contract_origin": str(
            metadata.get(
                "contract_origin"
            )
            or "course_task"
        ),
        "caller_may_use_freeform_fallback": False,
    }


def execute_visual_contract_v1_1(
    *,
    task: Mapping[str, Any] | None,
    runtime_state: Mapping[str, Any] | None,
    transient_contract: Mapping[str, Any] | None = None,
    resolver_registry: Mapping[
        str,
        Resolver,
    ] | None = None,
) -> dict[str, Any]:
    state = dict(
        runtime_state
        or {}
    )

    # A transient Free Mode contract and a Course Mode task contract use the
    # SAME executor.  Transient input is explicit and never inferred here.
    if isinstance(
        transient_contract,
        Mapping,
    ) and transient_contract:
        normalized = (
            transient_visual_to_v1_1(
                transient_contract
            )
        )
        contracts = (
            [normalized]
            if normalized
            else []
        )
    else:
        contracts = (
            task_visual_contracts(
                task
            )
        )

    if not contracts:
        plan = _base(
            "No visual contract is available for this turn."
        )
        plan[
            "caller_may_use_freeform_fallback"
        ] = True
        return plan

    contract = _select(
        contracts,
        state,
    )

    if not contract:
        plan = _base(
            "A visual contract collection exists but no contract could be selected."
        )
        plan[
            "visual_contract_attached"
        ] = True
        return plan

    active = (
        evaluate_display_policy(
            contract,
            state,
        )
    )

    if not active:
        plan = _base(
            "Visual contract attached; its display policy is not active."
        )
        plan.update({
            "visual_contract_attached": True,
            "display_policy_active": False,
            "visual_id": str(
                contract.get("visual_id")
                or ""
            ),
            "representation_type": str(
                (
                    contract.get(
                        "representation"
                    )
                    or {}
                ).get(
                    "renderer"
                )
                or ""
            ),
            "contract": dict(contract),
        })
        return plan

    source_policy = (
        contract.get("source_policy")
        if isinstance(
            contract.get(
                "source_policy"
            ),
            Mapping,
        )
        else {}
    )

    priority = list(
        source_policy.get("priority")
        or []
    )

    resolvers = dict(
        DEFAULT_RESOLVERS
    )
    if resolver_registry:
        resolvers.update(
            dict(resolver_registry)
        )

    failures = []

    for name in priority:
        resolver = (
            resolvers.get(
                str(name)
            )
        )
        if not resolver:
            failures.append({
                "resolver": str(name),
                "reason": (
                    "resolver_not_registered"
                ),
            })
            continue

        try:
            candidate = resolver(
                contract,
                state,
            )
        except Exception as exc:
            failures.append({
                "resolver": str(name),
                "reason": repr(exc),
            })
            continue

        if (
            not candidate
            or "<svg" not in str(
                candidate.get("svg")
                or ""
            )
        ):
            failures.append({
                "resolver": str(name),
                "reason": "no_svg",
            })
            continue

        quality = (
            evaluate_visual_quality(
                candidate["svg"],
                contract,
            )
        )

        if quality.passed:
            return _final_plan(
                contract,
                candidate,
                quality,
            )

        if (
            candidate["resolver"]
            == "constrained_llm_renderer"
        ):
            llm_policy = (
                contract.get(
                    "llm_render_policy"
                )
                if isinstance(
                    contract.get(
                        "llm_render_policy"
                    ),
                    Mapping,
                )
                else {}
            )
            attempts = max(
                0,
                int(
                    llm_policy.get(
                        "max_repair_attempts"
                    )
                    or 0
                ),
            )

            current = candidate
            current_quality = quality

            for _ in range(attempts):
                repaired = (
                    repair_constrained_llm(
                        contract=contract,
                        runtime_state=state,
                        current_svg=(
                            current["svg"]
                        ),
                        current_caption=(
                            current[
                                "caption"
                            ]
                        ),
                        violations=(
                            current_quality.violations
                        ),
                    )
                )

                if not repaired:
                    break

                current = _candidate(
                    contract,
                    repaired.get("svg"),
                    repaired.get(
                        "caption"
                    ),
                    "constrained_llm_renderer",
                )

                current_quality = (
                    evaluate_visual_quality(
                        current["svg"],
                        contract,
                    )
                )

                if current_quality.passed:
                    plan = _final_plan(
                        contract,
                        current,
                        current_quality,
                    )
                    plan["reason"] = (
                        "Constrained LLM visual was repaired only for "
                        "quality violations and then passed the gate."
                    )
                    return plan

        failures.append({
            "resolver": (
                candidate["resolver"]
            ),
            "quality_violations": (
                quality.violations
            ),
        })

    plan = _base(
        "Visual contract display policy is active, but no declared source passed the quality gate."
    )
    plan.update({
        "visual_contract_attached": True,
        "display_policy_active": True,
        "visual_id": str(
            contract.get("visual_id")
            or ""
        ),
        "representation_type": str(
            (
                contract.get(
                    "representation"
                )
                or {}
            ).get(
                "renderer"
            )
            or ""
        ),
        "contract": dict(contract),
        "quality_gate": {
            "passed": False,
            "resolver_failures": (
                failures
            ),
        },
        # A contract-owned turn never jumps to another visual semantics path.
        "caller_may_use_freeform_fallback": False,
    })
    return plan


def execute_task_asset_only_v1_1(
    *,
    task: Mapping[str, Any] | None,
    runtime_state: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Try an exact course task's existing SVG assets without any renderer fallback.

    Free Mode can use a curriculum image when an exact task match exists, but
    this helper deliberately runs only the declared ``task_asset`` resolver.
    It never calls a renderer or an LLM. Callers still apply the Free Mode
    answer-disclosure check before displaying the result.
    """
    if not isinstance(task, Mapping):
        return _base("No exact curriculum task is available for an image lookup.")

    state = dict(runtime_state or {})
    selection = state.get("visual_selection")
    selection = selection if isinstance(selection, Mapping) else {}
    requested_visual_id = str(selection.get("visual_id") or "").strip()

    contracts = task_visual_contracts(task)
    if requested_visual_id:
        contracts = [
            contract for contract in contracts
            if str(contract.get("visual_id") or "").strip() == requested_visual_id
        ]

    failures: list[str] = []
    for source_contract in contracts:
        asset = source_contract.get("asset")
        if not isinstance(asset, Mapping) or not str(asset.get("inline_svg") or "").strip():
            continue
        if not evaluate_display_policy(source_contract, state):
            failures.append(
                f"{source_contract.get('visual_id')}: display policy is inactive"
            )
            continue

        asset_contract = dict(source_contract)
        asset_contract["source_policy"] = {"priority": ["task_asset"]}
        asset_contract["llm_render_policy"] = {
            "allowed": False,
            "mode": "registered_renderer_only",
            "max_repair_attempts": 0,
        }
        metadata = asset_contract.get("metadata")
        metadata = dict(metadata) if isinstance(metadata, Mapping) else {}
        metadata["contract_origin"] = "exact_course_task_asset"
        asset_contract["metadata"] = metadata

        plan = execute_visual_contract_v1_1(
            task=None,
            runtime_state=state,
            transient_contract=asset_contract,
        )
        if (
            plan.get("needs_visual")
            and plan.get("source_resolver") == "task_asset"
            and plan.get("quality_gate", {}).get("passed")
        ):
            plan["generated_by"] = "Exact Course Task Asset"
            plan["course_original_candidate"] = True
            return plan

        failures.append(
            f"{source_contract.get('visual_id')}: asset failed its quality gate"
        )

    reason = (
        "No matching course SVG asset passed its display and quality checks."
    )
    if failures:
        reason += " " + "; ".join(failures)
    result = _base(reason)
    result["course_original_candidate"] = False
    return result


__all__ = [
    "DEFAULT_RESOLVERS",
    "execute_visual_contract_v1_1",
    "execute_task_asset_only_v1_1",
]
