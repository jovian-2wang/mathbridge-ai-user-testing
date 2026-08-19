from __future__ import annotations

"""
Visual Contract V1.1 executor.

Structure owns semantics.
Resolvers own rendering implementations.
Every resolved SVG must pass the Quality Gate before display.
"""

from typing import Any, Callable, Mapping

from ai.visual_contract_v1_1 import evaluate_display_policy, task_visual_contracts
from ai.visual_renderer_registry_v1_1 import render_registered
from ai.visual_quality_gate_v1_1 import evaluate_visual_quality, sanitize_svg
from ai.constrained_llm_visual_renderer_v1_1 import (
    render_constrained_llm,
    repair_constrained_llm,
)


Resolver = Callable[[Mapping[str, Any], Mapping[str, Any]], dict[str, Any] | None]


def _base(reason: str = "") -> dict[str, Any]:
    return {
        "needs_visual": False,
        "visual_type": "none",
        "visual_data": {},
        "reason": reason,
        "reveals_answer": False,
        "generated_by": "Visual Contract V1.1",
        "visual_id": None,
        "representation_type": "none",
        "visual_contract_attached": False,
        "display_policy_active": False,
        "source_resolver": None,
        "quality_gate": {},
        "contract": {},
        "caller_may_use_freeform_fallback": False,
    }


def _candidate(contract, svg, caption, resolver):
    rep = contract.get("representation") if isinstance(contract.get("representation"), Mapping) else {}
    return {
        "svg": sanitize_svg(str(svg or "")),
        "caption": str(caption or contract.get("caption") or ""),
        "resolver": resolver,
        "representation_type": str(rep.get("renderer") or ""),
    }


def _task_asset(contract, runtime_state):
    del runtime_state
    asset = contract.get("asset") if isinstance(contract.get("asset"), Mapping) else {}
    svg = str(asset.get("inline_svg") or "").strip()
    return _candidate(contract, svg, contract.get("caption"), "task_asset") if svg else None


def _approved_renderer(contract, runtime_state):
    del runtime_state
    rep = contract.get("representation") if isinstance(contract.get("representation"), Mapping) else {}
    renderer = str(rep.get("renderer") or "")
    params = rep.get("parameters") if isinstance(rep.get("parameters"), Mapping) else {}
    svg = render_registered(renderer, params)
    return _candidate(contract, svg, contract.get("caption"), "approved_renderer") if svg else None


def _constrained_llm(contract, runtime_state):
    result = render_constrained_llm(contract, runtime_state)
    if not result:
        return None
    return _candidate(contract, result.get("svg"), result.get("caption"), "constrained_llm_renderer")


DEFAULT_RESOLVERS: dict[str, Resolver] = {
    "task_asset": _task_asset,
    "approved_renderer": _approved_renderer,
    "constrained_llm_renderer": _constrained_llm,
}


def _select(contracts, state):
    selection = state.get("visual_selection") if isinstance(state.get("visual_selection"), Mapping) else {}
    visual_id, role = str(selection.get("visual_id") or ""), str(selection.get("role") or "")
    if visual_id:
        for c in contracts:
            if str(c.get("visual_id") or "") == visual_id:
                return c
    if role:
        for c in contracts:
            if str(c.get("role") or "") == role:
                return c
    return contracts[0] if contracts else None


def _final_plan(contract, candidate, quality):
    return {
        "needs_visual": True,
        "visual_type": "llm_svg",  # transport type for current Streamlit SVG branch
        "visual_data": {
            "svg": candidate["svg"],
            "caption": candidate["caption"],
        },
        "reason": f"Visual Contract V1.1 resolved through {candidate['resolver']} and passed the quality gate.",
        "reveals_answer": False,
        "generated_by": "Visual Contract V1.1",
        "visual_id": str(contract.get("visual_id") or ""),
        "representation_type": candidate["representation_type"],
        "visual_contract_attached": True,
        "display_policy_active": True,
        "source_resolver": candidate["resolver"],
        "quality_gate": quality.to_dict(),
        "contract": dict(contract),
        "caller_may_use_freeform_fallback": False,
    }


def execute_visual_contract_v1_1(
    *,
    task: Mapping[str, Any] | None,
    runtime_state: Mapping[str, Any] | None,
    resolver_registry: Mapping[str, Resolver] | None = None,
) -> dict[str, Any]:
    state = dict(runtime_state or {})
    contracts = task_visual_contracts(task)

    if not contracts:
        plan = _base("No visual contract is attached to the active task.")
        # Free-form problems remain allowed to use the existing visual planner.
        plan["caller_may_use_freeform_fallback"] = True
        return plan

    contract = _select(contracts, state)
    if not contract:
        plan = _base("A visual contract collection exists but no contract could be selected.")
        plan["visual_contract_attached"] = True
        return plan

    print("\n========== NORMALIZED VISUAL CONTRACT DEBUG ==========", flush=True)
    print("SELECTED VISUAL ID:", contract.get("visual_id"), flush=True)
    print("NORMALIZED CONTRACT:", dict(contract), flush=True)
    print("DISPLAY POLICY:", contract.get("display_policy"), flush=True)
    print("RUNTIME EVENTS:", state.get("events"), flush=True)
    print("RUNTIME METRICS:", state.get("metrics"), flush=True)
    print("VISUAL SELECTION:", state.get("visual_selection"), flush=True)

    active = evaluate_display_policy(contract, state)

    print("DISPLAY POLICY ACTIVE:", active, flush=True)
    print("=====================================================\n", flush=True)

    if not active:
        plan = _base("Visual contract attached; its display policy is not active.")
        plan.update({
            "visual_contract_attached": True,
            "display_policy_active": False,
            "visual_id": str(contract.get("visual_id") or ""),
            "representation_type": str((contract.get("representation") or {}).get("renderer") or ""),
            "contract": dict(contract),
        })
        return plan

    source_policy = contract.get("source_policy") if isinstance(contract.get("source_policy"), Mapping) else {}
    priority = list(source_policy.get("priority") or [])

    print("\n========== VISUAL RESOLVER DEBUG ==========", flush=True)
    print("SOURCE POLICY:", dict(source_policy), flush=True)
    print("RESOLVER PRIORITY:", priority, flush=True)
    resolvers = dict(DEFAULT_RESOLVERS)
    if resolver_registry:
        resolvers.update(dict(resolver_registry))

    failures = []
    for name in priority:
        print("\nTRY RESOLVER:", str(name), flush=True)

        resolver = resolvers.get(str(name))
        if not resolver:
            failure = {"resolver": str(name), "reason": "resolver_not_registered"}
            failures.append(failure)
            print("RESOLVER FAILURE:", failure, flush=True)
            continue

        try:
            candidate = resolver(contract, state)
        except Exception as exc:
            failure = {"resolver": str(name), "reason": repr(exc)}
            failures.append(failure)
            print("RESOLVER EXCEPTION:", failure, flush=True)
            continue

        print(
            "CANDIDATE:",
            {
                "exists": bool(candidate),
                "resolver": (candidate or {}).get("resolver") if isinstance(candidate, dict) else None,
                "representation_type": (candidate or {}).get("representation_type") if isinstance(candidate, dict) else None,
                "svg_length": len(str((candidate or {}).get("svg") or "")) if isinstance(candidate, dict) else 0,
                "caption": (candidate or {}).get("caption") if isinstance(candidate, dict) else None,
            },
            flush=True,
        )

        if not candidate or "<svg" not in str(candidate.get("svg") or ""):
            failure = {"resolver": str(name), "reason": "no_svg"}
            failures.append(failure)
            print("RESOLVER FAILURE:", failure, flush=True)
            continue

        quality = evaluate_visual_quality(candidate["svg"], contract)
        print("QUALITY RESULT:", quality.to_dict(), flush=True)

        if quality.passed:
            print("RESOLVER SUCCESS:", str(name), flush=True)
            print("==========================================\n", flush=True)
            return _final_plan(contract, candidate, quality)

        # LLM gets one or more contract-authorized repair attempts, but repairs only violations.
        if candidate["resolver"] == "constrained_llm_renderer":
            llm_policy = contract.get("llm_render_policy") if isinstance(contract.get("llm_render_policy"), Mapping) else {}
            attempts = max(0, int(llm_policy.get("max_repair_attempts") or 0))
            current = candidate
            current_quality = quality

            for _ in range(attempts):
                repaired = repair_constrained_llm(
                    contract=contract,
                    runtime_state=state,
                    current_svg=current["svg"],
                    current_caption=current["caption"],
                    violations=current_quality.violations,
                )
                if not repaired:
                    break
                current = _candidate(
                    contract,
                    repaired.get("svg"),
                    repaired.get("caption"),
                    "constrained_llm_renderer",
                )
                current_quality = evaluate_visual_quality(current["svg"], contract)
                if current_quality.passed:
                    plan = _final_plan(contract, current, current_quality)
                    plan["reason"] = "Constrained LLM visual was repaired only for quality violations and then passed the gate."
                    return plan

        failures.append({
            "resolver": candidate["resolver"],
            "quality_violations": quality.violations,
        })

    print("\nALL RESOLVER FAILURES:", failures, flush=True)
    print("==========================================\n", flush=True)

    plan = _base("Visual contract display policy is active, but no declared source passed the quality gate.")
    plan.update({
        "visual_contract_attached": True,
        "display_policy_active": True,
        "visual_id": str(contract.get("visual_id") or ""),
        "representation_type": str((contract.get("representation") or {}).get("renderer") or ""),
        "contract": dict(contract),
        "quality_gate": {"passed": False, "resolver_failures": failures},
        # A structured task should not fall back to an unconstrained planner.
        # LLM flexibility is provided by constrained_llm_renderer inside the contract.
        "caller_may_use_freeform_fallback": False,
    })
    return plan


__all__ = ["DEFAULT_RESOLVERS", "execute_visual_contract_v1_1"]
