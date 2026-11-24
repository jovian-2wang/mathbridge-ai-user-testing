from __future__ import annotations

"""
Constrained LLM SVG renderer.

The model is NOT allowed to choose the mathematical representation.
It receives the Visual Contract and may only realize/polish the presentation.
"""

import json
import os
import re
from typing import Any, Mapping

from config import LLM_MODEL
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from ai.visuals.visual_quality_gate_v1_1 import sanitize_svg


_SYSTEM = """
You are a constrained K-12 math SVG renderer.

You are NOT a visual planner.
The Visual Contract already decided the mathematical representation and facts.

Rules:
- Preserve the representation type exactly.
- Preserve all quantities, labels, units, ordering, and mathematical relationships.
- Never invent, delete, swap, simplify, calculate, or relabel mathematical information.
- You may improve only presentation: layout, spacing, font size, annotation placement, and visual polish.
- Keep labels readable, separated, and inside the viewBox.
- Do not add decorative numerical labels.
- Do not reveal a final answer that is not already present in the contract.
- Return one complete SVG, not prose inside the SVG.
- No script, foreignObject, iframe, external href, or event handlers.

Return only JSON:
{
  "svg": "<svg ...>...</svg>",
  "caption": "short caption"
}
"""


def _parse_json(raw: str) -> dict[str, Any]:
    text = str(raw or "").strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
    text = re.sub(r"\s*```$", "", text)
    try:
        value = json.loads(text)
        return value if isinstance(value, dict) else {}
    except Exception:
        a, b = text.find("{"), text.rfind("}")
        if a >= 0 and b > a:
            try:
                value = json.loads(text[a:b+1])
                return value if isinstance(value, dict) else {}
            except Exception:
                pass
    return {}


def _client(contract: Mapping[str, Any]):
    policy = contract.get("llm_render_policy") if isinstance(contract.get("llm_render_policy"), Mapping) else {}
    return ChatOpenAI(
        model=LLM_MODEL,
        temperature=float(policy.get("temperature", 0.1)),
        api_key=os.getenv("OPENAI_API_KEY"),
        timeout=10,
        max_retries=0,
    )


def render_constrained_llm(
    contract: Mapping[str, Any],
    runtime_state: Mapping[str, Any],
) -> dict[str, Any] | None:
    policy = contract.get("llm_render_policy") if isinstance(contract.get("llm_render_policy"), Mapping) else {}
    if not bool(policy.get("allowed", False)) or not os.getenv("OPENAI_API_KEY"):
        return None

    payload = {
        "visual_contract": contract,
        "context": {
            "problem_text": (runtime_state.get("content") or {}).get("problem_text", ""),
            "tutor_reply": (runtime_state.get("content") or {}).get("tutor_reply", ""),
            "language": (runtime_state.get("content") or {}).get("language", ""),
        },
        "must_preserve": policy.get("must_preserve") or [],
        "may_change": policy.get("may_change") or [],
        "style_constraints": policy.get("style_constraints") or [],
        "instruction": "Render exactly the representation declared by the contract. Do not choose another representation.",
    }

    try:
        response = _client(contract).invoke([
            SystemMessage(content=_SYSTEM),
            HumanMessage(content=json.dumps(payload, ensure_ascii=False, default=str)),
        ])
        parsed = _parse_json(str(response.content))
        svg = sanitize_svg(str(parsed.get("svg") or ""))
        if "<svg" not in svg:
            return None
        return {
            "svg": svg,
            "caption": str(parsed.get("caption") or contract.get("caption") or ""),
        }
    except Exception as exc:
        print("CONSTRAINED LLM VISUAL ERROR:", repr(exc), flush=True)
        return None


def repair_constrained_llm(
    *,
    contract: Mapping[str, Any],
    runtime_state: Mapping[str, Any],
    current_svg: str,
    current_caption: str,
    violations: list[str],
) -> dict[str, Any] | None:
    policy = contract.get("llm_render_policy") if isinstance(contract.get("llm_render_policy"), Mapping) else {}
    if not bool(policy.get("allowed", False)) or not os.getenv("OPENAI_API_KEY"):
        return None

    payload = {
        "visual_contract": contract,
        "current_svg": current_svg,
        "current_caption": current_caption,
        "quality_violations": violations,
        "instruction": (
            "Repair ONLY the listed visual-quality violations. "
            "Keep every mathematical fact and the representation unchanged. "
            "Do not add or remove mathematical content."
        ),
    }

    try:
        response = _client(contract).invoke([
            SystemMessage(content=_SYSTEM),
            HumanMessage(content=json.dumps(payload, ensure_ascii=False, default=str)),
        ])
        parsed = _parse_json(str(response.content))
        svg = sanitize_svg(str(parsed.get("svg") or ""))
        if "<svg" not in svg:
            return None
        return {
            "svg": svg,
            "caption": str(parsed.get("caption") or current_caption or contract.get("caption") or ""),
        }
    except Exception as exc:
        print("CONSTRAINED LLM VISUAL REPAIR ERROR:", repr(exc), flush=True)
        return None


__all__ = ["render_constrained_llm", "repair_constrained_llm"]
