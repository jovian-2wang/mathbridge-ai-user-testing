from __future__ import annotations

"""
Presentation-only personalization for reviewed MathBridge problems.

The reviewed source task remains the mathematical authority. This module may
change story context / nouns for student engagement, but it must not change:
- numbers,
- mathematical symbols/relationships,
- answer choices/required mathematical task,
- validator, micro-skill, misconception, prerequisite, hint, or visual records.

If a rewrite fails the deterministic preservation gate, the original problem is
returned unchanged.
"""

import json
import os
import random
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from config import LLM_MODEL


def _language_instruction(value: str | None = None) -> str:
    """Build a presentation-language instruction without adding a project dependency."""
    language = str(value or "English").strip()

    instructions = {
        "English": (
            "Write the student-facing problem in clear natural English."
        ),
        "Spanish": (
            "Write the student-facing problem in natural student-friendly Spanish."
        ),
        "Chinese": (
            "Write the student-facing problem in natural student-friendly Chinese."
        ),
        "English/Spanish": (
            "Write the student-facing problem bilingually in English and Spanish, "
            "keeping the wording concise and mathematically equivalent."
        ),
        "English/Chinese": (
            "Write the student-facing problem bilingually in English and Chinese, "
            "keeping the wording concise and mathematically equivalent."
        ),
    }
    return instructions.get(
        language,
        f"Write the student-facing problem in {language}.",
    )


SURPRISE_CONTEXTS = [
    "basketball",
    "soccer",
    "video games",
    "baking",
    "music",
    "animals",
    "technology",
    "shopping",
    "travel",
    "art and design",
    "building projects",
]


_SYSTEM_PROMPT = """\
You are the MathBridge Problem Personalization Adapter.

Your job is NOT to create a new mathematics problem.
You receive one reviewed math problem and one student-interest context.
Rewrite ONLY the presentation/story context so the problem feels connected to
that interest.

STRICT RULES:
1. Preserve every number exactly and in the same order.
2. Preserve the mathematical relationship, operation, comparison direction,
   ratio/rate orientation, and required action.
3. Do not change the correct answer.
4. Do not add or remove mathematical conditions.
5. Do not reveal the answer or a solution.
6. Do not add hints or teaching commentary.
7. Preserve answer choices if they are present.
8. Change only people, objects, setting, and natural story wording when needed.
9. If a safe contextual rewrite is not possible, return the original problem.
10. Return ONLY valid JSON:
{
  "problem": "rewritten problem text",
  "context_used": "short context label",
  "preserved_math": true
}
"""


def _safe_json_loads(raw: str) -> dict[str, Any]:
    text = str(raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    try:
        value = json.loads(text)
    except Exception:
        first = text.find("{")
        last = text.rfind("}")
        if first >= 0 and last > first:
            try:
                value = json.loads(text[first:last + 1])
            except Exception:
                value = {}
        else:
            value = {}
    return value if isinstance(value, dict) else {}


def _number_signature(text: str) -> list[str]:
    """Capture integers, decimals, fractions, mixed fractions, and percents."""
    return re.findall(
        r"(?<![A-Za-z])(?:-?\d+\s+\d+/\d+|-?\d+/\d+|-?\d+(?:,\d{3})*(?:\.\d+)?%?)",
        str(text or ""),
    )


def _symbol_signature(text: str) -> list[str]:
    raw = str(text or "")
    signature = re.findall(r"[=<>×÷+*/%]", raw)
    signature.extend(
        "ratio_colon"
        for _ in re.finditer(r"\d\s*:\s*\d", raw)
    )
    return signature


def _looks_like_answer_leak(text: str) -> bool:
    lowered = str(text or "").casefold()
    forbidden = (
        "the answer is",
        "final answer",
        "solution:",
        "answer:",
        "so the answer",
        "therefore the answer",
    )
    return any(item in lowered for item in forbidden)


def _preservation_gate(original: str, candidate: str) -> dict[str, Any]:
    original_numbers = _number_signature(original)
    candidate_numbers = _number_signature(candidate)
    original_symbols = _symbol_signature(original)
    candidate_symbols = _symbol_signature(candidate)

    checks = {
        "nonempty": bool(str(candidate or "").strip()),
        "numbers_preserved": original_numbers == candidate_numbers,
        "symbols_preserved": original_symbols == candidate_symbols,
        "no_answer_leak": not _looks_like_answer_leak(candidate),
        "not_excessively_long": len(candidate) <= max(len(original) * 2 + 120, 400),
    }
    checks["passed"] = all(checks.values())
    return checks


def _choose_context(
    *,
    mode: str,
    interests: list[str] | None,
) -> str:
    cleaned = [
        str(item).strip()
        for item in (interests or [])
        if str(item).strip()
    ]
    if mode == "use_interests" and cleaned:
        return random.choice(cleaned)
    if mode == "surprise":
        return random.choice(SURPRISE_CONTEXTS)
    return ""


def personalize_problem_context(
    *,
    original_problem: str,
    interests: list[str] | None = None,
    mode: str = "use_interests",
    response_language: str = "English",
    max_attempts: int = 2,
) -> dict[str, Any]:
    original = str(original_problem or "").strip()
    normalized_mode = str(mode or "use_interests").strip().casefold()

    if not original:
        return {
            "problem": "",
            "personalized": False,
            "context_used": "",
            "quality_gate": {"passed": False},
            "reason": "No original problem was provided.",
        }

    if normalized_mode == "original":
        return {
            "problem": original,
            "personalized": False,
            "context_used": "original STAAR style",
            "quality_gate": {"passed": True, "original_mode": True},
            "reason": "Original problem requested.",
        }

    context = _choose_context(
        mode=normalized_mode,
        interests=interests,
    )
    if not context:
        return {
            "problem": original,
            "personalized": False,
            "context_used": "",
            "quality_gate": {"passed": True, "fallback_to_original": True},
            "reason": "No selected interest was available.",
        }

    if not os.getenv("OPENAI_API_KEY"):
        return {
            "problem": original,
            "personalized": False,
            "context_used": context,
            "quality_gate": {"passed": True, "fallback_to_original": True},
            "reason": "OPENAI_API_KEY unavailable; original problem retained.",
        }

    language = str(response_language or "English").strip()
    llm = ChatOpenAI(
        model=LLM_MODEL,
        temperature=0.35,
        api_key=os.getenv("OPENAI_API_KEY"),
    )

    for attempt in range(max(1, int(max_attempts))):
        payload = {
            "original_problem": original,
            "student_interest_context": context,
            "response_language_instruction": _language_instruction(language),
            "attempt_number": attempt + 1,
            "instruction": (
                "Rewrite only the story/presentation context. "
                "Keep all mathematics and every number unchanged."
            ),
        }
        try:
            response = llm.invoke([
                SystemMessage(
                    content=_SYSTEM_PROMPT + "\n\n" + _language_instruction(language)
                ),
                HumanMessage(
                    content=json.dumps(payload, ensure_ascii=False, indent=2)
                ),
            ])
            parsed = _safe_json_loads(str(response.content))
            candidate = str(parsed.get("problem") or "").strip()
            gate = _preservation_gate(original, candidate)
            model_claims_preserved = parsed.get("preserved_math") is True

            if gate.get("passed") and model_claims_preserved and candidate != original:
                return {
                    "problem": candidate,
                    "personalized": True,
                    "context_used": str(
                        parsed.get("context_used") or context
                    ).strip(),
                    "quality_gate": gate,
                    "reason": "Presentation-only personalization passed the preservation gate.",
                }
        except Exception:
            continue

    return {
        "problem": original,
        "personalized": False,
        "context_used": context,
        "quality_gate": {
            "passed": True,
            "fallback_to_original": True,
        },
        "reason": "Personalized rewrite did not pass the preservation gate; original retained.",
    }


__all__ = [
    "SURPRISE_CONTEXTS",
    "personalize_problem_context",
]
