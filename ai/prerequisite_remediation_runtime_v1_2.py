from __future__ import annotations

"""
Generic prerequisite-remediation contract runtime V1.2.

Curriculum structure owns:
- the remediation prompt
- the validation contract
- the independent-check prompt
- the independent-check validation contract

This module only executes those declarative contracts. It does not infer
micro-skills, choose lower grades, or decide mastery.
"""

import re
from typing import Any


def _numbers(text: str) -> list[float]:
    values = []
    for raw in re.findall(r"-?\d+(?:\.\d+)?", str(text or "")):
        try:
            values.append(float(raw))
        except ValueError:
            pass
    return values


def _normalise_words(text: str) -> list[str]:
    return re.findall(r"[a-zA-Z]+", str(text or "").casefold())


def evaluate_runtime_validation_contract(
    contract: dict[str, Any] | None,
    response: str,
) -> dict[str, Any]:
    """Evaluate one approved declarative remediation contract."""
    if not isinstance(contract, dict):
        return {
            "handled": False,
            "evidence_is_correct": False,
            "status": "validation_contract_missing",
        }

    kind = str(contract.get("type") or "").strip()
    text = str(response or "")
    numbers = _numbers(text)

    if kind == "numeric_value":
        expected = float(contract.get("expected_value"))
        correct = any(abs(value - expected) < 1e-9 for value in numbers)
        return {
            "handled": True,
            "evidence_is_correct": correct,
            "status": "correct" if correct else "incorrect",
        }

    if kind == "numeric_pair":
        expected = [
            float(value)
            for value in (contract.get("expected_pair") or [])
        ]
        correct = len(expected) == 2 and any(
            abs(numbers[i] - expected[0]) < 1e-9
            and abs(numbers[i + 1] - expected[1]) < 1e-9
            for i in range(max(len(numbers) - 1, 0))
        )
        return {
            "handled": True,
            "evidence_is_correct": correct,
            "status": "correct" if correct else "incorrect",
        }

    if kind == "contains_terms_in_order":
        terms = [
            str(term).casefold().strip()
            for term in (contract.get("terms") or [])
            if str(term).strip()
        ]
        lowered = text.casefold()
        positions = [lowered.find(term) for term in terms]
        correct = bool(terms) and all(pos >= 0 for pos in positions)
        if correct:
            correct = positions == sorted(positions)
        return {
            "handled": True,
            "evidence_is_correct": correct,
            "status": "correct" if correct else "incorrect",
        }

    if kind == "factor_with_multiplicative_language":
        expected = float(contract.get("expected_factor"))
        words = set(_normalise_words(text))
        multiplicative_language = bool(
            words.intersection(
                {
                    "multiply",
                    "multiplying",
                    "multiplicative",
                    "factor",
                    "times",
                    "scaled",
                    "scale",
                }
            )
        )
        factor_present = any(abs(value - expected) < 1e-9 for value in numbers)
        correct = multiplicative_language and factor_present
        return {
            "handled": True,
            "evidence_is_correct": correct,
            "status": "correct" if correct else "incorrect",
        }

    if kind == "greater_value":
        expected = float(contract.get("expected_value"))
        correct = any(abs(value - expected) < 1e-9 for value in numbers)
        return {
            "handled": True,
            "evidence_is_correct": correct,
            "status": "correct" if correct else "incorrect",
        }

    return {
        "handled": False,
        "evidence_is_correct": False,
        "status": f"unsupported_contract_type:{kind}",
    }


def remediation_anchor_from_bundle(bundle: dict[str, Any]) -> dict[str, Any]:
    """Return the first reviewed remediation anchor record."""
    for item in bundle.get("source_tasks") or []:
        if isinstance(item, dict):
            return item
    return {}


def independent_check_from_bundle(bundle: dict[str, Any]) -> dict[str, Any]:
    """Return the first released practice record carrying an independent check."""
    for item in bundle.get("practice_templates") or []:
        if not isinstance(item, dict):
            continue
        check = item.get("independent_check")
        if isinstance(check, dict):
            prompt = str(check.get("prompt") or "").strip()
            contract = check.get("validation_contract")
            if prompt and isinstance(contract, dict):
                return {
                    "practice_template_id": item.get("practice_template_id")
                    or item.get("record_id"),
                    "prompt": prompt,
                    "validation_contract": contract,
                }
    return {}


def evaluate_remediation_anchor(
    bundle: dict[str, Any],
    response: str,
) -> dict[str, Any]:
    anchor = remediation_anchor_from_bundle(bundle)
    return evaluate_runtime_validation_contract(
        anchor.get("validation_contract")
        if isinstance(anchor, dict)
        else None,
        response,
    )


def evaluate_independent_check(
    bundle: dict[str, Any],
    response: str,
) -> dict[str, Any]:
    check = independent_check_from_bundle(bundle)
    return evaluate_runtime_validation_contract(
        check.get("validation_contract")
        if isinstance(check, dict)
        else None,
        response,
    )


__all__ = [
    "evaluate_runtime_validation_contract",
    "remediation_anchor_from_bundle",
    "independent_check_from_bundle",
    "evaluate_remediation_anchor",
    "evaluate_independent_check",
]
