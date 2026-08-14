"""Vocabulary access checks derived only from task-linked curriculum records.

Vocabulary is a diagnostic layer, not a glossary popup.  A failed first
attempt can be a mathematical error, a language-access barrier, both, or not
enough evidence.  The workflow therefore asks an approved vocabulary check or
uses an approved accessible rephrase before treating the attempt as a mastery
failure.  No term, definition, alias, or reworded task is stored in Python.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

from ai.evidence_contract import strip_student_wrapper


def _text(value: Any) -> str:
    return str(value or "").strip()


def _normalise(value: str) -> str:
    return re.sub(r"\s+", " ", value.casefold()).strip()


def linked_vocabulary(task: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Return full, task-linked vocabulary records (including aliases/checks)."""
    return [dict(item) for item in (task or {}).get("vocabulary") or [] if isinstance(item, dict)]


def vocabulary_access_check(vocabulary: dict[str, Any]) -> dict[str, Any]:
    """Read one author-approved access check from a vocabulary record."""
    checks = vocabulary.get("access_checks")
    if isinstance(checks, list):
        candidate = next((item for item in checks if isinstance(item, dict) and _text(item.get("prompt"))), {})
        if candidate:
            return dict(candidate)
    check = vocabulary.get("access_check")
    return dict(check) if isinstance(check, dict) else {}


def choose_vocabulary_probe(task: dict[str, Any] | None) -> dict[str, Any] | None:
    """Choose the first author-prioritized task vocabulary check.

    Priority is a data field; ties preserve database order.  A vocabulary row
    without a check is still exposed to the tutor but cannot be claimed as a
    passed/failed diagnostic screen.
    """
    candidates: list[tuple[int, dict[str, Any]]] = []
    for index, vocabulary in enumerate(linked_vocabulary(task)):
        check = vocabulary_access_check(vocabulary)
        if not check:
            continue
        priority = int(check.get("priority") or vocabulary.get("priority") or index)
        candidates.append((priority, {"vocabulary": vocabulary, "check": check}))
    if not candidates:
        # Existing approved vocabulary records already contain a canonical term
        # and student-friendly definition. They can provide a safe exposure
        # step while an author is still adding a richer access check. The
        # result remains ``insufficient_evidence``—this fallback never claims
        # the learner understands the word or that math is incorrect.
        fallback = next(
            (
                item for item in linked_vocabulary(task)
                if _text(item.get("canonical_term") or item.get("term"))
                and _text(item.get("student_friendly_definition_en") or item.get("definition"))
            ),
            {},
        )
        if fallback:
            return {"vocabulary": fallback, "check": {"check_kind": "definition_exposure"}}
        return None
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def build_vocabulary_probe_payload(task: dict[str, Any] | None) -> dict[str, Any] | None:
    """Build an exact, reviewed vocabulary-access prompt.

    A generic fallback is intentionally limited to the approved term and its
    student-friendly definition.  It does not reinterpret numbers, objects,
    or mathematical relationships.
    """
    selected = choose_vocabulary_probe(task)
    if not selected:
        return None
    vocabulary, check = selected["vocabulary"], selected["check"]
    term = _text(vocabulary.get("canonical_term") or vocabulary.get("term"))
    definition = _text(vocabulary.get("student_friendly_definition_en") or vocabulary.get("definition"))
    prompt = _text(check.get("prompt"))
    if not prompt and term and definition:
        prompt = (
            f"In this task, {term} means: {definition} "
            "Which named quantities in the task does that word help you think about?"
        )
    if not prompt:
        return None
    return {
        "vocabulary_id": _text(vocabulary.get("vocabulary_id")),
        "term": term,
        "definition": definition,
        "prompt": prompt,
        "check": check,
    }


def _aliases(vocabulary: dict[str, Any], check: dict[str, Any]) -> list[str]:
    values: list[Any] = []
    for key in ("accepted_terms", "accepted_aliases", "aliases"):
        raw = check.get(key)
        if isinstance(raw, list):
            values.extend(raw)
    for key in ("aliases", "student_words", "common_student_wording"):
        raw = vocabulary.get(key)
        if isinstance(raw, list):
            values.extend(raw)
    canonical = vocabulary.get("canonical_term") or vocabulary.get("term")
    if canonical:
        values.append(canonical)
    return sorted({_normalise(_text(value)) for value in values if _text(value)}, key=len, reverse=True)


def _contains_phrase(text: str, phrase: str) -> bool:
    if not phrase:
        return False
    return bool(re.search(r"(?<!\w)" + re.escape(phrase) + r"(?!\w)", text))


def evaluate_vocabulary_probe(task: dict[str, Any] | None, response: str) -> dict[str, Any]:
    """Evaluate an approved vocabulary recognition/production check.

    Exact semantic grading is deliberately not faked.  If authors have not
    supplied accepted aliases/terms, the result is ``insufficient_evidence``;
    the UI may offer the exact accessible rephrase but cannot call the student
    mathematically wrong.
    """
    selected = choose_vocabulary_probe(task)
    if not selected:
        return {"handled": False, "status": "no_approved_check", "matched_terms": []}
    vocabulary, check = selected["vocabulary"], selected["check"]
    text = _normalise(strip_student_wrapper(response))
    aliases = _aliases(vocabulary, check)
    minimum = max(1, int(check.get("minimum_matches") or 1))
    matched = [item for item in aliases if _contains_phrase(text, item)]
    if str(check.get("check_kind") or "") == "definition_exposure":
        status = "insufficient_evidence"
    elif not aliases:
        status = "insufficient_evidence"
    elif len(matched) >= minimum:
        status = "vocabulary_access_clear"
    else:
        status = "vocabulary_support_needed"
    return {
        "handled": bool(text),
        "status": status,
        "vocabulary_id": _text(vocabulary.get("vocabulary_id")),
        "term": _text(vocabulary.get("canonical_term") or vocabulary.get("term")),
        "matched_terms": matched,
        "check": check,
    }


def approved_rephrased_prompt(task: dict[str, Any] | None, vocabulary_id: str | None = None) -> str:
    """Return only a task-authored accessible rephrase, never an LLM rewrite."""
    spec = (task or {}).get("task_spec") if isinstance((task or {}).get("task_spec"), dict) else {}
    candidates: list[Any] = [spec.get("accessible_rephrase"), spec.get("vocabulary_rephrase")]
    for vocabulary in linked_vocabulary(task):
        if vocabulary_id and _text(vocabulary.get("vocabulary_id")) != _text(vocabulary_id):
            continue
        candidates.extend([vocabulary.get("rephrased_task_prompt"), vocabulary_access_check(vocabulary).get("rephrased_task_prompt")])
    return next((_text(value) for value in candidates if _text(value)), "")


def vocabulary_evidence_payload(
    *, status: str, vocabulary_ids: Iterable[str], math_performance: str
) -> dict[str, Any]:
    """Use one normalized vocabulary/evidence shape for DB writes and reports."""
    return {
        "vocabulary_status": _text(status),
        "vocabulary_ids": [_text(value) for value in vocabulary_ids if _text(value)],
        "math_performance": _text(math_performance),
        "vocabulary_support_needed": _text(status) in {"vocabulary_support_needed", "successful_after_rephrasing"},
    }


__all__ = [
    "approved_rephrased_prompt", "build_vocabulary_probe_payload",
    "choose_vocabulary_probe", "evaluate_vocabulary_probe", "linked_vocabulary",
    "vocabulary_evidence_payload",
]
