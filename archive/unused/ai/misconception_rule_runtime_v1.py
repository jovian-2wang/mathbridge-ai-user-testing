from __future__ import annotations

"""
MathBridge misconception rule runtime V1.

The database owns the G6 Module 2 R1-R4 misconception rules. This module:
- reads only approved + runtime-enabled misconception records,
- exposes the micro-skill-specific confirmation rule,
- evaluates explicit diagnostic-tag evidence,
- never confirms from one wrong answer,
- never infers an error pattern from student prose.
"""

from dataclasses import dataclass
from typing import Any, Iterable

from ai.curriculum_repository import CurriculumRepositoryError, _client


def _norm(value: Any) -> str:
    return str(value or "").strip().casefold()


def _strings(value: Any) -> list[str]:
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, (list, tuple, set)):
        return [str(x) for x in value if str(x).strip()]
    return []


def _dedupe(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        text = str(value or "").strip()
        key = _norm(text)
        if not text or key in seen:
            continue
        seen.add(key)
        out.append(text)
    return out


def _read_runtime_misconception(misconception_id: str) -> dict[str, Any]:
    mcid = str(misconception_id or "").strip()
    if not mcid:
        return {}

    try:
        response = (
            _client()
            .table("curriculum_misconceptions")
            .select("misconception_id,payload,teacher_review_status,runtime_enabled")
            .eq("misconception_id", mcid)
            .eq("teacher_review_status", "approved")
            .eq("runtime_enabled", True)
            .limit(1)
            .execute()
        )
    except Exception as exc:
        raise CurriculumRepositoryError(
            "Could not read approved misconception rule."
        ) from exc

    rows = getattr(response, "data", None) or []
    return rows[0] if rows and isinstance(rows[0], dict) else {}


def get_confirmation_rule(
    *,
    misconception_id: str,
    micro_skill_id: str,
    error_pattern_key: str | None = None,
) -> dict[str, Any]:
    """Return one executable approved rule for the active micro-skill."""
    record = _read_runtime_misconception(misconception_id)
    payload = record.get("payload")
    payload = payload if isinstance(payload, dict) else {}

    root = payload.get("confirmation_rule_v1")
    if not isinstance(root, dict):
        return {}

    skill_rules = root.get("micro_skill_rules")
    skill_rules = skill_rules if isinstance(skill_rules, dict) else {}
    candidates = skill_rules.get(str(micro_skill_id or "").strip())

    if not isinstance(candidates, list):
        return {}

    wanted = _norm(error_pattern_key)

    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        if candidate.get("status") == "listed_but_not_executable":
            continue

        key = str(candidate.get("error_pattern_key") or "").strip()
        contract = candidate.get("confirmation_contract")

        if not key or not isinstance(contract, dict):
            continue
        if wanted and _norm(key) != wanted:
            continue

        return {
            "misconception_id": str(misconception_id or "").strip(),
            "micro_skill_id": str(micro_skill_id or "").strip(),
            **candidate,
        }

    return {}


@dataclass
class MisconceptionConfirmationResult:
    handled: bool = False
    misconception_id: str = ""
    micro_skill_id: str = ""
    error_pattern_key: str = ""
    status: str = "insufficient_evidence"
    confirmed: bool = False
    matched_event_ids: list[str] = None
    distinct_context_count: int = 0
    minimum_matching_events: int = 2
    reason: str = ""

    def __post_init__(self) -> None:
        self.matched_event_ids = list(self.matched_event_ids or [])

    def to_dict(self) -> dict[str, Any]:
        return {
            "handled": self.handled,
            "misconception_id": self.misconception_id,
            "micro_skill_id": self.micro_skill_id,
            "error_pattern_key": self.error_pattern_key,
            "status": self.status,
            "confirmed": self.confirmed,
            "matched_event_ids": list(self.matched_event_ids),
            "distinct_context_count": self.distinct_context_count,
            "minimum_matching_events": self.minimum_matching_events,
            "reason": self.reason,
        }


def evaluate_confirmation_evidence(
    *,
    misconception_id: str,
    micro_skill_id: str,
    error_pattern_key: str,
    evidence_events: list[dict[str, Any]] | None,
) -> MisconceptionConfirmationResult:
    """Apply the approved confirmation threshold to explicit tagged evidence."""
    rule = get_confirmation_rule(
        misconception_id=misconception_id,
        micro_skill_id=micro_skill_id,
        error_pattern_key=error_pattern_key,
    )

    if not rule:
        return MisconceptionConfirmationResult(
            handled=False,
            misconception_id=misconception_id,
            micro_skill_id=micro_skill_id,
            error_pattern_key=error_pattern_key,
            status="rule_not_released",
            confirmed=False,
            reason="No approved/runtime-enabled confirmation rule is available.",
        )

    contract = rule.get("confirmation_contract")
    contract = contract if isinstance(contract, dict) else {}

    expected_tags = {
        _norm(tag)
        for tag in _strings(contract.get("expected_tags"))
        if _norm(tag)
    }
    minimum = max(2, int(contract.get("minimum_matching_events") or 2))
    require_distinct = bool(
        contract.get("require_distinct_problem_or_probe", True)
    )

    matched_ids: list[str] = []
    contexts: set[str] = set()

    for index, event in enumerate(evidence_events or [], start=1):
        if not isinstance(event, dict):
            continue

        metadata = event.get("metadata")
        metadata = metadata if isinstance(metadata, dict) else {}
        tags = _strings(metadata.get("diagnostic_tags"))
        tags += _strings(metadata.get("diagnostic_tag"))
        tagset = {_norm(tag) for tag in tags if _norm(tag)}

        if expected_tags and not expected_tags.intersection(tagset):
            continue

        evidence_id = str(
            event.get("evidence_id") or f"event_{index}"
        ).strip()
        matched_ids.append(evidence_id)

        context = str(
            event.get("problem_id")
            or event.get("probe_id")
            or metadata.get("problem_id")
            or metadata.get("probe_id")
            or evidence_id
        ).strip()
        if context:
            contexts.add(context)

    if len(matched_ids) < minimum:
        return MisconceptionConfirmationResult(
            handled=True,
            misconception_id=misconception_id,
            micro_skill_id=micro_skill_id,
            error_pattern_key=error_pattern_key,
            status="possible_misconception",
            confirmed=False,
            matched_event_ids=matched_ids,
            distinct_context_count=len(contexts),
            minimum_matching_events=minimum,
            reason=(
                "The authored error pattern has evidence, but the confirmation "
                "threshold has not been met. Keep it as a hypothesis only."
            ),
        )

    if require_distinct and len(contexts) < 2:
        return MisconceptionConfirmationResult(
            handled=True,
            misconception_id=misconception_id,
            micro_skill_id=micro_skill_id,
            error_pattern_key=error_pattern_key,
            status="possible_misconception",
            confirmed=False,
            matched_event_ids=matched_ids,
            distinct_context_count=len(contexts),
            minimum_matching_events=minimum,
            reason=(
                "Repeated evidence came from only one problem/probe context; "
                "a distinct confirmation context is still required."
            ),
        )

    return MisconceptionConfirmationResult(
        handled=True,
        misconception_id=misconception_id,
        micro_skill_id=micro_skill_id,
        error_pattern_key=error_pattern_key,
        status="confirmed_misconception_candidate",
        confirmed=True,
        matched_event_ids=_dedupe(matched_ids),
        distinct_context_count=len(contexts),
        minimum_matching_events=minimum,
        reason=(
            "The same DB-authored error pattern appeared in enough distinct "
            "evidence contexts to satisfy the released confirmation contract."
        ),
    )


__all__ = [
    "MisconceptionConfirmationResult",
    "get_confirmation_rule",
    "evaluate_confirmation_evidence",
]
