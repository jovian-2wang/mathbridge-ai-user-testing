from __future__ import annotations

"""
Generic diagnostic-tag adapter for Adaptive Evidence V1.1.

The adapter copies explicit machine-readable diagnostic/error tags already
produced by an approved validator/runtime payload into existing negative
concept evidence metadata. It does not infer a tag from natural language.
"""

from typing import Any, Iterable

from ai.adaptive_diagnosis_schema_v1 import EvidenceCollection
from archive.unused.ai.adaptive_evidence_collection_v1_1 import EvidenceInputBundle


_TAG_KEYS = (
    "diagnostic_tag",
    "diagnostic_tags",
    "error_pattern_key",
    "error_pattern_keys",
    "misconception_key",
    "misconception_id",
)


def _flatten_tags(value: Any) -> list[str]:
    if isinstance(value, str):
        text = value.strip()
        return [text] if text else []
    if isinstance(value, (list, tuple, set)):
        out: list[str] = []
        for item in value:
            out.extend(_flatten_tags(item))
        return out
    return []


def _extract_from_mapping(payload: dict[str, Any]) -> list[str]:
    tags: list[str] = []
    for key in _TAG_KEYS:
        tags.extend(_flatten_tags(payload.get(key)))

    misconception = payload.get("misconception")
    if isinstance(misconception, dict):
        for key in _TAG_KEYS:
            tags.extend(_flatten_tags(misconception.get(key)))

    raw_result = payload.get("raw_result")
    if isinstance(raw_result, dict):
        for key in _TAG_KEYS:
            tags.extend(_flatten_tags(raw_result.get(key)))
        nested = raw_result.get("misconception")
        if isinstance(nested, dict):
            for key in _TAG_KEYS:
                tags.extend(_flatten_tags(nested.get(key)))

    return tags


def _dedupe(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    out: list[str] = []
    for value in values:
        text = str(value or "").strip()
        key = text.casefold()
        if not text or key in seen:
            continue
        seen.add(key)
        out.append(text)
    return out


def explicit_diagnostic_tags(bundle: EvidenceInputBundle) -> list[str]:
    sources = [
        bundle.deterministic_validator,
        bundle.llm_validator,
        bundle.response_payload,
        bundle.task_context,
    ]
    tags: list[str] = []
    for source in sources:
        if isinstance(source, dict):
            tags.extend(_extract_from_mapping(source))
    return _dedupe(tags)


def attach_explicit_diagnostic_tags_v1_1(
    collection: EvidenceCollection,
    bundle: EvidenceInputBundle,
) -> EvidenceCollection:
    tags = explicit_diagnostic_tags(bundle)
    if not tags:
        return collection

    target_mid = str(bundle.micro_skill_id or "").strip()
    for event in collection.evidence_events:
        if (
            event.dimension == "concept"
            and event.result == "negative"
            and (not target_mid or event.target == target_mid)
        ):
            metadata = dict(event.metadata or {})
            existing = _flatten_tags(metadata.get("diagnostic_tags"))
            metadata["diagnostic_tags"] = _dedupe([*existing, *tags])
            event.metadata = metadata

    return collection


__all__ = [
    "explicit_diagnostic_tags",
    "attach_explicit_diagnostic_tags_v1_1",
]
