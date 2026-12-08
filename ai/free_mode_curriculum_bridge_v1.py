from __future__ import annotations

"""Curriculum bridge for MathBridge Random Mode.

The bridge keeps Random Mode free-form for the student while attaching a
teacher-approved curriculum identity when the match is strong enough.

Important safety boundary:
- exact_task: the free-form problem is the same/strongly equivalent approved
  source task. The approved task may be used for authoritative validation.
- micro_skill: the free-form problem belongs to the same approved micro-skill,
  but it is NOT the approved task. Curriculum vocabulary/concepts/
  misconceptions/prerequisites may ground tutoring, but task-specific answer
  contracts must not be reused.
- untracked: no reliable curriculum match; preserve ordinary Random Mode.

This module never turns on Course Mode and never assigns mastery.

Performance invariant: matching uses the lightweight source-task catalog first;
full runtime graphs are hydrated only for the single selected micro-skill.
"""

import hashlib
import json
import os
import re
import time
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any

import streamlit as st
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from ai.llm_runtime import install_global_llm_queue

# MathBridge's existing llm_runtime protects ChatOpenAI.invoke() globally.
# Install it here as well because this bridge can be imported before
# problem_relationship.py has a chance to install the queue.
install_global_llm_queue()
from ai.source_task_repository import (
    get_runtime_micro_skill,
    get_runtime_micro_skills,
    get_runtime_source_task_catalog,
    get_runtime_source_task_graph,
)
from config import LLM_MODEL


_MATCH_PROMPT = """\
You are the MathBridge Random-Mode curriculum bridge.

Given ONE student-created/free-form math problem and a small catalog of
teacher-approved runtime curriculum skills/tasks, classify the relationship.

Return one of exactly three match types:
1. exact_task
   - Same mathematical quantities/relationships and same requested action as
     one approved source task, allowing harmless wording/story changes.
   - Same topic alone is not enough.
2. micro_skill
   - Not the same task, but the problem clearly practices the same approved
     micro-skill/learning target.
   - Different numbers/story context are allowed.
3. no_match
   - The curriculum catalog does not support a reliable mapping.

High-precision rules:
- Prefer no_match when uncertain.
- Do not solve the problem.
- Do not infer mastery or misconception.
- Never use one task's answer contract to justify a micro_skill match.

Return ONLY valid JSON:
{
  "match_type": "exact_task | micro_skill | no_match",
  "source_task_id": "",
  "micro_skill_id": "",
  "confidence": "high | medium | low",
  "reason": "short reason"
}
"""


def _api_key() -> str:
    value = os.getenv("OPENAI_API_KEY")
    if value:
        return str(value)
    try:
        if "OPENAI_API_KEY" in st.secrets:
            return str(st.secrets.get("OPENAI_API_KEY") or "")
    except Exception:
        pass
    return ""


def _safe_json(raw: str) -> dict[str, Any]:
    text = str(raw or "").strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.I)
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


def _task_match_spec(task: dict[str, Any]) -> dict[str, Any]:
    """Keep matching facts, but omit task answer/validation contracts."""
    spec = task.get("task_spec") if isinstance(task.get("task_spec"), dict) else {}
    safe_keys = (
        "context",
        "givens",
        "base_pair",
        "given_statements",
        "subtasks",
        "graph_sets",
        "required_actions",
        "question",
        "prompt",
    )
    return {key: deepcopy(spec.get(key)) for key in safe_keys if key in spec}


def _micro_skill_payload(micro_skill: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(micro_skill, dict):
        return {}
    allowed = (
        "micro_skill_id",
        "canonical_name",
        "name",
        "label",
        "description",
        "learning_target",
        "grade_level",
        "grade",
        "module_id",
        "module",
        "teks_code",
        "teks",
        "student_expectation",
        "instructional_notes",
    )
    return {
        key: deepcopy(micro_skill.get(key))
        for key in allowed
        if micro_skill.get(key) not in (None, "", [], {})
    }


def _dedupe_records(records: list[dict[str, Any]], id_keys: tuple[str, ...]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen: set[str] = set()
    for item in records:
        if not isinstance(item, dict):
            continue
        key = ""
        for id_key in id_keys:
            value = str(item.get(id_key) or "").strip()
            if value:
                key = f"{id_key}:{value}"
                break
        if not key:
            key = json.dumps(item, ensure_ascii=False, sort_keys=True, default=str)
        if key in seen:
            continue
        seen.add(key)
        out.append(item)
    return out


def _safe_vocabulary(item: dict[str, Any]) -> dict[str, Any]:
    return {
        key: deepcopy(item.get(key))
        for key in (
            "vocabulary_id",
            "canonical_term",
            "term",
            "student_friendly_definition_en",
            "definition",
            "example",
        )
        if item.get(key) not in (None, "", [], {})
    }


def _safe_misconception(item: dict[str, Any]) -> dict[str, Any]:
    # Do not include confirmation contracts/expected answers in micro-skill mode.
    return {
        key: deepcopy(item.get(key))
        for key in (
            "misconception_id",
            "label",
            "name",
            "error_pattern",
            "description",
            "instructional_response",
        )
        if item.get(key) not in (None, "", [], {})
    }


def _safe_prerequisite(item: dict[str, Any]) -> dict[str, Any]:
    return {
        key: deepcopy(item.get(key))
        for key in (
            "prerequisite_id",
            "micro_skill_id",
            "target_micro_skill_id",
            "label",
            "name",
            "description",
            "learning_target",
        )
        if item.get(key) not in (None, "", [], {})
    }


@st.cache_data(ttl=600, show_spinner=False)
def _runtime_catalog_rows() -> list[dict[str, Any]]:
    """One shared approval-gated catalog read for all Free Mode matchers."""
    try:
        return [
            dict(row)
            for row in get_runtime_source_task_catalog()
            if isinstance(row, dict)
        ]
    except Exception as exc:
        print("FREE MODE RUNTIME CATALOG ERROR:", repr(exc), flush=True)
        return []


@st.cache_data(ttl=600, show_spinner=False)
def _cached_runtime_graph(micro_skill_id: str) -> list[dict[str, Any]]:
    """Cache each approved task graph once and share it across both matchers."""
    mid = str(micro_skill_id or "").strip()
    if not mid:
        return []
    try:
        return [
            dict(task)
            for task in get_runtime_source_task_graph(mid)
            if isinstance(task, dict)
        ]
    except Exception as exc:
        print(
            "FREE MODE RUNTIME GRAPH ERROR:",
            mid,
            repr(exc),
            flush=True,
        )
        return []


@st.cache_data(ttl=600, show_spinner=False)
def _cached_runtime_micro_skill(micro_skill_id: str) -> dict[str, Any]:
    mid = str(micro_skill_id or "").strip()
    if not mid:
        return {}
    try:
        value = get_runtime_micro_skill(mid)
        return dict(value) if isinstance(value, dict) else {}
    except Exception:
        return {}


def _runtime_micro_skill_ids() -> list[str]:
    micro_skill_ids: list[str] = []
    for row in _runtime_catalog_rows():
        mid = str(row.get("micro_skill_id") or "").strip()
        if mid and mid not in micro_skill_ids:
            micro_skill_ids.append(mid)
    return micro_skill_ids


def get_shared_runtime_course_tasks() -> list[dict[str, Any]]:
    """Return full approved course tasks from the same cache used by the bridge.

    free_mode_course_visual_matcher_v1 imports this function instead of building
    a second catalog/graph cache of its own. A graph already loaded by the
    curriculum bridge therefore causes zero additional Supabase graph reads.
    """
    tasks: list[dict[str, Any]] = []
    seen: set[str] = set()

    for mid in _runtime_micro_skill_ids():
        for task in _cached_runtime_graph(mid):
            task_id = str(task.get("source_task_id") or "").strip()
            if task_id and task_id not in seen:
                seen.add(task_id)
                tasks.append(dict(task))

    return tasks


@st.cache_data(ttl=600, show_spinner=False)
def _cached_matching_skills(ids: tuple[str, ...]):
    return {row['micro_skill_id']: row for row in get_runtime_micro_skills(ids)}


def _runtime_bridge_catalog_with_timings(
) -> tuple[list[dict[str, Any]], dict[str, float | int]]:
    """Build a lightweight matcher payload from the catalog only.

    Performance invariant:
    - Before matching, do not hydrate every micro-skill graph.
    - Use the approval-gated source-task catalog for routing.
    - Hydrate the full graph only after one micro-skill is selected.
    """
    timings: dict[str, float | int] = {
        "catalog_load": 0.0,
        "graph_build": 0.0,
        "micro_skill_load": 0.0,
        "catalog_payload_build": 0.0,
        "micro_skill_count": 0,
        "task_count": 0,
    }

    t0 = time.perf_counter()
    rows = _runtime_catalog_rows()
    timings["catalog_load"] = time.perf_counter() - t0

    build_started = time.perf_counter()

    selected_mids: list[str] = []
    for row in rows:
        mid = str(row.get("micro_skill_id") or "").strip()
        if mid and mid not in selected_mids:
            selected_mids.append(mid)
            if len(selected_mids) >= 32:
                break

    # One bounded metadata read, never hydrate every task graph before matching.
    t0 = time.perf_counter()
    try:
        skills = _cached_matching_skills(tuple(selected_mids))
    except Exception:
        skills = {}
    timings["micro_skill_load"] = time.perf_counter() - t0
    allowed_mids = set(selected_mids)
    grouped: dict[str, list[dict[str, Any]]] = {
        mid: [] for mid in selected_mids
    }

    for row in rows:
        mid = str(row.get("micro_skill_id") or "").strip()
        if mid not in allowed_mids:
            continue

        grouped[mid].append({
            "source_task_id": row.get("source_task_id"),
            "canonical_title": row.get("canonical_title"),
            "task_summary": row.get("task_summary"),
            "is_primary": bool(row.get("is_primary")),
            "sequence_in_skill": row.get("sequence_in_skill"),
        })

    result: list[dict[str, Any]] = []
    task_count = 0

    for mid in selected_mids:
        compact_tasks = grouped.get(mid, [])[:8]
        if not compact_tasks:
            continue

        skill = skills.get(mid, {})
        result.append({
            "micro_skill_id": mid,
            "learning_target": {key: skill[key] for key in (
                "micro_skill_label", "learning_target_draft", "lesson_title", "topic_title"
            ) if skill.get(key)},
            "tasks": compact_tasks,
        })
        task_count += len(compact_tasks)

    timings["catalog_payload_build"] = time.perf_counter() - build_started
    timings["micro_skill_count"] = len(result)
    timings["task_count"] = task_count

    # Full-graph timings intentionally stay at zero before the matcher.
    return result, timings
def _runtime_bridge_catalog() -> list[dict[str, Any]]:
    """Compatibility wrapper for callers that only need the catalog."""
    catalog, _ = _runtime_bridge_catalog_with_timings()
    return catalog


def _load_full_task(micro_skill_id: str, source_task_id: str) -> dict[str, Any]:
    """Resolve the exact task from the already-cached graph; no DB re-read."""
    if not micro_skill_id or not source_task_id:
        return {}

    return next(
        (
            dict(task)
            for task in _cached_runtime_graph(micro_skill_id)
            if str(task.get("source_task_id") or "").strip() == source_task_id
        ),
        {},
    )


def _build_micro_skill_context(micro_skill_id: str) -> dict[str, Any]:
    """Build curriculum context from the same cached graph used for matching."""
    graph = _cached_runtime_graph(micro_skill_id)
    micro_skill = _cached_runtime_micro_skill(micro_skill_id)

    tasks = [task for task in graph if isinstance(task, dict)]
    vocabulary: list[dict[str, Any]] = []
    misconceptions: list[dict[str, Any]] = []
    prerequisites: list[dict[str, Any]] = []

    for task in tasks:
        vocabulary.extend(
            _safe_vocabulary(item)
            for item in (task.get("vocabulary") or [])
            if isinstance(item, dict)
        )
        misconceptions.extend(
            _safe_misconception(item)
            for item in (task.get("misconceptions") or [])
            if isinstance(item, dict)
        )
        prerequisites.extend(
            _safe_prerequisite(item)
            for item in (task.get("prerequisites") or [])
            if isinstance(item, dict)
        )

    return {
        "micro_skill_id": micro_skill_id,
        "micro_skill": _micro_skill_payload(micro_skill),
        "vocabulary": _dedupe_records(vocabulary, ("vocabulary_id", "canonical_term", "term")),
        "misconceptions": _dedupe_records(misconceptions, ("misconception_id", "error_pattern")),
        "prerequisites": _dedupe_records(prerequisites, ("prerequisite_id", "micro_skill_id", "target_micro_skill_id")),
        "approved_task_titles": [
            {
                "source_task_id": task.get("source_task_id"),
                "canonical_title": task.get("canonical_title"),
                "task_summary": task.get("task_summary"),
            }
            for task in tasks[:8]
        ],
    }

def _problem_fingerprint(problem_text: str) -> str:
    normalized = " ".join(str(problem_text or "").casefold().split())
    if not normalized:
        return ""
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def match_free_mode_problem_to_curriculum(problem_text: str) -> dict[str, Any]:
    """Map one new Random Mode problem to exact task / micro-skill / untracked.

    Timing output observes existing work only. It does not add a database read,
    model call, retry, or curriculum transformation.
    """
    bridge_started = time.perf_counter()
    timing: dict[str, float | int | str] = {
        "catalog_load": 0.0,
        "graph_build": 0.0,
        "micro_skill_load": 0.0,
        "catalog_payload_build": 0.0,
        "matcher_llm": 0.0,
        "exact_task_hydration": 0.0,
        "micro_skill_context": 0.0,
        "result_validation": 0.0,
        "micro_skill_count": 0,
        "task_count": 0,
    }

    def _emit_timing(outcome: str) -> None:
        timing["outcome"] = outcome
        timing["total"] = time.perf_counter() - bridge_started
        print(
            "[FREE_CURRICULUM_BRIDGE_TIMINGS]",
            json.dumps(
                timing,
                ensure_ascii=False,
                default=str,
            ),
            flush=True,
        )

    problem = str(problem_text or "").strip()
    problem_fingerprint = _problem_fingerprint(problem)
    if not problem:
        _emit_timing("empty_problem")
        return {
            "matched": False,
            "match_type": "untracked",
            "confidence": "low",
            "reason": "No problem text.",
            "problem_fingerprint": problem_fingerprint,
        }

    catalog, catalog_timing = _runtime_bridge_catalog_with_timings()
    for key_name, value in catalog_timing.items():
        timing[key_name] = value

    if not catalog:
        _emit_timing("no_catalog")
        return {
            "matched": False,
            "match_type": "untracked",
            "confidence": "low",
            "reason": "No approved runtime curriculum catalog is available.",
            "problem_fingerprint": problem_fingerprint,
        }

    key = _api_key()
    if not key:
        _emit_timing("no_api_key")
        return {
            "matched": False,
            "match_type": "untracked",
            "confidence": "low",
            "reason": "Curriculum bridge matcher unavailable.",
            "problem_fingerprint": problem_fingerprint,
        }

    try:
        llm = ChatOpenAI(
            model=LLM_MODEL,
            temperature=0,
            api_key=key,
            timeout=20,
            max_retries=1,
        )
        t0 = time.perf_counter()
        response = llm.invoke(
            [
                SystemMessage(content=_MATCH_PROMPT),
                HumanMessage(
                    content=json.dumps(
                        {
                            "student_problem": problem,
                            "approved_curriculum": catalog,
                        },
                        ensure_ascii=False,
                        default=str,
                    )
                ),
            ]
        )
        timing["matcher_llm"] = time.perf_counter() - t0
        result = _safe_json(str(response.content))
    except Exception as exc:
        timing["matcher_llm"] = max(
            float(timing["matcher_llm"]),
            time.perf_counter() - t0 if "t0" in locals() else 0.0,
        )
        print("FREE CURRICULUM BRIDGE MATCH ERROR:", repr(exc), flush=True)
        _emit_timing("matcher_error")
        return {
            "matched": False,
            "match_type": "untracked",
            "confidence": "low",
            "reason": f"Curriculum bridge failed safely: {type(exc).__name__}",
            "problem_fingerprint": problem_fingerprint,
        }

    t0 = time.perf_counter()
    match_type = str(result.get("match_type") or "no_match").strip().lower()
    confidence = str(result.get("confidence") or "low").strip().lower()
    micro_skill_id = str(result.get("micro_skill_id") or "").strip()
    source_task_id = str(result.get("source_task_id") or "").strip()
    reason = str(result.get("reason") or "").strip()

    valid_mids = {
        str(item.get("micro_skill_id") or "").strip()
        for item in catalog
    }
    timing["result_validation"] = time.perf_counter() - t0

    if confidence != "high" or match_type not in {"exact_task", "micro_skill"}:
        _emit_timing("untracked_low_confidence")
        return {
            "matched": False,
            "match_type": "untracked",
            "confidence": confidence,
            "reason": reason or "No high-confidence curriculum match.",
            "problem_fingerprint": problem_fingerprint,
        }

    if not micro_skill_id or micro_skill_id not in valid_mids:
        _emit_timing("untracked_invalid_micro_skill")
        return {
            "matched": False,
            "match_type": "untracked",
            "confidence": "low",
            "reason": "Matcher returned a micro-skill outside the approved runtime catalog.",
            "problem_fingerprint": problem_fingerprint,
        }

    if match_type == "exact_task":
        # Hydrate only the selected micro-skill after matching.
        # _load_full_task() warms the per-skill graph cache; building the
        # curriculum context immediately afterwards reuses that same graph.
        t0 = time.perf_counter()
        task = _load_full_task(micro_skill_id, source_task_id)
        selected_graph_elapsed = time.perf_counter() - t0
        timing["exact_task_hydration"] = selected_graph_elapsed
        timing["graph_build"] = selected_graph_elapsed

        if not task:
            _emit_timing("exact_task_not_found")
            return {
                "matched": False,
                "match_type": "untracked",
                "confidence": "low",
                "reason": "Exact-task result was not found in the approved runtime graph.",
                "problem_fingerprint": problem_fingerprint,
            }

        t0 = time.perf_counter()
        curriculum_context = _build_micro_skill_context(micro_skill_id)
        timing["micro_skill_context"] = time.perf_counter() - t0
        _emit_timing("exact_task")
        return {
            "matched": True,
            "match_type": "exact_task",
            "confidence": "high",
            "micro_skill_id": micro_skill_id,
            "source_task_id": source_task_id,
            "task": task,
            "curriculum_context": curriculum_context,
            "reason": reason,
            "problem_fingerprint": problem_fingerprint,
        }

    # micro_skill match: hydrate exactly one selected skill only now.
    t0 = time.perf_counter()
    curriculum_context = _build_micro_skill_context(micro_skill_id)
    selected_context_elapsed = time.perf_counter() - t0
    timing["micro_skill_context"] = selected_context_elapsed
    timing["graph_build"] = selected_context_elapsed
    _emit_timing("micro_skill")
    return {
        "matched": True,
        "match_type": "micro_skill",
        "confidence": "high",
        "micro_skill_id": micro_skill_id,
        "source_task_id": "",
        "task": {},
        "curriculum_context": curriculum_context,
        "reason": reason,
        "problem_fingerprint": problem_fingerprint,
    }


def bridge_tutor_context(
    bridge: dict[str, Any] | None,
    learning_state: dict[str, Any] | None = None,
) -> str:
    """Return a prompt-safe curriculum grounding block for Random Mode."""
    bridge = bridge if isinstance(bridge, dict) else {}
    if not bridge.get("matched"):
        return ""

    match_type = str(bridge.get("match_type") or "").strip()
    payload: dict[str, Any] = {
        "match_type": match_type,
        "confidence": bridge.get("confidence"),
        "micro_skill_id": bridge.get("micro_skill_id"),
        "problem_fingerprint": bridge.get("problem_fingerprint"),
        "curriculum_context": bridge.get("curriculum_context") or {},
        "learning_state": dict(learning_state or {}),
    }

    if match_type == "exact_task":
        task = bridge.get("task") if isinstance(bridge.get("task"), dict) else {}
        payload["exact_source_task"] = {
            "source_task_id": task.get("source_task_id"),
            "micro_skill_id": task.get("micro_skill_id"),
            "canonical_title": task.get("canonical_title"),
            "task_summary": task.get("task_summary"),
            "task_spec": task.get("task_spec") or {},
            "vocabulary": task.get("vocabulary") or [],
            "misconceptions": task.get("misconceptions") or [],
            "prerequisites": task.get("prerequisites") or [],
            "hints": task.get("hints") or [],
        }
        boundary = (
            "This Random Mode problem is a high-confidence exact/strongly-equivalent "
            "approved task. Curriculum records may ground tutoring. Correctness is "
            "authoritative only when the runtime validator is actually invoked. Do not "
            "assign mastery from one response."
        )
    else:
        boundary = (
            "This Random Mode problem maps only to the approved micro-skill, not to an "
            "approved source task. Use the curriculum context for terminology, concept "
            "explanations, likely misconception categories, prerequisites, and hint "
            "grounding. NEVER reuse another task's quantities, final answer, answer_spec, "
            "or validation contract. Treat correctness as soft evidence unless a separate "
            "approved check is administered. Do not assign mastery."
        )

    return (
        "Random Mode curriculum bridge:\n"
        + json.dumps(payload, ensure_ascii=False, default=str)
        + "\n\nBoundary rule: "
        + boundary
    )


def update_bridge_learning_state(
    prior_state: dict[str, Any] | None,
    *,
    bridge: dict[str, Any] | None,
    student_intent: str,
    evidence_signal: str = "unknown",
    validated_correctness: bool | None = None,
    support_used: bool = False,
) -> dict[str, Any]:
    """Accumulate Random Mode curriculum evidence without assigning mastery."""
    bridge = bridge if isinstance(bridge, dict) else {}
    state = dict(prior_state or {})
    if not bridge.get("matched"):
        return state

    micro_skill_id = str(bridge.get("micro_skill_id") or "").strip()
    match_type = str(bridge.get("match_type") or "micro_skill").strip()
    intent = str(student_intent or "").strip().lower()
    signal = str(evidence_signal or "unknown").strip().lower()

    state.setdefault("micro_skill_id", micro_skill_id)
    state["micro_skill_id"] = micro_skill_id
    state["match_type"] = match_type
    state["confidence"] = str(bridge.get("confidence") or "")
    state.setdefault("support_used_count", 0)
    state.setdefault("independent_correct_count", 0)
    state.setdefault("supported_correct_count", 0)
    state.setdefault("incorrect_count", 0)
    state.setdefault("evidence_events", [])
    state["mastery_status"] = "not_assigned"

    # Support must be tracked per problem, not forever per micro-skill.
    # Otherwise one hint on an older Unit Rate problem would make every later
    # independent Unit Rate answer look "supported."
    problem_fingerprint = str(bridge.get("problem_fingerprint") or "").strip()
    previous_problem_fingerprint = str(
        state.get("active_problem_fingerprint") or ""
    ).strip()
    if problem_fingerprint and problem_fingerprint != previous_problem_fingerprint:
        state["active_problem_fingerprint"] = problem_fingerprint
        state["current_problem_support_used"] = False
    else:
        state.setdefault("current_problem_support_used", False)

    support_intents = {
        "request_hint",
        "visual_support",
        "concept_question",
        "language_support",
        "vocabulary_support",
    }
    if support_used or intent in support_intents:
        state["support_used_count"] = int(state.get("support_used_count") or 0) + 1
        state["current_problem_support_used"] = True

    answer_attempt = intent == "answer_attempt"
    strength = "none"
    normalized_signal = "unknown"

    if isinstance(validated_correctness, bool):
        normalized_signal = "correct" if validated_correctness else "incorrect"
        strength = "validated"
    elif signal in {"correct", "incorrect"}:
        normalized_signal = signal
        strength = "soft"

    event: dict[str, Any] | None = None
    if answer_attempt and normalized_signal == "correct":
        had_support = bool(state.get("current_problem_support_used", False))
        if had_support:
            state["supported_correct_count"] = int(state.get("supported_correct_count") or 0) + 1
            state["evidence_state"] = "supported_success"
            state["readiness"] = "supported_evidence"
        else:
            state["independent_correct_count"] = int(state.get("independent_correct_count") or 0) + 1
            state["evidence_state"] = "independent_success_evidence"
            state["readiness"] = "independent_evidence"
        state["independent_check_required"] = True
        event = {
            "type": "answer_attempt",
            "result": "correct",
            "strength": strength,
            "supported": had_support,
        }
    elif answer_attempt and normalized_signal == "incorrect":
        state["incorrect_count"] = int(state.get("incorrect_count") or 0) + 1
        state["evidence_state"] = "possible_difficulty"
        state["readiness"] = "needs_more_evidence"
        state["independent_check_required"] = True
        event = {
            "type": "answer_attempt",
            "result": "incorrect",
            "strength": strength,
            "supported": bool(state.get("current_problem_support_used", False)),
        }
    elif intent in support_intents:
        state["evidence_state"] = state.get("evidence_state") or "collecting_evidence"
        state["readiness"] = state.get("readiness") or "support_in_progress"
        event = {"type": "support_request", "result": intent, "strength": "observed"}
    else:
        state.setdefault("evidence_state", "collecting_evidence")
        state.setdefault("readiness", "collecting_evidence")

    if event:
        event["timestamp"] = datetime.now(timezone.utc).isoformat()
        events = [item for item in state.get("evidence_events", []) if isinstance(item, dict)]
        events.append(event)
        state["evidence_events"] = events[-20:]

    state["last_evidence_signal"] = normalized_signal
    state["last_evidence_strength"] = strength
    state["updated_at"] = datetime.now(timezone.utc).isoformat()
    return state


__all__ = [
    "get_shared_runtime_course_tasks",
    "match_free_mode_problem_to_curriculum",
    "bridge_tutor_context",
    "update_bridge_learning_state",
]
