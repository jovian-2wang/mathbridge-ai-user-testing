"""Tutor runtime that is governed by one approved source-task graph.

This module deliberately has no curriculum keyword router, generic math answer
evaluator, hard-coded exemplar, or visual planner. The student page must select
(or database-route to) a reviewed source task before this tutor can answer a
curriculum question.
"""

from __future__ import annotations

import json
import os
import re
import time
from typing import Any

from ai.contextualization import (
    build_language_instruction,
    enforce_response_language,
    normalize_language_preference,
)
from ai.source_task_repository import get_runtime_micro_skill
from ai.source_task_validator import evaluate_source_task_answer
from ai.practice_template_runtime import (
    evaluate_practice_template_answer,
    is_practice_template_task,
)
from config import LLM_MODEL, LLM_TEMPERATURE
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI


_SYSTEM = """\
You are MathBridge, a patient Grade 6 tutor.

Profile language instruction:
{language_instruction}

Use only the approved source-task graph below for curriculum knowledge,
vocabulary, examples, misconceptions, quantities, representations, hints, and
answer expectations. Do not create a different math problem. Do not select,
describe, or generate a visual: the UI renders only the graph's approved visual
record. Do not infer mastery; validation and evidence recording are separate.

Current approved hint level: {hint_level}

Give one concise Socratic next step. For an early hint, do not reveal the final
answer. End with one question or concrete next action. Return ONLY valid JSON:
{{"answer": "student-facing response", "student_intent": "learning_support | answer_attempt | language_support | platform_help | general_conversation"}}

{curriculum_context}
"""


def _task_selection_required_payload() -> dict[str, Any]:
    return {
        "answer": (
            "Choose a teacher-approved class task first. That lets the tutor use "
            "the correct curriculum vocabulary, visual, hint ladder, and validator."
        ),
        "student_intent": "curriculum_task_required",
        "needs_visual": False,
        "visual_type": "none",
        "visual_data": {},
        "is_answer_attempt": False,
        "is_correct_answer": False,
        "evidence_is_correct": False,
        "answer_status": "task_not_selected",
        "matched_relationship_ids": [],
        "explanation_quality": "not_yet_validated",
        "should_stop_hinting": False,
    }


def _estimate_hint_level(history: list[dict[str, Any]]) -> int:
    return min(
        sum(1 for message in history if message.get("role") in {"assistant", "ai"}),
        5,
    )


def _source_task_tutor_context(
    source_task: dict[str, Any] | None, hint_level: int
) -> tuple[str, dict[str, Any] | None]:
    if not isinstance(source_task, dict) or not source_task.get("source_task_id"):
        return "", None

    requested_level = min(max(int(hint_level), 0) + 1, 5)
    active_hint = next(
        (
            hint
            for hint in source_task.get("hints") or []
            if isinstance(hint, dict) and int(hint.get("level") or 0) == requested_level
        ),
        None,
    )
    try:
        micro_skill = get_runtime_micro_skill(
            str(source_task.get("micro_skill_id") or "")
        )
    except Exception as exc:
        print("MICRO-SKILL READ ERROR:", repr(exc), flush=True)
        micro_skill = {}
    graph = {
        "source_task_id": source_task.get("source_task_id"),
        "micro_skill_id": source_task.get("micro_skill_id"),
        "micro_skill": micro_skill,
        "title": source_task.get("canonical_title"),
        "summary": source_task.get("task_summary"),
        "task_spec": source_task.get("task_spec") or {},
        "prerequisites": source_task.get("prerequisites") or [],
        "vocabulary": source_task.get("vocabulary") or [],
        "misconceptions": source_task.get("misconceptions") or [],
        "active_hint": active_hint or {},
        "evidence_rules": source_task.get("evidence_rules") or [],
    }
    return (
        "Approved source-task graph:\n"
        f"{json.dumps(graph, ensure_ascii=False)}\n\n"
        "Use only these records. If a needed detail is absent, say that the "
        "teacher-approved task record does not provide it.",
        active_hint if isinstance(active_hint, dict) else None,
    )


def _required_vocabulary_item(source_task: dict[str, Any]) -> dict[str, Any] | None:
    """Read the task's own pre-procedural vocabulary link, if it has one."""
    for item in source_task.get("vocabulary") or []:
        if not isinstance(item, dict):
            continue
        if not item.get("is_required_before_procedural_hint"):
            continue
        term = str(item.get("canonical_term") or item.get("term") or "").strip()
        definition = str(
            item.get("student_friendly_definition_en") or item.get("definition") or ""
        ).strip()
        if term and definition:
            return {"vocabulary_id": item.get("vocabulary_id"), "term": term, "definition": definition}
    return None


def _vocabulary_gate_payload(
    *, source_task: dict[str, Any], hint_level: int, response_language: str | None
) -> dict[str, Any] | None:
    """Use the database vocabulary before a first procedural hint.

    This does not score whether a child has "learned" the word. It simply
    prevents the tutor from jumping past a vocabulary record that the teacher
    explicitly marked as required before procedural support.
    """
    if int(hint_level) != 0:
        return None
    vocabulary = _required_vocabulary_item(source_task)
    if not vocabulary:
        return None
    answer = (
        f"Before the next task hint, use this approved task word: "
        f"{vocabulary['term']}. {vocabulary['definition']} "
        "Which quantities in this task does that word help you compare?"
    )
    return {
        "answer": enforce_response_language(
            answer, response_language, context_note="source-task vocabulary support"
        ),
        "student_intent": "vocabulary_support",
        "needs_visual": False,
        "visual_type": "none",
        "visual_data": {},
        "is_answer_attempt": False,
        "is_correct_answer": False,
        "evidence_is_correct": False,
        "answer_status": "vocabulary_support",
        "matched_relationship_ids": [],
        "explanation_quality": "not_yet_validated",
        "vocabulary_id": vocabulary.get("vocabulary_id"),
        "should_stop_hinting": False,
    }


def _misconception_check(source_task: dict[str, Any]) -> dict[str, str] | None:
    """Return an authored diagnostic check, never an LLM-inferred label."""
    candidates = [
        item
        for item in source_task.get("misconceptions") or []
        if isinstance(item, dict) and str(item.get("confirm_question") or "").strip()
    ]
    if not candidates:
        return None
    selected = next(
        (item for item in candidates if item.get("confirmation_required")), candidates[0]
    )
    return {
        "misconception_id": str(selected.get("misconception_id") or ""),
        "error_pattern": str(selected.get("error_pattern") or "").strip(),
        "confirm_question": str(selected.get("confirm_question") or "").strip(),
    }


def _build_messages(
    *,
    user_message: str,
    history: list[dict[str, Any]],
    curriculum_context: str,
    hint_level: int,
    contextualization_context: str,
    response_language: str | None,
) -> list[Any]:
    language_mode = normalize_language_preference(response_language)
    context = curriculum_context
    if contextualization_context:
        context += "\n\nLearner-profile wording notes (do not alter task facts):\n" + contextualization_context
    system = _SYSTEM.format(
        language_instruction=build_language_instruction(language_mode),
        hint_level=min(max(int(hint_level), 0), 5),
        curriculum_context=context,
    )
    messages: list[Any] = [SystemMessage(content=system)]
    for message in history:
        content = str(message.get("content") or "")
        if message.get("role") == "user":
            messages.append(HumanMessage(content=content))
        elif content:
            messages.append(AIMessage(content=content))
    messages.append(HumanMessage(content=user_message))
    return messages


def _parse_json_response(raw_content: Any) -> dict[str, Any]:
    raw = str(raw_content or "").strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.IGNORECASE)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        first, last = cleaned.find("{"), cleaned.rfind("}")
        try:
            parsed = json.loads(cleaned[first:last + 1]) if first >= 0 and last > first else {}
        except json.JSONDecodeError:
            parsed = {}
    if not isinstance(parsed, dict):
        parsed = {}
    answer = str(parsed.get("answer") or raw).strip()
    if not answer:
        answer = "Read the approved task information, then state one quantity or relationship you notice."
    return {
        "answer": answer,
        "student_intent": str(parsed.get("student_intent") or "learning_support"),
        "needs_visual": False,
        "visual_type": "none",
        "visual_data": {},
        "is_answer_attempt": False,
        "is_correct_answer": False,
        "evidence_is_correct": False,
        "answer_status": "not_yet_validated",
        "matched_relationship_ids": [],
        "explanation_quality": "not_yet_validated",
        "should_stop_hinting": False,
    }


def get_tutor_response_payload_with_context(
    user_message: str,
    history: list[dict[str, Any]],
    hint_level: int | None = None,
    current_problem_text: str | None = None,
    force_answer_attempt: bool = False,
    contextualization_context: str = "",
    response_language: str | None = None,
    source_task: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Return a tutor response from the one approved source-task graph only."""
    started = time.perf_counter()
    if not source_task:
        payload = _task_selection_required_payload()
        payload["_timings"] = {
            "source_task_required": 1.0,
            "tutor_llm": 0.0,
            "total": time.perf_counter() - started,
        }
        return payload, {
            "context": "",
            "matches": [],
            "retrieval_method": "approved_source_task_required",
        }

    level = _estimate_hint_level(history) if hint_level is None else min(max(int(hint_level), 0), 5)
    source_context, active_hint = _source_task_tutor_context(source_task, level)
    retrieval = {
        "context": source_context,
        "matches": [],
        "retrieval_method": "approved_source_task_graph",
        "source_task_id": source_task.get("source_task_id"),
        "source_task_hint_id": (active_hint or {}).get("hint_id"),
        "source_task": source_task,
    }

    validator_started = time.perf_counter()
    practice_validation = None
    if is_practice_template_task(source_task):
        practice_validation = evaluate_practice_template_answer(source_task, str(user_message))
        check = {"handled": bool(practice_validation.get("handled"))}
    else:
        check = evaluate_source_task_answer(
            source_task=source_task, latest_student_message=str(user_message)
        )
    validator_seconds = time.perf_counter() - validator_started
    if practice_validation and check.get("handled"):
        correct = bool(practice_validation.get("correct"))
        misconception = practice_validation.get("misconception")
        misconception = misconception if isinstance(misconception, dict) else {}
        answer = (
            "Correct. Your answer matches this approved practice instance."
            if correct
            else "That answer does not match this approved practice instance. Try the next approved hint."
        )
        if not correct and misconception.get("confirm_question"):
            answer += "\n\n" + str(misconception["confirm_question"])
        payload = {
            "answer": enforce_response_language(answer, response_language, context_note="practice-template validation"),
            "student_intent": "answer_attempt",
            "needs_visual": False,
            "visual_type": "none",
            "visual_data": {},
            "is_answer_attempt": True,
            "is_correct_answer": correct,
            "evidence_is_correct": correct,
            "answer_status": "complete_correct" if correct else "incorrect",
            "matched_relationship_ids": [],
            "explanation_quality": "deterministic_practice_validation",
            "misconception_id": misconception.get("misconception_id"),
            "misconception_check": misconception,
            "source_task_evaluation": True,
            "practice_template_validation": practice_validation,
            "should_stop_hinting": correct,
            "_timings": {
                "practice_template_validator": validator_seconds,
                "tutor_llm": 0.0,
                "total": time.perf_counter() - started,
            },
        }
        retrieval.update({
            "retrieval_method": "approved_practice_template_validator",
            "answer_status": payload["answer_status"],
        })
        return payload, retrieval
    if check.get("handled"):
        task_check = (
            _misconception_check(source_task)
            if str(check.get("answer_status") or "") == "incorrect"
            else None
        )
        feedback = str(check.get("feedback") or "")
        if task_check and task_check.get("confirm_question"):
            feedback += "\n\n" + task_check["confirm_question"]
        payload = {
            "answer": enforce_response_language(
                feedback,
                response_language,
                context_note="source-task validation",
            ),
            "student_intent": "answer_attempt",
            "needs_visual": False,
            "visual_type": "none",
            "visual_data": {},
            "is_answer_attempt": bool(check.get("is_answer_attempt")),
            "is_correct_answer": bool(check.get("task_complete")),
            "evidence_is_correct": bool(check.get("evidence_is_correct")),
            "answer_status": str(check.get("answer_status") or "not_yet_validated"),
            "matched_relationship_ids": list(check.get("matched_relationship_ids") or []),
            "explanation_quality": str(check.get("explanation_quality") or "not_yet_validated"),
            "misconception_id": task_check.get("misconception_id") if task_check else None,
            "misconception_check": task_check or {},
            "source_task_evaluation": True,
            "should_stop_hinting": bool(check.get("task_complete")),
            "_timings": {
                "source_task_validator": validator_seconds,
                "tutor_llm": 0.0,
                "total": time.perf_counter() - started,
            },
        }
        retrieval["retrieval_method"] = "reviewed_source_task_validator"
        retrieval["answer_status"] = payload["answer_status"]
        return payload, retrieval

    vocabulary_payload = _vocabulary_gate_payload(
        source_task=source_task,
        hint_level=level,
        response_language=response_language,
    )
    if vocabulary_payload:
        vocabulary_payload["_timings"] = {
            "source_task_validator": validator_seconds,
            "source_task_vocabulary": 1.0,
            "tutor_llm": 0.0,
            "total": time.perf_counter() - started,
        }
        retrieval["retrieval_method"] = "approved_source_task_vocabulary"
        retrieval["vocabulary_id"] = vocabulary_payload.get("vocabulary_id")
        return vocabulary_payload, retrieval

    llm_started = time.perf_counter()
    llm = ChatOpenAI(
        model=LLM_MODEL,
        temperature=LLM_TEMPERATURE,
        api_key=os.getenv("OPENAI_API_KEY"),
    )
    raw = llm.invoke(
        _build_messages(
            user_message=user_message,
            history=history,
            curriculum_context=source_context,
            hint_level=level,
            contextualization_context=contextualization_context,
            response_language=response_language,
        )
    ).content
    payload = _parse_json_response(raw)
    payload["answer"] = enforce_response_language(
        payload["answer"], response_language, context_note="source-task tutoring"
    )
    payload["_timings"] = {
        "source_task_validator": validator_seconds,
        "tutor_llm": time.perf_counter() - llm_started,
        "total": time.perf_counter() - started,
    }
    return payload, retrieval


def get_tutor_response_with_context(
    user_input: str, chat_history: list[dict[str, Any]] | None = None
) -> str:
    payload, _ = get_tutor_response_payload_with_context(user_input, chat_history or [])
    return str(payload.get("answer") or "")


def get_tutor_response(
    user_input: str, chat_history: list[dict[str, Any]] | None = None
) -> str:
    return get_tutor_response_with_context(user_input, chat_history)
