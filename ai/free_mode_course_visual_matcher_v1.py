from __future__ import annotations

"""High-precision Free Mode -> approved course task matcher.

Purpose:
- Before Free Mode invents a new visual, check whether the student's current
  problem is actually the same mathematical task as one of the approved,
  runtime-enabled course source tasks.
- If yes, return that existing task graph so its Visual Contract owns the
  visual semantics and timing.
- If no exact/strongly-equivalent task is found, return no match.

This module does NOT:
- activate Course Mode,
- validate the student's answer,
- diagnose a misconception,
- choose a representation,
- modify the course task,
- match merely because two problems share a broad topic.
"""

import json
import os
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from config import LLM_MODEL
from ai.free_mode_curriculum_bridge_v1 import (
    get_shared_runtime_course_tasks,
)


_MATCH_PROMPT = """\
You are the MathBridge approved course-task matcher.

Given ONE free-mode student math problem and a small list of teacher-approved,
runtime-enabled course source tasks, determine whether the student's problem is
the SAME mathematical task as one source task, possibly with harmless wording
differences.

High-precision rule:
- Match only when the mathematical quantities, requested relationship/action,
  and problem structure are the same or clearly equivalent.
- A personalized story-context rewrite can still match if the mathematics was
  preserved.
- Same topic, same grade, or same micro-skill alone is NOT enough.
- A problem that merely resembles a course problem must return no_match.
- When uncertain, return no_match.
- Never choose a visual or solve the problem.

Return ONLY valid JSON:
{
  "status": "match | no_match",
  "source_task_id": "",
  "confidence": "high | medium | low",
  "reason": "short matching reason"
}
"""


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


def _runtime_tasks() -> list[dict[str, Any]]:
    """Reuse the curriculum bridge's shared runtime task cache.

    This intentionally has no independent Streamlit cache or repository reads.
    Both Free Mode curriculum matching and course-visual matching now resolve
    from the same cached approved task graphs.
    """
    return get_shared_runtime_course_tasks()


def _candidate_payload(task: dict[str, Any]) -> dict[str, Any]:
    return {
        "source_task_id": task.get("source_task_id"),
        "micro_skill_id": task.get("micro_skill_id"),
        "canonical_title": task.get("canonical_title"),
        "task_summary": task.get("task_summary"),
        "task_spec": task.get("task_spec") or {},
    }


def find_matching_runtime_course_task(
    problem_text: str,
) -> dict[str, Any]:
    """Return one strongly matched approved task graph, or no match.

    Only HIGH-confidence matches are accepted because a false positive would
    allow the wrong course Visual Contract to own the student's free-mode turn.
    """
    problem = str(problem_text or "").strip()
    if not problem:
        return {
            "matched": False,
            "task": {},
            "confidence": "low",
            "reason": "No problem text.",
        }

    tasks = _runtime_tasks()
    if not tasks:
        return {
            "matched": False,
            "task": {},
            "confidence": "low",
            "reason": "No approved runtime course tasks available.",
        }

    if not os.getenv("OPENAI_API_KEY"):
        return {
            "matched": False,
            "task": {},
            "confidence": "low",
            "reason": "Course-task matcher unavailable.",
        }

    # The runtime catalog is intentionally small. Keep this call bounded even
    # as the approved catalog grows.
    candidates = [_candidate_payload(task) for task in tasks[:24]]

    try:
        llm = ChatOpenAI(
            model=LLM_MODEL,
            temperature=0,
            api_key=os.getenv("OPENAI_API_KEY"),
            timeout=15,
            max_retries=1,
        )
        response = llm.invoke([
            SystemMessage(content=_MATCH_PROMPT),
            HumanMessage(content=json.dumps(
                {
                    "student_problem": problem,
                    "approved_course_tasks": candidates,
                },
                ensure_ascii=False,
                default=str,
            )),
        ])
        result = _safe_json(str(response.content))
    except Exception as exc:
        return {
            "matched": False,
            "task": {},
            "confidence": "low",
            "reason": f"Course-task matcher failed safely: {type(exc).__name__}",
        }

    status = str(result.get("status") or "no_match").strip().lower()
    confidence = str(result.get("confidence") or "low").strip().lower()
    selected_id = str(result.get("source_task_id") or "").strip()

    # High precision: medium/low falls through to the non-course visual path.
    if status != "match" or confidence != "high" or not selected_id:
        return {
            "matched": False,
            "task": {},
            "confidence": confidence,
            "reason": str(result.get("reason") or "No strong course-task match.").strip(),
        }

    selected = next(
        (
            task for task in tasks
            if str(task.get("source_task_id") or "").strip() == selected_id
        ),
        None,
    )

    if not isinstance(selected, dict):
        return {
            "matched": False,
            "task": {},
            "confidence": "low",
            "reason": "Matcher returned a task outside the approved runtime catalog.",
        }

    return {
        "matched": True,
        "task": selected,
        "source_task_id": selected_id,
        "confidence": confidence,
        "reason": str(result.get("reason") or "").strip(),
    }


__all__ = ["find_matching_runtime_course_task"]
