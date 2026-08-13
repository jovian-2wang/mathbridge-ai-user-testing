#!/usr/bin/env python3
"""Database-independent checks for the Grade 6 Module 2 source-task seed."""

from __future__ import annotations

from build_g6m2_source_task_migration import MICRO_SKILLS, TASKS, build_sql


def main() -> int:
    assert len(MICRO_SKILLS) == 4, "Expected exactly four pilot micro-skills"
    assert len(TASKS) == 8, "Expected exactly eight actual source tasks"

    expected = {
        "G6.M2.R1": ["G6.M2.TASK.R1A", "G6.M2.TASK.R1B"],
        "G6.M2.R2": ["G6.M2.TASK.R2A", "G6.M2.TASK.R2B"],
        "G6.M2.R3": ["G6.M2.TASK.R3A", "G6.M2.TASK.R3B"],
        "G6.M2.R4": ["G6.M2.TASK.R4A", "G6.M2.TASK.R4B"],
    }
    observed: dict[str, list[str]] = {}
    for task in TASKS:
        task_id = task["id"]
        skill_id = task["micro_skill_id"]
        observed.setdefault(skill_id, []).append(task_id)
        assert task["student_pages"][0] > 0
        assert task["student_pages"][1] >= task["student_pages"][0]
        assert task["teacher_pages"][1] >= task["teacher_pages"][0]
        assert len(task["hints"]) == 5, f"{task_id} must have five hint levels"
        assert task["evidence"]["rule_id"], f"{task_id} is missing an evidence rule"
        assert task["visual_id"], f"{task_id} is missing an approved visual reference"
        assert task["spec"].get("student_prompt_storage_policy") == (
            "assemble_from_structured_fields_only; do_not_send_the_pdf_to_the_model"
        )
        assert task["spec"].get("source_task_type") == "licensed_textbook_anchor"

    assert observed == expected, "Task-to-skill mapping drifted from the review decision"

    sql = build_sql()
    for required in (
        "create table if not exists public.curriculum_source_tasks",
        "references public.curriculum_sources(source_id)",
        "references public.curriculum_micro_skills(micro_skill_id)",
        "references public.curriculum_visuals(visual_id)",
        "references public.curriculum_source_task_evidence_rules(source_task_id, evidence_rule_id)",
        "create or replace view public.curriculum_runtime_source_tasks",
    ):
        assert required in sql, f"Generated migration is missing {required!r}"

    # The migration may mention legacy student evidence, but never touches the
    # three existing persistence tables used by the app.
    for forbidden in (
        "alter table public.student_profiles",
        "alter table public.student_memory",
        "alter table public.student_sessions",
        "delete from public.student_",
        "update public.student_",
    ):
        assert forbidden not in sql, f"Migration unexpectedly changes {forbidden!r}"

    print("PASS: 8 actual tasks, 4 micro-skills, 40 hints, and all foreign-key graph paths are present.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
