"""Runtime tests load representative data fixtures, never lesson constants."""

from __future__ import annotations

import copy
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai.evidence_contract import is_question_like
from ai.curriculum_grounding import (
    apply_workflow_outcome,
    current_step_kind,
    initial_learning_state,
    set_vocabulary_state,
)
from ai.practice_template_runtime import evaluate_practice_template_answer
from ai.source_task_validator import evaluate_source_task_answer
from ai.vocabulary_diagnosis import (
    approved_rephrased_prompt,
    build_vocabulary_probe_payload,
    evaluate_vocabulary_probe,
)
from ai.visuals.visual_renderer import create_visual


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = json.loads((ROOT / "tests" / "runtime_contract_fixture.json").read_text(encoding="utf-8"))


class SourceTaskRuntimeTests(unittest.TestCase):
    def source_task(self) -> dict:
        return copy.deepcopy(FIXTURE["source_task"])

    def practice_task(self) -> dict:
        return copy.deepcopy(FIXTURE["practice_task"])

    def workflow(self) -> dict:
        return copy.deepcopy(FIXTURE["workflow"])

    def vocabulary_task(self) -> dict:
        return copy.deepcopy(FIXTURE["vocabulary_task"])

    def test_equivalent_declared_pair_is_partial_evidence(self):
        result = evaluate_source_task_answer(
            source_task=self.source_task(), latest_student_message="4:10"
        )
        self.assertTrue(result["handled"])
        self.assertTrue(result["evidence_is_correct"])
        self.assertFalse(result["task_complete"])
        self.assertEqual(result["answer_status"], "correct_partial")
        self.assertIn("first_to_second", result["matched_relationship_ids"])

    def test_undeclared_pair_is_not_accepted(self):
        result = evaluate_source_task_answer(
            source_task=self.source_task(), latest_student_message="3:7"
        )
        self.assertTrue(result["handled"])
        self.assertFalse(result["evidence_is_correct"])
        self.assertEqual(result["answer_status"], "incorrect")

    def test_complete_labeled_evidence_can_finish_a_contract(self):
        result = evaluate_source_task_answer(
            source_task=self.source_task(),
            latest_student_message=(
                "Part-to-part: first collection to second collection is 2:5, and "
                "second collection to first collection is 5:2. Part-to-whole: first "
                "collection to total is 2:7, and second collection to total is 5:7."
            ),
        )
        self.assertTrue(result["evidence_is_correct"])
        self.assertTrue(result["task_complete"])
        self.assertEqual(result["answer_status"], "complete_correct")

    def test_feedback_is_authored_in_the_contract(self):
        result = evaluate_source_task_answer(
            source_task=self.source_task(), latest_student_message="3:7"
        )
        self.assertEqual(result["feedback"], "Check 3:7 against the declared quantities.")

    def test_practice_template_uses_a_parameterized_contract(self):
        self.assertTrue(evaluate_practice_template_answer(self.practice_task(), "4:10")["correct"])
        self.assertFalse(evaluate_practice_template_answer(self.practice_task(), "3:7")["correct"])

    def test_question_about_a_value_is_not_an_answer_submission(self):
        self.assertTrue(is_question_like("Is 3:7 incorrect?"))
        self.assertTrue(is_question_like("3:7 不对吗？"))
        self.assertTrue(is_question_like("¿Está mal 3:7?"))
        self.assertTrue(is_question_like("¿Es 4:10 correcto?"))
        self.assertFalse(is_question_like("3:7"))

    def test_vocabulary_access_is_a_separate_pre_math_check(self):
        task = self.vocabulary_task()
        probe = build_vocabulary_probe_payload(task)
        self.assertEqual(probe["vocabulary_id"], "TEST.VOC.COMPARE")
        needs_support = evaluate_vocabulary_probe(task, "I only know the first collection")
        self.assertEqual(needs_support["status"], "vocabulary_support_needed")
        access_clear = evaluate_vocabulary_probe(task, "the first collection and second collection")
        self.assertEqual(access_clear["status"], "vocabulary_access_clear")
        self.assertEqual(
            approved_rephrased_prompt(task, "TEST.VOC.COMPARE"),
            "Look at the first collection and the second collection together before writing the relationship.",
        )

    def test_workflow_transition_is_data_authored_not_lesson_authored(self):
        workflow = self.workflow()
        state = initial_learning_state(workflow)
        self.assertEqual(current_step_kind(workflow, state), "attempt")
        state, audit = apply_workflow_outcome(
            workflow=workflow, state=state, outcome="answer_incorrect"
        )
        self.assertTrue(audit["transitioned"])
        self.assertEqual(current_step_kind(workflow, state), "vocabulary_check")
        state = set_vocabulary_state(
            state,
            status="vocabulary_support_needed",
            vocabulary_ids=["TEST.VOC.COMPARE"],
            math_performance="language_barrier_unresolved",
        )
        state, _ = apply_workflow_outcome(
            workflow=workflow, state=state, outcome="vocabulary_support_needed"
        )
        self.assertEqual(current_step_kind(workflow, state), "rephrased_attempt")

    def test_runtime_does_not_ship_a_visual_scoring_selector(self):
        repository = (ROOT / "ai" / "source_task_repository.py").read_text(encoding="utf-8")
        tutor = (ROOT / "ai" / "hints" / "tutor_chain.py").read_text(encoding="utf-8")
        self.assertNotIn("score +=", repository)
        self.assertIn("_validate_llm_curriculum_choices", tutor)
        self.assertIn("selected_visual_id", tutor)

    def test_count_model_uses_only_declared_groups_and_colours(self):
        image = create_visual("curriculum:count_model", FIXTURE["count_model"])
        self.assertIsNotNone(image)
        colors = set(image.get_flattened_data())
        self.assertIn((47, 128, 237), colors)
        self.assertIn((242, 201, 76), colors)

    def test_generic_visual_registry_supports_other_course_representations(self):
        self.assertIsNotNone(create_visual("curriculum:number_line", {
            "title": "Integer line", "parameters": {
                "start": -3, "end": 3, "ticks": [-3, -2, -1, 0, 1, 2, 3],
                "points": [{"value": 2, "label": "P", "color": "#2563EB"}],
            },
        }))
        self.assertIsNotNone(create_visual("curriculum:area_model", {
            "title": "Grid model", "parameters": {
                "rows": 2, "columns": 4, "shaded_cells": [
                    {"row": 0, "column": 0}, {"row": 0, "column": 1},
                    {"row": 1, "column": 0},
                ], "shaded_color": "#60A5FA",
            },
        }))

    def test_runtime_code_has_no_pilot_lesson_or_validator_constants(self):
        runtime = "\n".join(
            path.read_text(encoding="utf-8")
            for folder in (ROOT / "ai", ROOT / "ui")
            for path in folder.rglob("*.py")
        )
        forbidden = (
            "G6.M2.TASK", "R1A", "VR_ORDERED_RATIO", "VR_NUMERIC_FORMULA",
            "VR_CHOICE", "named_ratio_relationships", "blue paint", "yellow paint",
        )
        for value in forbidden:
            self.assertNotIn(value, runtime)

    def test_similar_problem_reads_approved_database_tasks_only(self):
        source = (ROOT / "ui" / "student.py").read_text(encoding="utf-8")
        self.assertIn("_activate_approved_similar_task", source)
        self.assertIn("get_runtime_task_graph", source)
        self.assertIn("similar_task_history", source)
        self.assertNotIn("generate_similar_practice_problem", source)

    def test_unified_catalog_and_general_contract_migration_are_shipped(self):
        catalog_sql = (ROOT / "supabase" / "20260813_unified_runtime_task_catalog.sql").read_text(encoding="utf-8")
        contract_sql = (ROOT / "supabase" / "20260814_generalize_runtime_contracts.sql").read_text(encoding="utf-8")
        repository = (ROOT / "ai" / "source_task_repository.py").read_text(encoding="utf-8")
        self.assertIn("curriculum_runtime_tasks", catalog_sql)
        self.assertIn("curriculum_assessment_item_index", catalog_sql)
        self.assertIn("validation_contract", contract_sql)
        self.assertIn("curriculum_runtime_validation_contracts", contract_sql)
        self.assertIn("curriculum_runtime_tasks", repository)

    def test_curriculum_grounding_schema_and_modules_are_shipped(self):
        workflow_sql = (ROOT / "supabase" / "20260814_curriculum_grounding_workflow.sql").read_text(encoding="utf-8")
        verification_sql = (ROOT / "supabase" / "verify_curriculum_grounding_workflow.sql").read_text(encoding="utf-8")
        self.assertIn("curriculum_instructional_workflows", workflow_sql)
        self.assertIn("curriculum_vocabulary_access_checks", workflow_sql)
        self.assertIn("curriculum_visual_capabilities", workflow_sql)
        self.assertIn("curriculum_student_learning_events", workflow_sql)
        self.assertIn("curriculum_runtime_micro_skill_workflows", workflow_sql)
        self.assertIn("language_and_math_are_separate", verification_sql)


if __name__ == "__main__":
    unittest.main()
