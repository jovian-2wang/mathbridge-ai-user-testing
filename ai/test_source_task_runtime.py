from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from ai.source_task_validator import evaluate_source_task_answer
from ai.practice_template_runtime import evaluate_practice_template_answer
from ai.visual_renderer import create_visual


R1A = {
    "source_task_id": "G6.M2.TASK.R1A",
    "evidence_rules": [
        {
            "rule_spec": {
                "validator": {
                    "validator_type": "named_ratio_relationships",
                    "relationships": [
                        {
                            "id": "blue_to_yellow",
                            "student_label": "blue paint to yellow paint",
                            "expected_ratio": [2, 5],
                        },
                        {
                            "id": "yellow_to_blue",
                            "student_label": "yellow paint to blue paint",
                            "expected_ratio": [5, 2],
                        },
                        {
                            "id": "blue_to_total",
                            "student_label": "blue paint to total paint",
                            "expected_ratio": [2, 7],
                        },
                        {
                            "id": "yellow_to_total",
                            "student_label": "yellow paint to total paint",
                            "expected_ratio": [5, 7],
                        },
                    ],
                    "completion": {
                        "required_relationship_ids": [
                            "blue_to_yellow",
                            "yellow_to_blue",
                            "blue_to_total",
                            "yellow_to_total",
                        ],
                        "labels_required": True,
                        "required_label_words": ["blue", "yellow", "total"],
                        "relationship_type_words_required": True,
                        "required_relationship_type_words": [
                            "part-to-part",
                            "part-to-whole",
                        ],
                    },
                    "feedback": {
                        "incorrect": "Check {submitted} against the named quantities in this task.",
                        "complete": "All approved relationships and labels are present.",
                        "equivalent_note": "{submitted} is equivalent to {expected}.",
                        "missing_labels": "Add the labels from this task.",
                        "missing_relationships": "Add one of: {missing_labels}.",
                        "missing_relationship_types": "Add the required relationship types.",
                        "next_explanation": "Explain the comparison.",
                        "correct_partial": "Accepted {submitted} for {relationship_label}. {equivalent_note} {next_step}",
                    },
                }
            }
        }
    ],
}

PRACTICE_RATIO = {
    "task_kind": "practice_template",
    "question_template_id": "G6M2R1.Q01",
    "practice_template": {
        "answer_spec": {
            "validator_rule_id": "VR_ORDERED_RATIO",
            "numerator_param": "blue",
            "denominator_param": "yellow",
        },
    },
    "practice_instance": {
        "parameters": {"blue": 2, "yellow": 5},
        "options": [],
        "misconception_signals": [{
            "misconception_id": "G6.M2.MIS.RATIO_ORDER",
            "confirm_question": "Which named quantity belongs first?",
        }],
    },
}


class SourceTaskRuntimeTests(unittest.TestCase):
    def test_equivalent_part_to_part_ratio_is_valid_partial_evidence(self):
        result = evaluate_source_task_answer(
            source_task=R1A,
            latest_student_message="4:10",
        )
        self.assertTrue(result["handled"])
        self.assertTrue(result["evidence_is_correct"])
        self.assertFalse(result["task_complete"])
        self.assertEqual(result["answer_status"], "correct_partial")
        self.assertIn("blue_to_yellow", result["matched_relationship_ids"])

    def test_wrong_ratio_is_not_accepted_from_the_visual(self):
        result = evaluate_source_task_answer(
            source_task=R1A,
            latest_student_message="3:7",
        )
        self.assertTrue(result["handled"])
        self.assertFalse(result["evidence_is_correct"])
        self.assertEqual(result["answer_status"], "incorrect")

    def test_complete_labeled_response_can_finish_the_task(self):
        result = evaluate_source_task_answer(
            source_task=R1A,
            latest_student_message=(
                "Part-to-part: blue paint to yellow paint is 2:5, and yellow paint "
                "to blue paint is 5:2. Part-to-whole: blue paint to total is 2:7, "
                "and yellow paint to total is 5:7."
            ),
        )
        self.assertTrue(result["evidence_is_correct"])
        self.assertTrue(result["task_complete"])
        self.assertEqual(result["answer_status"], "complete_correct")

    def test_named_count_model_uses_the_approved_colors(self):
        image = create_visual(
            "source_task_count_model",
            {
                "title": "Paint-cup quantity model",
                "instruction": "Approved instruction from the visual record.",
                "item_shape": "cup",
                "groups": [
                    {"label": "blue paint", "count": 2, "color": "#2F80ED"},
                    {"label": "yellow paint", "count": 5, "color": "#F2C94C"},
                ],
            },
        )
        self.assertIsNotNone(image)
        colors = set(image.get_flattened_data())
        self.assertIn((47, 128, 237), colors)
        self.assertIn((242, 201, 76), colors)

    def test_validator_feedback_is_authored_in_the_rule_record(self):
        result = evaluate_source_task_answer(
            source_task=R1A,
            latest_student_message="3:7",
        )
        self.assertEqual(
            result["feedback"],
            "Check 3:7 against the named quantities in this task.",
        )

    def test_practice_template_uses_its_database_validator_for_equivalence(self):
        self.assertTrue(
            evaluate_practice_template_answer(PRACTICE_RATIO, "4:10")["correct"]
        )
        self.assertFalse(
            evaluate_practice_template_answer(PRACTICE_RATIO, "3:7")["correct"]
        )

    def test_practice_ratio_table_uses_database_labels_and_values(self):
        image = create_visual(
            "source_task_ratio_table",
            {
                "title": "Approved ratio table",
                "parameters": {
                    "top_label": "blue beads",
                    "bottom_label": "red beads",
                    "top_values": ["12"],
                    "bottom_values": ["8"],
                },
            },
        )
        self.assertIsNotNone(image)

    def test_runtime_modules_do_not_import_retired_course_engines(self):
        root = Path(__file__).resolve().parents[1]
        source = (root / "ui" / "student.py").read_text(encoding="utf-8")
        tutor = (root / "ai" / "tutor_chain.py").read_text(encoding="utf-8")
        retired = (
            "ai.grounding_agent",
            "ai.signals",
            "ai.practice_generator",
            "ai.diagnostic_agent",
            "visual_planner",
            "deterministic_visuals",
            "evaluate_student_answer",
            "retrieve_curriculum_context",
        )
        for name in retired:
            self.assertNotIn(name, source + tutor)

    def test_similar_problem_control_uses_only_approved_database_tasks(self):
        source = (
            Path(__file__).resolve().parents[1] / "ui" / "student.py"
        ).read_text(encoding="utf-8")
        self.assertIn("_activate_approved_similar_task", source)
        self.assertIn("get_runtime_task_graph", source)
        self.assertNotIn("generate_similar_practice_problem", source)


if __name__ == "__main__":
    unittest.main()
