import unittest
from unittest.mock import patch

from ai.source_task_repository import (
    get_runtime_source_task_graph,
    get_source_task_review_graph,
)


class SourceTaskRepositoryTests(unittest.TestCase):
    @patch("ai.source_task_repository._read_rows")
    def test_runtime_reader_uses_governed_views_and_sorts_hints(self, read_rows):
        def fake_read(table, _columns, **kwargs):
            if table == "curriculum_runtime_source_tasks":
                self.assertEqual(kwargs["micro_skill_id"], "G6.M2.R4")
                self.assertTrue(kwargs["runtime"])
                return [{"source_task_id": "G6.M2.TASK.R4A", "micro_skill_id": "G6.M2.R4", "sequence_in_skill": 1}]
            if table == "curriculum_runtime_source_task_hints":
                return [
                    {"source_task_id": "G6.M2.TASK.R4A", "hint_id": "H3", "level": 3},
                    {"source_task_id": "G6.M2.TASK.R4A", "hint_id": "H1", "level": 1},
                ]
            if table == "curriculum_runtime_source_task_evidence_rules":
                return [{"source_task_id": "G6.M2.TASK.R4A", "evidence_rule_id": "R4A", "rule_spec": {"minimum_evidence": ["visual"]}}]
            if table == "curriculum_runtime_source_task_visuals":
                return [{"source_task_id": "G6.M2.TASK.R4A", "visual_id": "G6.M2.VISUAL.SHOWERHEAD_DNL", "visual_role": "required", "visual_payload": {"renderer": "g6m2_showerhead_double_number_lines"}}]
            return []

        read_rows.side_effect = fake_read
        graph = get_runtime_source_task_graph("G6.M2.R4")

        self.assertEqual(len(graph), 1)
        self.assertEqual([hint["level"] for hint in graph[0]["hints"]], [1, 3])
        self.assertEqual(graph[0]["visuals"][0]["visual_role"], "required")
        self.assertEqual(graph[0]["evidence_rules"][0]["evidence_rule_id"], "R4A")
        queried_tables = [call.args[0] for call in read_rows.call_args_list]
        self.assertIn("curriculum_runtime_source_tasks", queried_tables)
        self.assertNotIn("curriculum_source_tasks", queried_tables)

    @patch("ai.source_task_repository._payload_map", return_value={})
    @patch("ai.source_task_repository._read_rows")
    def test_teacher_reader_can_review_pending_rows_without_exposing_them_to_runtime(self, read_rows, _payload_map):
        def fake_read(table, _columns, **kwargs):
            if table == "curriculum_source_task_micro_skills":
                return [{"source_task_id": "G6.M2.TASK.R1A", "micro_skill_id": "G6.M2.R1", "is_primary": True, "sequence_in_skill": 1}]
            if table == "curriculum_source_tasks":
                return [{"source_task_id": "G6.M2.TASK.R1A", "student_source_id": "G6_R030", "teacher_source_id": "G6_R039", "teacher_review_status": "pending", "runtime_enabled": False}]
            return []

        read_rows.side_effect = fake_read
        graph = get_source_task_review_graph("G6.M2.R1")

        self.assertEqual(len(graph), 1)
        self.assertEqual(graph[0]["teacher_review_status"], "pending")
        self.assertFalse(graph[0]["runtime_enabled"])
        queried_tables = [call.args[0] for call in read_rows.call_args_list]
        self.assertIn("curriculum_source_tasks", queried_tables)
        self.assertNotIn("curriculum_runtime_source_tasks", queried_tables)


if __name__ == "__main__":
    unittest.main()
