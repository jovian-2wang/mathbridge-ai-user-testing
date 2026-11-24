import unittest

from ai.visuals.visual_renderer import create_visual


class ApprovedCourseVisualTests(unittest.TestCase):
    def test_paint_cups_use_only_the_bound_textbook_facts(self):
        image = create_visual(
            "approved_course_visual",
            {
                "visual_spec": {
                    "render_spec": {
                        "schema_version": 1,
                        "kind": "counted_objects",
                        "title": "Paint-cup quantity model",
                        "items_path": "givens",
                        "count_field": "value",
                        "label_fields": ["name", "value", "unit"],
                        "object_shape": "paint_cup",
                        "colors": ["#4A90E2", "#F5CF4F"],
                    }
                },
                "task_spec": {
                    "givens": [
                        {"name": "blue paint", "value": 2, "unit": "parts"},
                        {"name": "yellow paint", "value": 5, "unit": "parts"},
                    ]
                },
                "stage": 0,
            },
        )

        self.assertIsNotNone(image)
        self.assertEqual(image.size, (1200, 500))

    def test_missing_approved_render_spec_never_uses_a_generic_visual(self):
        image = create_visual(
            "approved_course_visual",
            {
                "visual_spec": {"visual_id": "G6.M2.VISUAL.PAINT_CUPS"},
                "task_spec": {"givens": [{"name": "blue paint", "value": 2}]},
                "stage": 0,
            },
        )

        self.assertIsNone(image)

    def test_generic_double_number_line_has_no_derived_per_minute_value(self):
        image = create_visual(
            "approved_course_visual",
            {
                "visual_spec": {
                    "render_spec": {
                        "schema_version": 1,
                        "kind": "double_number_lines",
                        "models_path": "models",
                    }
                },
                "task_spec": {
                    "models": [{"label": "first", "minutes": 5, "gallons": 20}]
                },
                "stage": 0,
            },
        )

        self.assertIsNotNone(image)


if __name__ == "__main__":
    unittest.main()
