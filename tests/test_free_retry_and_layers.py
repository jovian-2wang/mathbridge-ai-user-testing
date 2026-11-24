import json
import unittest
from unittest.mock import Mock, patch
from xml.etree import ElementTree as ET

from ai.evidence_contract import free_attempt_state, free_retry_focus
from ai.hints.tutor_chain import get_tutor_response_payload_with_context
from ai.visuals.visual_planner import validate_visual_candidate


class RetryTests(unittest.TestCase):
    def test_wrong_work_uses_current_bilingual_hint_and_its_actual_focus(self):
        problem = "A ribbon costs $8 per meter. What do five meters cost?"
        submitted = "My answer is 13 dollars because I added the numbers."
        report = {"action": "answer", "parts": [problem],
                  "updates": [{"part": 1, "quote": "13", "verdict": "incorrect"}],
                  "next_focus": {"kind": "part", "part": 1}}
        answer = {"explanation": {"en": "Adding the price and the length mixes different units.",
                                  "zh": "相加会把单价和长度这两种量混在一起。"},
                  "question": {"en": "What is the cost of five equal lengths?",
                               "zh": "五段等长丝带共多少钱？"}}
        wire = json.dumps({"free_turn": report, "answer": answer, "visual_output": {},
                           "student_intent": "answer_attempt", "subject_domain": "math"})
        with patch('ai.hints.tutor_chain.ChatOpenAI') as model, patch('ai.hints.tutor_chain.textbook_hint_references', return_value=[]):
            model.return_value.invoke.return_value = Mock(content=wire, response_metadata={})
            payload, _ = get_tutor_response_payload_with_context(
                submitted, [], response_language="English/Chinese", current_problem_text=problem,
                support_request_context={"free_grading": {"previous": {}}})
            model.return_value.invoke.assert_called_once()
        self.assertEqual(payload["free_grade_outcome"], "incomplete")
        self.assertIn(answer["explanation"]["en"], payload["answer"])
        self.assertIn(answer["question"]["zh"], payload["answer"])
        self.assertEqual(payload["free_grade_state"]["focus"], report["next_focus"])
        state, outcome = free_attempt_state(problem, payload["free_grade_state"],
            {"action":"answer", "updates":[{"part":1,"quote":"40","verdict":"correct"}]}, "40")
        self.assertEqual(outcome, "complete")

    def test_no_hint_for_wrong_part_disputed_step_or_overridden_arithmetic(self):
        report = {"next_focus":{"part":1,"kind":"step"}, "action":"answer", "retry_text":"some hint",
                  "updates":[{"part":1,"quote":"19","verdict":"incorrect"}]}
        state = {"focus":{"part":1,"kind":"step"}, "parts":[{"prompt":"7 + 9","status":"incorrect",
                                                             "quote":"19","literal_task":True}]}
        self.assertFalse(free_retry_focus(state, "incomplete", report, "19"))
        state["parts"][0]["literal_task"] = False
        self.assertFalse(free_retry_focus(state, "incomplete", report, "12"))
        report["next_focus"]["part"] = 2
        self.assertFalse(free_retry_focus(state, "incomplete", report, "19"))
        report.update(action="step", step_verdict="correct", next_focus={"part":1,"kind":"step"})
        state["step_status"] = "incorrect"
        self.assertFalse(free_retry_focus(state, "step", report, "19"))


class LayerTests(unittest.TestCase):
    def draw(self, count, points, height=90):
        svg = (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 300">'
               f'<g data-layer-count="{count}" data-stack-height="{height}">'
               f'<polygon points="{points}" fill="#ACCCDD" stroke="#123456"/></g>'
               f'<text x="18" y="14">given length</text></svg>')
        return validate_visual_candidate({"show_visual":True, "svg":svg})

    def test_visible_faces_have_exactly_n_equal_intervals_in_either_winding(self):
        shapes = ("80,90 220,90 255,60 115,60", "115,60 255,60 220,90 80,90")
        for count in (1, 3, 5, 8):
            for points in shapes:
                with self.subTest(count=count, points=points):
                    plan = self.draw(count, points)
                    root = ET.fromstring(plan["visual_data"]["svg"])
                    sides = root.find(".//{*}g[@data-layer-sides]")
                    faces = sides.findall("{*}polygon")
                    self.assertEqual(len(faces), 2)
                    for face in faces:
                        ax,ay = map(float, face.get("points").split()[0].split(","))
                        bx,by = map(float, face.get("points").split()[1].split(","))
                        lines = [el for el in sides.findall("{*}line") if
                                 (float(el.get("x1")), float(el.get("x2"))) == (ax, bx)]
                        self.assertEqual(len(lines), count - 1)
                        for i, line in enumerate(lines, 1):
                            self.assertAlmostEqual(float(line.get("y1")), ay + 90*i/count)
                            self.assertAlmostEqual(float(line.get("y2")), by + 90*i/count)
                    self.assertEqual(root.find("{*}text").text, "given length")

    def test_incomplete_stack_never_appears_as_one_surface(self):
        for count, height, points in [(0,90,"80,90 220,90 255,60 115,60"),
                                      (4,600,"80,90 220,90 255,60 115,60"),
                                      (2,80,"80,90 220,90 115,60 255,60")]:
            self.assertFalse(self.draw(count, points, height)["needs_visual"])

    def test_grid_counts_cells_along_each_projected_edge(self):
        for columns, rows, layers in [(6,4,3), (7,2,5), (1,5,2)]:
            spec = {"kind":"prism_layers", "target_id":"solid", "count":layers, "height":90,
                    "top_grid":{"along_first_edge":columns, "along_second_edge":rows}}
            plan = validate_visual_candidate({"show_visual":True, "local_geometry":[spec],
                "svg":'<svg viewBox="0 0 400 300"><g id="solid"><polygon fill="#bedaff" '
                      'stroke="#27364a" points="80,90 220,90 255,60 115,60"/></g></svg>'})
            root = ET.fromstring(plan["visual_data"]["svg"])
            grid = root.find(".//{*}g[@data-layer-grid]")
            self.assertIsNotNone(grid)
            lines = grid.findall("{*}line")
            rows_drawn = [line for line in lines if line.get("y1") == line.get("y2")]
            self.assertEqual(len(rows_drawn)+1, rows)
            self.assertEqual(len(lines)-len(rows_drawn)+1, columns)
            sides = root.find(".//{*}g[@data-layer-sides]")
            self.assertEqual(len(sides.findall("{*}line")), 2*(layers-1))
