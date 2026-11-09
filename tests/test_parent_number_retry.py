import json
import re
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ui import parent


class ParentNumberRetryTest(unittest.TestCase):
    def test_fill_in_translation_protects_the_whole_expression(self):
        for source_intro, translation, expression in (
            ("Complete the equation", "Completa la ecuación", "2/3 = __/12"),
            ("Complete the fraction", "Completa la fracción", "5/__ = 15/21"),
            ("Complete the ratio", "Completa la proporción", "__:4 = 9:12"),
            ("Complete the operation", "Completa la operacio\u0301n", "8 + __ = 13"),
            ("Find the variable", "Resuelve la ecuación", "x/5 = 6/10"),
            ("Fill in the price", "Completa el precio", "$___"),
        ):
            with self.subTest(expression=expression):
                source = f"{source_intro}: {expression}."
                masked, protected = parent._protect_parent_math(source)
                self.assertEqual(list(protected.values()), [expression])
                candidate = masked.replace(source_intro, translation)
                self.assertEqual(
                    parent._parent_translation_validation_error(source, candidate, "English/Spanish", protected),
                    (f"{translation}: {expression}.", ""),
                )

    def test_translation_must_not_solve_move_or_remove_a_blank(self):
        source = "Fill in the blank: 2/3 = __/12."
        for changed in ("2/3 = 8/12", "2/3 = /12", "2/3 = 12/__", "2/3 = __/10"):
            with self.subTest(changed=changed):
                self.assertFalse(parent._preserves_math_tokens(source, f"Completa: {changed}."))

    def test_variable_next_to_chinese_prose_is_still_math(self):
        self.assertTrue(parent._preserves_math_tokens("Find x/5 = 6/10.", "求x/5 = 6/10。"))
        self.assertFalse(parent._preserves_math_tokens("Find x/5 = 6/10.", "求y/5 = 6/10。"))

    def test_dropped_numeral_is_locked_only_in_the_existing_retry(self):
        source = {
            "note": "Rosa has been explaining Grade 7 math. Encourage Rosa to draw a diagram.",
            "practice": "There are 8 jars.",
        }
        requests = []

        def invoke(messages):
            fields = json.loads(messages[-1].content)
            requests.append(fields)
            names = re.findall(r"⟦MBNAME[^⟧]+⟧", fields["note"])
            if len(requests) == 1:
                self.assertIn("Grade 7", fields["note"])
                grade = "séptimo"
                reply = {"practice": "Hay 8 frascos."}
            else:
                self.assertEqual(set(fields), {"note"})
                grade = re.search(r"⟦MBMATH[^⟧]+⟧", fields["note"]).group() + ".º"
                reply = {}
            reply["note"] = f"{names[0]} explica matemáticas de {grade} grado. Anima a {names[1]} a dibujar."
            return SimpleNamespace(content=json.dumps(reply))

        with patch.dict("os.environ", OPENAI_API_KEY="test"), patch.object(parent, "ChatOpenAI") as llm:
            llm.return_value.invoke.side_effect = invoke
            result = parent._localized_parent_bundle.__wrapped__(
                json.dumps(source), "English/Spanish", student_name="Rosa"
            )
        self.assertEqual(len(requests), 2)
        self.assertEqual(
            parent._selected_parent_text(result["note"], "English/Spanish"),
            "Rosa explica matemáticas de 7.º grado. Anima a Rosa a dibujar.",
        )
        self.assertEqual(parent._selected_parent_text(result["practice"], "English/Spanish"), "Hay 8 frascos.")
