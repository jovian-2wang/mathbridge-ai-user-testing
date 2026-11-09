import json
import re
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ui import parent


class ParentNumberRetryTest(unittest.TestCase):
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
