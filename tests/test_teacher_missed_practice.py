import unittest
from unittest.mock import patch
from ai import staar_question_matcher as matcher
from ui import teacher

SKILL = "G6.M2.R1"

def progress():
    return [{"micro_skill_id": SKILL, "label":"Ordered ratios", "evidence_rows":[],
             "evidence_summary":{"incorrect":0}}]

def turn(prompt, grade, parts, time, skill=SKILL):
    return dict(problem_text=prompt, micro_skill_id=skill, grading_outcome=grade,
                part_statuses=parts,timestamp=time)

class MissedPractice(unittest.TestCase):
    def test_only_missed_problem_not_latest_topic(self):
        wrong = turn("Compare the two groups.", "incomplete", ["correct","incorrect"], "1")
        history = [wrong, turn(wrong["problem_text"], "complete", ["correct","correct"], "2"),
                   turn("Find a rate.", "incomplete", ["correct","missing"], "3"),
                   turn("A different skill", "help", ["incorrect"], "4","G6.M1.R1")]
        result = teacher._missed_problems({"signals_history":history}, progress())
        self.assertEqual([(e["prompt"],e["parts"],e["last_correct"]) for e in result],
                         [(wrong["problem_text"],[2],"2")])
        self.assertFalse(teacher._missed_problems({"signals_history":history[2:]},progress()))

    def test_lookup_of_saved_course_task(self):
        p=progress();p[0]["evidence_rows"]=[dict(source_task_id="task",correctness=False,created_at="1")]
        e=teacher._missed_problems({},p,{"task":"Compare two quantities."})[0]
        self.assertEqual(e["prompt"],"Compare two quantities.")
        self.assertEqual(e["skill"],SKILL)

    def test_skill_and_standard_matches_only(self):
        class Query:
            def __init__(self,data): self.data=data
            def select(self,*args): return self
            def eq(self,k,v): self.data=[r for r in self.data if r[k]==v];return self
            def in_(self,k,v): self.data=[r for r in self.data if r[k] in v];return self
            def execute(self): return self
        approved={"teacher_review_status":"approved","runtime_enabled":True,"staar_item_id":"id"}
        class Client:
            def table(self,t):
                if t.endswith("links"):
                    return Query([{**approved,"micro_skill_id":SKILL,"priority":1}])
                return Query([{**approved,"assessment_year":2019,"item_number":3,"grade_level":6}])
        rows=[dict(assessment_year=2019,item_number=3,teks_code="6.8(C)",form_kind="practice"),
              dict(assessment_year=2025,item_number=8,teks_code="6.4(B)",form_kind="online"),
              dict(assessment_year=2021,item_number=3,teks_code="6.8(C)"),
              dict(assessment_year=2022,item_number=8,teks_code="6.4(B)"),
              dict(assessment_year=2019,item_number=3,teks_code="6.4(C)")]
        with patch.object(matcher,"_client",return_value=Client()):
            found=matcher.bank_matches_for_missed_skill(SKILL,["6.4B"],rows)
        self.assertEqual([(r["assessment_year"],r["direct"]) for r in found],
                         [(2019,True),(2022,False),(2025,False)])
