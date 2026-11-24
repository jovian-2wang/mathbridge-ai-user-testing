"""Real Tutor rubric checks; no student evidence or curriculum writes."""
import copy,json,os,sys
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from dotenv import load_dotenv
load_dotenv(ROOT.parent/'mathbridge-ai-upstream-20261121/.env',override=True)
from ai.hints.tutor_chain import get_tutor_response_payload_with_context
records=json.loads((ROOT/'deliverables/topic2_assessment/assessment_contracts.json').read_text(encoding='utf8'))
row=records[0]
task={'source_task_id':row['source_task_id'],'canonical_title':row['title'],
      'canonical_student_prompt':row['new_spec']['student_prompt'],
      'micro_skill_id':row['micro_skill_id'],'task_spec':row['new_spec'],
      'vocabulary':[],'visuals':[],'hints':[],'evidence_rules':[{'rule_spec':row['rule_spec']}]}
cases=[('correct',
    '1. Sometimes true. An equilateral triangle has 60, 60 and 60 degree angles, but a triangle with 30, 60 and 90 degree angles does not have equal angles. '
    '2. Always true. A triangle is a closed three-sided polygon, with three vertices and one interior angle at each vertex. '
    '3. Sometimes true. Side lengths 3, 3 and 4 form an isosceles triangle with two equal sides, whereas side lengths 3, 4 and 5 form a scalene triangle with no equal sides. '
    '4. Sometimes true. A triangle with angles 90, 60 and 30 degrees is a right triangle, while a triangle with 60, 60 and 60 degree angles has no right angle.'),
    ('incorrect','All four statements are always true. A triangle can have 100, 100 and 100 degree interior angles.')]
report=[]
for name,answer in cases:
    # Bind only the source-checked task; network calls use the real existing
    # Tutor, while unrelated database workflow/micro-skill reads are isolated.
    with patch('ai.hints.tutor_chain.get_runtime_micro_skill',return_value={}), patch('ai.hints.tutor_chain.get_runtime_learning_workflow',return_value={}):
        payload,retrieval=get_tutor_response_payload_with_context(
            user_message=answer,history=[],source_task=copy.deepcopy(task),
            current_problem_text=task['canonical_student_prompt'],response_language='English',
            active_grade_level='6',hint_level=0,learning_state={})
    state=payload.get('learning_state') or retrieval.get('learning_state') or {}
    gap=state.get('gap_summary') or {}
    assert gap,'Tutor did not return action-level evidence'
    if name=='correct':assert gap.get('task_complete'),{k:gap.get(k) for k in ['satisfied_actions','missing_actions','contradicted_actions','ambiguous_actions']}
    else:assert not gap.get('task_complete')
    report.append({'case':name,'task_complete':gap.get('task_complete'),
                   'satisfied_actions':gap.get('satisfied_actions'),
                   'contradicted_actions':gap.get('contradicted_actions')})
(ROOT/'deliverables/topic2_assessment/llm_verification.json').write_text(json.dumps(report,indent=2),encoding='utf8')
print(json.dumps(report))
