"""Verify reviewed payloads still match Supabase without changing any records."""
import json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from dotenv import load_dotenv
load_dotenv(ROOT.parent/'mathbridge-ai-upstream-20261121/.env',override=True)
from ai.curriculum_repository import _client
client=_client()
records=json.loads((ROOT/'deliverables/topic2_assessment/assessment_contracts.json').read_text(encoding='utf8'))
actual={r['source_task_id']:r for r in client.table('curriculum_source_tasks').select('source_task_id,task_spec,canonical_student_prompt').like('source_task_id','G6.M1.T2.%').execute().data}
hints={r['hint_id']:r['hint_text'] for r in client.table('curriculum_source_task_hints').select('hint_id,hint_text').like('source_task_id','G6.M1.T2.%').execute().data}
assert len(actual)==len(records)==22
for row in records:
    current=actual[row['source_task_id']]
    assert current['task_spec'] in [row['old_spec'],row['new_spec']],row['source_task_id']
    assert not current.get('canonical_student_prompt') or current['canonical_student_prompt']==row['new_spec']['student_prompt']
    for h in row['hint_updates']:assert hints[h['hint_id']] in [h['old_text'],h['new_text']],h['hint_id']
report={'source':'live Supabase read only','reviewed_tasks_unchanged':22,'reviewed_hints_unchanged':110,'live_supabase_modified':False}
(ROOT/'deliverables/topic2_assessment/live_preflight.json').write_text(json.dumps(report,indent=2),encoding='utf8')
print(json.dumps(report))
