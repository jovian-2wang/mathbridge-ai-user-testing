"""Read-only production readiness audit. Outputs counts, never keys or task text."""
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
parser=argparse.ArgumentParser()
parser.add_argument('--env-file',type=Path)
args=parser.parse_args()
if args.env_file:
    from dotenv import load_dotenv
    load_dotenv(args.env_file,override=True)
from ai.curriculum_repository import _client
client=_client()
report={}
for table,key,prefix in [
    ('curriculum_source_tasks','source_task_id','G6.M1.T2.'),
    ('curriculum_micro_skills','micro_skill_id','M1.T2.'),
    ('curriculum_source_task_hints','source_task_id','G6.M1.T2.'),
    ('curriculum_visuals','visual_id','G6.M1.T2.'),
    ('curriculum_vocabulary','vocabulary_id','G6.M1.T2.'),
    ('curriculum_source_task_evidence_rules','source_task_id','G6.M1.T2.'),
]:
    try:
        cols='teacher_review_status,runtime_enabled'
        if table=='curriculum_source_tasks':cols+=',task_spec'
        rows=client.table(table).select(cols).like(key,prefix+'%').execute().data or []
        report[table]={'imported':len(rows),'released':sum(r.get('teacher_review_status')=='approved' and r.get('runtime_enabled') is True for r in rows)}
        if table=='curriculum_source_tasks':
            report[table]['teacher_review_only']=sum((r.get('task_spec') or {}).get('grading_mode')=='teacher_review_only' for r in rows)
            report[table]['with_validator']=sum(bool((r.get('task_spec') or {}).get('validator') or (r.get('task_spec') or {}).get('validator_spec') or (r.get('task_spec') or {}).get('action_contract')) for r in rows)
    except Exception as exc:
        report[table]={'status':'unavailable','code':str(getattr(exc,'code',type(exc).__name__))}
try:
    result=client.table('curriculum_runtime_source_tasks').select('source_task_id').like('source_task_id','G6.M1.T2.%').execute().data or []
    report['student_visible_topic2_questions']=len({r['source_task_id'] for r in result})
except Exception as exc:
    report['runtime_view']={'status':'unavailable','code':str(getattr(exc,'code',type(exc).__name__))}
try:
    from ai.source_task_repository import get_runtime_source_task_catalog,get_runtime_course_types
    catalog=get_runtime_source_task_catalog()
    types=get_runtime_course_types(catalog)
    report['production_catalog']={'released_questions':len(catalog),'available_problem_types':len(types)}
except Exception as exc:
    report['production_catalog']={'status':'unavailable','error_type':type(exc).__name__}
print(json.dumps(report,indent=2))
