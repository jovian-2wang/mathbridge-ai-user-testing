"""Read-only check of course originals and the Topic 2 reference-flow opt-in."""
import argparse,hashlib,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
p=argparse.ArgumentParser();p.add_argument('--env-file',type=Path,required=True);args=p.parse_args()
from dotenv import load_dotenv
load_dotenv(args.env_file,override=True)
from ai.curriculum_repository import _client
from ai.visuals.approved_visual_runtime_v1_1 import execute_task_asset_only_v1_1
from ai.visuals.course_reference_flow import course_reference_flow_enabled
c=_client()
tasks=c.table('curriculum_runtime_source_tasks').select('source_task_id,task_spec').like('source_task_id','G6.M1.T2.%').execute().data
visuals=c.table('curriculum_runtime_source_task_visuals').select('source_task_id,visual_id,visual_payload').like('source_task_id','G6.M1.T2.%').execute().data
unique={t['source_task_id']:t for t in tasks};results=[]
for tid,t in unique.items():
 t['visuals']=[{'visual_id':v['visual_id'],**v['visual_payload']} for v in visuals if v['source_task_id']==tid]
 plan=execute_task_asset_only_v1_1(task=t,runtime_state={'turn':{'task_presentation':True}})
 results.append({'source_task_id':tid,'reference_flow_enabled':course_reference_flow_enabled(t),
                 'original_passed':bool(plan.get('needs_visual') and plan.get('source_resolver')=='task_asset'),
                 'reviewed_reference_constraints':bool(((plan.get('contract') or {}).get('metadata') or {}).get('reference_constraints')),
                 'visual_id':plan.get('visual_id')})
print(json.dumps({'released_topic2_tasks':len(unique),'reference_flow_enabled':sum(x['reference_flow_enabled'] for x in results),
                  'course_originals_passed':sum(x['original_passed'] for x in results),
                  'reviewed_reference_constraints':sum(x['reviewed_reference_constraints'] for x in results),'tasks':results},indent=2))
if len(results)!=22 or not all(r['reference_flow_enabled'] and r['original_passed'] and r['reviewed_reference_constraints'] for r in results):sys.exit(1)
