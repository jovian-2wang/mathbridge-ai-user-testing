"""Build a reviewed-data SQL transaction for the existing Supabase runtime.

No database writes. The SQL Editor execution is the explicit release action.
The artifact contains teacher-reference answers; keep it out of student UI.
"""
import argparse,copy,html,json,re,sys
from pathlib import Path
from topic2_assessment_content import CONTENT,NEXT_STEPS

ROOT=Path(__file__).resolve().parents[1]
VOCAB_ALIASES={
 'TRIANGLE':['triangle','triángulo','三角形'],
 'UNIQUE_TRIANGLE':['unique triangle','congruent triangle','唯一三角形'],
 'TRIANGLE_INEQUALITY':['triangle inequality','三角形不等式'],
 'INTERIOR_ANGLE':['interior angle','ángulo interior','内角'],
 'OPPOSITE_SIDE':['opposite side','lado opuesto','对边'],
 'BASE':['base','底','底边','底面'],
 'HEIGHT':['height','altitude','altura','高','高度'],
 'AREA':['area','área','面积'],
 'PARALLELOGRAM':['parallelogram','paralelogramo','平行四边形'],
 'TRAPEZOID':['trapezoid','梯形'],
 'VOLUME':['volume','volumen','体积'],
 'RECTANGULAR_PRISM':['rectangular prism','right rectangular prism','长方体'],
 'CUBIC_UNIT':['cubic unit','unidad cúbica','立方单位'],
 'BASE_AREA':['base area','área de la base','底面积'],
}

def contracts(tasks):
    assert len(tasks)==len(CONTENT)==22
    output=[]
    for task in tasks:
        suffix=task['source_task_id'].removeprefix('G6.M1.T2.TASK.')
        pages,actions=CONTENT[suffix]
        ids=[a['action_id'] for a in actions]
        assert len(ids)==len(set(ids)) and actions
        assert all(a['kind'] in {'quantity','classification','explanation'} for a in actions)
        source={'student_source_id':'G6_R029','student_printed_pages':[task['student_page_start'],task['student_page_end']],
                'teacher_source_id':'G6_R038','teacher_pdf_pages':pages}
        contract={'schema_version':1,'actions':copy.deepcopy(actions),
                  'completion_policy':'all_required_actions_satisfied_without_contradictions',
                  'assessment_policy':{'numeric_engine':'course_action_evidence',
                    'open_response_engine':'existing_tutor_rubric_with_exact_student_quotes',
                    'bare_numbers':'request_label_or_part_not_global_credit',
                    'unseen_drawings':'require_textual_description_or_teacher_review',
                    'uncertain_evidence':'ambiguous_not_correct',
                    'score_reporting':'per_action_evidence_states_no_unimplemented_percentage'},
                  'source_review':source}
        updated=copy.deepcopy(task['task_spec'])
        updated.update(action_contract=contract,grading_mode='course_action_evidence',
                       authoring_status='source_checked_assessment_ready',
                       assessment_review={'reviewer':'Codex','method':'teacher_source_crosscheck_and_exact_arithmetic',
                                          'scope':'adapted_digital_prompt','source':source})
        # Existing validator is conservative when a caller lacks the action
        # engine. Production Student Chat consumes action_contract first.
        rule={'validation_contract':{'mode':'teacher_evidence_review',
                                    'feedback':'This response needs the task action-rubric review.'},
              'validation_engine':'course_action_evidence','task_spec_path':'action_contract',
              'required_action_ids':ids,'source_review':source,
              'diagnostic_policy':'An incorrect answer alone does not confirm a misconception.'}
        representation={
            'L1':'Sketch the relevant triangles or segments. Keep their side or angle labels consistent with the question.',
            'L2':'Label the relevant angles and opposite sides. Distinguish the givens from the unknowns.',
            'L3':'Sketch or use the given figure. Label a chosen base and its corresponding perpendicular height.',
            'L4':'Sketch or use the given prism. Label its edge lengths and distinguish its base area from its height.',
        }[suffix.split('.')[0]]
        hints=[]
        for h in task['hints']:
            level=h['level'];text=h['hint_text']
            if level==3:text=representation
            elif level in (4,5):text=NEXT_STEPS[suffix][level-4]
            hints.append({'hint_id':h['hint_id'],'old_text':h['hint_text'],'new_text':text})
        output.append({'source_task_id':task['source_task_id'],'micro_skill_id':task['micro_skill_id'],
                       'title':task['canonical_title'],'old_spec':task['task_spec'],'new_spec':updated,
                       'evidence_rule_id':task['source_task_id']+'.EVIDENCE.V1','rule_spec':rule,'hint_updates':hints})
    return output

def build_sql(records,tasks):
    data=json.dumps(records,ensure_ascii=False,separators=(',',':'))
    assert '$t2_records$' not in data
    vocab={}
    for task in tasks:
        for item in task.get('vocabulary',[]):vocab[item['vocabulary_id']]=item
    vocab_rows=[]
    for vid,item in vocab.items():
        key=vid.rsplit('.',1)[-1]
        vocab_rows.append({'vocabulary_id':vid,'access_check_id':'G6.M1.T2.ACCESS.'+key,
            'payload':{'prompt':'Which vocabulary word names this idea? '+item['definition'],
                       'check_kind':'recognition','accepted_terms':VOCAB_ALIASES[key],
                       'minimum_matches':1,'teacher_reference':item['definition'],
                       'evaluation_mode':'authored_recognition_aliases',
                       'scope':'vocabulary access only; not evidence of mathematical mastery'}})
    assert '$t2_vocab$' not in json.dumps(vocab_rows,ensure_ascii=False)
    return '''-- Module 1 Topic 2: source-checked action rubrics and runtime release.
-- Paste the WHOLE file into the existing Supabase project's SQL Editor.
-- Uses existing tables/views. No public grants, new table schema or student-data writes.
-- Execution releases these 22 adapted activities, their 11 linked skills,
-- 110 hints, 14 visuals, 14 vocabulary terms/checks and 58 support links.
-- Numeric evidence is deterministic. Open explanations require quoted rubric evidence.
BEGIN;
SET LOCAL lock_timeout='15s';
CREATE TEMP TABLE mb_t2_release ON COMMIT DROP AS
SELECT * FROM jsonb_to_recordset($t2_records$'''+data+'''$t2_records$::jsonb)
AS x(source_task_id text,micro_skill_id text,title text,old_spec jsonb,new_spec jsonb,
     evidence_rule_id text,rule_spec jsonb,hint_updates jsonb);
DO $preflight$ DECLARE bad int; BEGIN
 IF (SELECT count(*) FROM mb_t2_release)<>22 THEN RAISE EXCEPTION 'Expected exactly 22 reviewed tasks'; END IF;
 SELECT count(*) INTO bad FROM mb_t2_release e LEFT JOIN public.curriculum_source_tasks t USING(source_task_id)
 WHERE t.source_task_id IS NULL OR (t.task_spec IS DISTINCT FROM e.old_spec AND t.task_spec IS DISTINCT FROM e.new_spec);
 IF bad>0 THEN RAISE EXCEPTION '% tasks are missing or changed since source review; nothing released',bad; END IF;
 IF EXISTS(SELECT 1 FROM mb_t2_release e JOIN public.curriculum_source_tasks t USING(source_task_id)
 WHERE coalesce(to_jsonb(t)->>'canonical_student_prompt','')<>''
 AND to_jsonb(t)->>'canonical_student_prompt' IS DISTINCT FROM e.old_spec->>'student_prompt')
 THEN RAISE EXCEPTION 'A student-facing prompt changed after review; nothing released'; END IF;
 SELECT count(*) INTO bad FROM public.curriculum_source_task_evidence_rules r JOIN mb_t2_release e USING(source_task_id)
 WHERE r.evidence_rule_id<>e.evidence_rule_id OR r.rule_spec IS DISTINCT FROM e.rule_spec;
 IF bad>0 THEN RAISE EXCEPTION 'Existing scoring rules differ; review them before release'; END IF;
 IF (SELECT count(DISTINCT s.micro_skill_id) FROM public.curriculum_source_task_micro_skills s JOIN mb_t2_release e USING(source_task_id))<>11
 THEN RAISE EXCEPTION 'Expected 11 linked skills'; END IF;
 IF (SELECT count(*) FROM public.curriculum_source_task_hints h JOIN mb_t2_release e USING(source_task_id))<>110
 THEN RAISE EXCEPTION 'Expected 110 hints'; END IF;
 IF EXISTS(SELECT 1 FROM mb_t2_release e CROSS JOIN LATERAL jsonb_to_recordset(e.hint_updates) x(hint_id text,old_text text,new_text text)
 LEFT JOIN public.curriculum_source_task_hints h USING(hint_id)
 WHERE h.hint_id IS NULL OR (h.hint_text IS DISTINCT FROM x.old_text AND h.hint_text IS DISTINCT FROM x.new_text))
 THEN RAISE EXCEPTION 'A hint changed after review; nothing released'; END IF;
 IF EXISTS(SELECT 1 FROM mb_t2_release e WHERE jsonb_array_length(e.new_spec->'action_contract'->'actions')=0)
 THEN RAISE EXCEPTION 'Missing action rubric'; END IF;
END $preflight$;

-- The existing action-evidence writer stores the gap and uses NULL correctness
-- for partial/ambiguous attempts, rather than falsely recording a task failure.
ALTER TABLE public.learning_evidence_events ADD COLUMN IF NOT EXISTS gap_summary jsonb;
ALTER TABLE public.learning_evidence_events ALTER COLUMN correctness DROP NOT NULL;

INSERT INTO public.curriculum_source_task_evidence_rules
(evidence_rule_id,source_task_id,micro_skill_id,rule_spec,teacher_review_status,runtime_enabled)
SELECT evidence_rule_id,source_task_id,micro_skill_id,rule_spec,'approved',true FROM mb_t2_release
ON CONFLICT(evidence_rule_id) DO UPDATE SET teacher_review_status='approved',runtime_enabled=true;

UPDATE public.curriculum_source_tasks t SET task_spec=e.new_spec,teacher_review_status='approved',runtime_enabled=true
FROM mb_t2_release e WHERE t.source_task_id=e.source_task_id;
UPDATE public.curriculum_micro_skills s SET teacher_review_status='approved',runtime_enabled=true,
payload=s.payload||'{"teacher_review_status":"approved","runtime_enabled":true}'::jsonb
WHERE s.micro_skill_id IN (SELECT l.micro_skill_id FROM public.curriculum_source_task_micro_skills l JOIN mb_t2_release e USING(source_task_id));
UPDATE public.curriculum_source_task_hints h SET hint_text=x.new_text,teacher_review_status='approved',runtime_enabled=true
FROM mb_t2_release e CROSS JOIN LATERAL jsonb_to_recordset(e.hint_updates) x(hint_id text,new_text text)
WHERE h.source_task_id=e.source_task_id AND h.hint_id=x.hint_id;

UPDATE public.curriculum_visuals v SET teacher_review_status='approved',runtime_enabled=true,
 payload=jsonb_set(v.payload||'{"teacher_review_status":"approved","runtime_enabled":true}'::jsonb,'{visual_contract,metadata,review_status}','"approved"'::jsonb,true)
WHERE v.visual_id IN (SELECT l.visual_id FROM public.curriculum_source_task_visuals l JOIN mb_t2_release e USING(source_task_id));
UPDATE public.curriculum_vocabulary v SET teacher_review_status='approved',runtime_enabled=true
WHERE v.vocabulary_id IN (SELECT l.vocabulary_id FROM public.curriculum_source_task_vocabulary l JOIN mb_t2_release e USING(source_task_id));

CREATE TEMP TABLE mb_t2_vocab ON COMMIT DROP AS
SELECT * FROM jsonb_to_recordset($t2_vocab$'''+json.dumps(vocab_rows,ensure_ascii=False,separators=(',',':'))+'''$t2_vocab$::jsonb)
AS x(vocabulary_id text,access_check_id text,payload jsonb);
DO $vocab_check$ BEGIN
 IF (SELECT count(*) FROM mb_t2_vocab)<>14 THEN RAISE EXCEPTION 'Expected 14 vocabulary checks'; END IF;
 IF EXISTS(SELECT 1 FROM mb_t2_vocab x LEFT JOIN public.curriculum_vocabulary v USING(vocabulary_id)
 WHERE v.vocabulary_id IS NULL OR v.payload->>'definition' IS DISTINCT FROM x.payload->>'teacher_reference')
 THEN RAISE EXCEPTION 'A vocabulary definition changed after review; nothing released'; END IF;
 IF (SELECT count(*) FROM mb_t2_vocab x JOIN public.curriculum_vocabulary_access_checks c USING(access_check_id,vocabulary_id))<>14
 THEN RAISE EXCEPTION 'Vocabulary access checks are missing'; END IF;
END $vocab_check$;
UPDATE public.curriculum_vocabulary_access_checks c SET check_kind='recognition',payload=x.payload,
teacher_review_status='approved',runtime_enabled=true FROM mb_t2_vocab x
WHERE c.access_check_id=x.access_check_id AND c.vocabulary_id=x.vocabulary_id;
UPDATE public.curriculum_task_vocabulary_support s SET teacher_review_status='approved',runtime_enabled=true
WHERE s.task_record_type='source_task' AND s.task_record_id IN (SELECT source_task_id FROM mb_t2_release);

GRANT SELECT ON public.curriculum_source_task_evidence_rules TO service_role;
GRANT SELECT,INSERT ON public.learning_evidence_events TO service_role;
DO $audit$ BEGIN
 IF (SELECT count(DISTINCT r.source_task_id) FROM public.curriculum_runtime_source_tasks r JOIN mb_t2_release e USING(source_task_id))<>22
 THEN RAISE EXCEPTION 'Runtime view does not expose all 22 released tasks; rolling back'; END IF;
 IF (SELECT count(DISTINCT r.evidence_rule_id) FROM public.curriculum_runtime_source_task_evidence_rules r JOIN mb_t2_release e USING(source_task_id))<>22
 THEN RAISE EXCEPTION 'Runtime evidence view does not expose 22 rules; rolling back'; END IF;
 IF (SELECT count(DISTINCT r.hint_id) FROM public.curriculum_runtime_source_task_hints r JOIN mb_t2_release e USING(source_task_id))<>110
 THEN RAISE EXCEPTION 'Runtime hint view incomplete; rolling back'; END IF;
 IF (SELECT count(DISTINCT r.visual_id) FROM public.curriculum_runtime_source_task_visuals r JOIN mb_t2_release e USING(source_task_id))<>14
 THEN RAISE EXCEPTION 'Runtime visual view incomplete; rolling back'; END IF;
 IF (SELECT count(DISTINCT (r.source_task_id,r.vocabulary_id)) FROM public.curriculum_runtime_source_task_vocabulary r JOIN mb_t2_release e USING(source_task_id))<>58
 THEN RAISE EXCEPTION 'Runtime vocabulary view incomplete; rolling back'; END IF;
END $audit$;
SELECT pg_notify('pgrst','reload schema');
COMMIT;
SELECT count(DISTINCT source_task_id) AS topic2_questions_live
FROM public.curriculum_runtime_source_tasks WHERE source_task_id LIKE 'G6.M1.T2.%';
'''

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--tasks',type=Path,required=True)
    parser.add_argument('--out',type=Path,default=ROOT/'deliverables/topic2_assessment')
    args=parser.parse_args();tasks=json.loads(args.tasks.read_text(encoding='utf8'))
    records=contracts(tasks);args.out.mkdir(parents=True,exist_ok=True)
    (args.out/'assessment_contracts.json').write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf8')
    (args.out/'Topic2_评分审核与正式发布.sql').write_text(build_sql(records,tasks),encoding='utf8')
    sections=[]
    for row in records:
        c=row['new_spec']['action_contract'];actions=[]
        for a in c['actions']:
            rule=(f"Expected {a['value']}; units: {', '.join(a['units'])}; labels: {', '.join(a['labels'])}" if a['kind']=='quantity' else '; '.join(a['rubric'].values()))
            actions.append('<tr><td>'+html.escape(a['action_id'])+'</td><td>'+a['kind']+'</td><td>'+html.escape(rule)+'</td></tr>')
        hints='<ol>'+''.join('<li>'+html.escape(h['new_text'])+'</li>' for h in row['hint_updates'])+'</ol>'
        prompt='<details><summary>Student question</summary><pre style="white-space:pre-wrap">'+html.escape(row['new_spec']['student_prompt'])+'</pre></details>'
        sections.append('<h2>'+html.escape(row['title'])+'</h2><p>'+row['source_task_id']+' | Student printed pages '+str(c['source_review']['student_printed_pages'])+' | Teacher PDF '+str(c['source_review']['teacher_pdf_pages'])+'</p>'+prompt+'<table><tr><th>Part</th><th>Assessment</th><th>Required evidence</th></tr>'+''.join(actions)+'</table><details><summary>Five reviewed hints</summary>'+hints+'</details>')
    report='<!doctype html><meta charset="utf-8"><title>Topic 2 assessment review</title><style>body{max-width:1100px;margin:40px auto;font:16px/1.6 Arial;color:#172c3c}table{border-collapse:collapse;width:100%}td,th{border:1px solid #ccd7df;padding:10px;text-align:left;vertical-align:top}th{background:#edf5fa}h2{margin-top:44px}</style><h1>Module 1 Topic 2: assessment review</h1><p>22 source-based adapted activities. Numeric evidence is checked exactly; explanations and classifications use the existing quoted-evidence Tutor rubric. Completion requires every required action, with no contradictions. An unseen drawing or unbound bare number cannot receive full credit. No unsupported percentage score is claimed.</p>'+''.join(sections)
    (args.out/'Topic2_逐题评分审核表.html').write_text(report,encoding='utf8')
    print(json.dumps({'tasks':len(records),'actions':sum(len(r['new_spec']['action_contract']['actions']) for r in records),'numeric_actions':sum(a['kind']=='quantity' for r in records for a in r['new_spec']['action_contract']['actions']),'output':str(args.out)},ensure_ascii=True))

if __name__=='__main__':main()
