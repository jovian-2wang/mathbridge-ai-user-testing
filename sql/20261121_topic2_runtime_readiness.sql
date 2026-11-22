-- READ ONLY: Topic 2 release status, using the existing production runtime views.
-- Importing candidate rows alone does not release them to students.
select 'source_tasks' as record_type, count(*) as imported,
       count(*) filter (where teacher_review_status='approved' and runtime_enabled) as released
from public.curriculum_source_tasks where source_task_id like 'G6.M1.T2.%'
union all
select 'micro_skills',count(*),count(*) filter(where teacher_review_status='approved' and runtime_enabled)
from public.curriculum_micro_skills where micro_skill_id like 'M1.T2.%'
union all
select 'hints',count(*),count(*) filter(where teacher_review_status='approved' and runtime_enabled)
from public.curriculum_source_task_hints where source_task_id like 'G6.M1.T2.%'
union all
select 'visuals',count(*),count(*) filter(where teacher_review_status='approved' and runtime_enabled)
from public.curriculum_visuals where visual_id like 'G6.M1.T2.%'
union all
select 'vocabulary',count(*),count(*) filter(where teacher_review_status='approved' and runtime_enabled)
from public.curriculum_vocabulary where vocabulary_id like 'G6.M1.T2.%';

select count(distinct source_task_id) as student_visible_topic2_questions
from public.curriculum_runtime_source_tasks where source_task_id like 'G6.M1.T2.%';

select t.source_task_id,t.canonical_title,
       t.teacher_review_status,t.runtime_enabled,
       t.task_spec->>'grading_mode' as grading_mode,
       (t.task_spec ? 'validator' or t.task_spec ? 'validator_spec' or t.task_spec ? 'action_contract') as has_validator,
       (select count(*) from public.curriculum_source_task_evidence_rules r
         where r.source_task_id=t.source_task_id) as evidence_rule_count
from public.curriculum_source_tasks t
where t.source_task_id like 'G6.M1.T2.%' order by t.source_task_id;
