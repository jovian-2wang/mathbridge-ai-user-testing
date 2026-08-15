-- Unified assessment-item pipeline.
--
-- A registered PDF is not a runnable question.  This migration makes that
-- missing distinction explicit: source documents are indexed one item at a
-- time, mapped to the existing curriculum graph, reviewed, and only then
-- promoted into the same source-task runtime used by textbook anchors.
-- It never changes student profile, memory, session, or existing approvals.

begin;

create table if not exists public.curriculum_source_items (
  source_item_id text primary key,
  source_id text not null references public.curriculum_sources(source_id),
  source_locator jsonb not null,
  item_payload jsonb not null,
  content_sha256 text not null,
  indexing_status text not null default 'indexed'
    check (indexing_status in ('extracted','indexed','needs_source_check','rejected')),
  proposed_source_task_id text unique,
  lesson_id text references public.curriculum_lessons(lesson_id),
  micro_skill_id text references public.curriculum_micro_skills(micro_skill_id),
  approved_task_spec jsonb,
  validator_spec jsonb,
  vocabulary_ids text[] not null default '{}',
  misconception_ids text[] not null default '{}',
  prerequisite_ids text[] not null default '{}',
  approved_visual_id text references public.curriculum_visuals(visual_id),
  approved_hints jsonb not null default '[]'::jsonb,
  evidence_rule_spec jsonb,
  teacher_review_status text not null default 'pending'
    check (teacher_review_status in ('pending','approved','revised','rejected')),
  reviewed_by text,
  reviewed_at timestamptz,
  promoted_source_task_id text unique references public.curriculum_source_tasks(source_task_id),
  promoted_at timestamptz,
  updated_at timestamptz not null default now(),
  check (jsonb_typeof(source_locator) = 'object'),
  check (jsonb_typeof(item_payload) = 'object'),
  check (jsonb_typeof(approved_hints) = 'array'),
  check (teacher_review_status <> 'approved' or indexing_status = 'indexed')
);

create index if not exists curriculum_source_items_source_idx
  on public.curriculum_source_items(source_id, indexing_status);
create index if not exists curriculum_source_items_skill_idx
  on public.curriculum_source_items(micro_skill_id, teacher_review_status);

alter table public.curriculum_source_items enable row level security;

-- A teacher-approved indexed item may be promoted once into the existing task
-- graph.  Promotion deliberately leaves runtime_enabled=false: the usual
-- teacher release remains the final, separate action.
create or replace function public.curriculum_promote_indexed_item(
  p_source_item_id text
)
returns text
language plpgsql
as $$
declare
  item public.curriculum_source_items%rowtype;
  page_start integer;
  page_end integer;
  hint jsonb;
  vocabulary_count integer;
  misconception_count integer;
  prerequisite_count integer;
begin
  select * into item
  from public.curriculum_source_items
  where source_item_id = p_source_item_id
  for update;

  if not found then
    raise exception 'Unknown source item: %', p_source_item_id;
  end if;
  if item.teacher_review_status <> 'approved' or item.indexing_status <> 'indexed' then
    raise exception 'Source item % is not an approved indexed item.', p_source_item_id;
  end if;
  if item.promoted_source_task_id is not null then
    return item.promoted_source_task_id;
  end if;
  if item.proposed_source_task_id is null or item.lesson_id is null or item.micro_skill_id is null
     or item.approved_task_spec is null or item.validator_spec is null
     or item.approved_visual_id is null or item.evidence_rule_spec is null
     or cardinality(item.vocabulary_ids) = 0 or cardinality(item.misconception_ids) = 0
     or cardinality(item.prerequisite_ids) = 0 or jsonb_array_length(item.approved_hints) <> 5 then
    raise exception 'Source item % is missing its reviewed curriculum graph.', p_source_item_id;
  end if;
  if coalesce(item.source_locator ->> 'page_start', '') !~ '^[1-9][0-9]*$'
     or coalesce(item.source_locator ->> 'page_end', '') !~ '^[1-9][0-9]*$' then
    raise exception 'Source item % needs positive page_start and page_end.', p_source_item_id;
  end if;

  page_start := (item.source_locator ->> 'page_start')::integer;
  page_end := (item.source_locator ->> 'page_end')::integer;
  if page_end < page_start then
    raise exception 'Source item % has an invalid page range.', p_source_item_id;
  end if;

  select count(*) into vocabulary_count
  from public.curriculum_vocabulary
  where vocabulary_id = any(item.vocabulary_ids);
  select count(*) into misconception_count
  from public.curriculum_misconceptions
  where misconception_id = any(item.misconception_ids);
  select count(*) into prerequisite_count
  from public.curriculum_prerequisites
  where prerequisite_id = any(item.prerequisite_ids);
  if vocabulary_count <> cardinality(item.vocabulary_ids)
     or misconception_count <> cardinality(item.misconception_ids)
     or prerequisite_count <> cardinality(item.prerequisite_ids) then
    raise exception 'Source item % references a curriculum record that does not exist.', p_source_item_id;
  end if;

  insert into public.curriculum_source_tasks (
    source_task_id, student_source_id, teacher_source_id, lesson_id, activity_code,
    canonical_title, student_page_start, student_page_end, teacher_page_start,
    teacher_page_end, task_summary, task_spec, adaptation_mode,
    teacher_review_status, runtime_enabled, reviewed_by, reviewed_at
  ) values (
    item.proposed_source_task_id, item.source_id, item.source_id, item.lesson_id,
    coalesce(item.source_locator ->> 'item_number', item.source_item_id),
    coalesce(item.item_payload ->> 'title', 'Released assessment item ' || item.source_item_id),
    page_start, page_end, page_start, page_end,
    coalesce(item.item_payload ->> 'summary', item.item_payload ->> 'stem', 'Reviewed released assessment item.'),
    item.approved_task_spec || jsonb_build_object(
      'source_task_type', 'released_assessment_item',
      'source_item_id', item.source_item_id,
      'source_locator', item.source_locator,
      'validator', item.validator_spec,
      'student_prompt_storage_policy', 'assemble_from_indexed_structured_fields_only; do_not_send_the_pdf_to_the_model'
    ),
    'faithful_digital_adaptation', 'approved', false, item.reviewed_by, item.reviewed_at
  ) on conflict (source_task_id) do nothing;

  insert into public.curriculum_source_task_micro_skills
    (source_task_id, micro_skill_id, is_primary, sequence_in_skill)
  values (
    item.proposed_source_task_id, item.micro_skill_id, false,
    coalesce((select max(sequence_in_skill) + 1
              from public.curriculum_source_task_micro_skills
              where micro_skill_id = item.micro_skill_id), 1)
  ) on conflict (source_task_id, micro_skill_id) do nothing;

  insert into public.curriculum_source_task_prerequisites(source_task_id, prerequisite_id)
  select item.proposed_source_task_id, value
  from unnest(item.prerequisite_ids) as value
  on conflict do nothing;

  insert into public.curriculum_source_task_misconceptions(source_task_id, misconception_id, confirmation_required)
  select item.proposed_source_task_id, value, true
  from unnest(item.misconception_ids) as value
  on conflict do nothing;

  insert into public.curriculum_source_task_vocabulary(source_task_id, vocabulary_id, is_required_before_procedural_hint)
  select item.proposed_source_task_id, value, true
  from unnest(item.vocabulary_ids) as value
  on conflict do nothing;

  insert into public.curriculum_source_task_visuals(source_task_id, visual_id, visual_role)
  values (item.proposed_source_task_id, item.approved_visual_id, 'required')
  on conflict do nothing;

  for hint in select value from jsonb_array_elements(item.approved_hints)
  loop
    if coalesce(hint ->> 'level', '') !~ '^[1-5]$'
       or coalesce(hint ->> 'purpose', '') not in ('clarify_task','activate_prerequisite','offer_representation','guide_next_operation','model_first_step')
       or coalesce(hint ->> 'hint_text', '') = '' then
      raise exception 'Source item % contains an invalid approved hint.', p_source_item_id;
    end if;
    insert into public.curriculum_source_task_hints(
      hint_id, source_task_id, micro_skill_id, level, purpose, hint_text,
      visual_id, teacher_review_status, runtime_enabled
    ) values (
      item.proposed_source_task_id || '.H' || (hint ->> 'level'),
      item.proposed_source_task_id, item.micro_skill_id, (hint ->> 'level')::smallint,
      hint ->> 'purpose', hint ->> 'hint_text',
      case when (hint ->> 'level')::integer >= 3 then item.approved_visual_id else null end,
      'approved', false
    ) on conflict (hint_id) do nothing;
  end loop;

  insert into public.curriculum_source_task_evidence_rules(
    evidence_rule_id, source_task_id, micro_skill_id, rule_spec,
    teacher_review_status, runtime_enabled
  ) values (
    item.proposed_source_task_id || '.EVIDENCE', item.proposed_source_task_id,
    item.micro_skill_id,
    item.evidence_rule_spec || jsonb_build_object('validator', item.validator_spec),
    'approved', false
  ) on conflict (evidence_rule_id) do nothing;

  update public.curriculum_source_items
  set promoted_source_task_id = item.proposed_source_task_id,
      promoted_at = now(), updated_at = now()
  where source_item_id = item.source_item_id;

  return item.proposed_source_task_id;
end;
$$;

-- Admin/review view.  Student runtime continues to read the existing
-- approval-gated curriculum_runtime_source_tasks view, so Similar automatically
-- sees a promoted item only after the final runtime release.
create or replace view public.curriculum_unified_question_bank as
select
  t.source_task_id,
  t.canonical_title,
  t.lesson_id,
  link.micro_skill_id,
  link.sequence_in_skill,
  t.task_spec ->> 'source_task_type' as item_origin,
  item.source_item_id,
  item.source_id,
  item.source_locator,
  t.teacher_review_status,
  t.runtime_enabled
from public.curriculum_source_tasks t
join public.curriculum_source_task_micro_skills link
  on link.source_task_id = t.source_task_id
left join public.curriculum_source_items item
  on item.promoted_source_task_id = t.source_task_id;

commit;
