-- MathBridge curriculum tables (private Supabase project)

create table if not exists curriculum_sources (source_id text primary key, payload jsonb not null, updated_at timestamptz default now());
create table if not exists curriculum_teks (teks_code text primary key, payload jsonb not null, updated_at timestamptz default now());
create table if not exists curriculum_lessons (lesson_id text primary key, payload jsonb not null, updated_at timestamptz default now());

create table if not exists curriculum_micro_skills (micro_skill_id text primary key, payload jsonb not null, teacher_review_status text not null default 'pending', runtime_enabled boolean not null default false, updated_at timestamptz default now());
create table if not exists curriculum_prerequisites (prerequisite_id text primary key, payload jsonb not null, teacher_review_status text not null default 'pending', runtime_enabled boolean not null default false, updated_at timestamptz default now());
create table if not exists curriculum_vocabulary (vocabulary_id text primary key, payload jsonb not null, teacher_review_status text not null default 'pending', runtime_enabled boolean not null default false, updated_at timestamptz default now());
create table if not exists curriculum_visuals (visual_id text primary key, payload jsonb not null, teacher_review_status text not null default 'pending', runtime_enabled boolean not null default false, updated_at timestamptz default now());
create table if not exists curriculum_misconceptions (misconception_id text primary key, payload jsonb not null, teacher_review_status text not null default 'pending', runtime_enabled boolean not null default false, updated_at timestamptz default now());
create table if not exists curriculum_hint_ladders (hint_id text primary key, payload jsonb not null, teacher_review_status text not null default 'pending', runtime_enabled boolean not null default false, updated_at timestamptz default now());

create table if not exists learning_evidence_events (
    event_id uuid primary key default gen_random_uuid(),
    student_id text not null,
    micro_skill_id text not null,
    correctness boolean not null,
    strategy text,
    explanation_quality text,
    misconception_id text,
    hint_level int check (hint_level between 0 and 5),
    vocabulary_support_needed boolean default false,
    similar_problem_success boolean,
    transfer_success boolean,
    created_at timestamptz default now()
);

-- Add project-specific RLS policies before deployment.
-- Service-role keys must never be shipped to clients.
