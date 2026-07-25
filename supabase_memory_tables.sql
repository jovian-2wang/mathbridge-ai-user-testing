create table if not exists student_profiles (
  student_id text primary key,
  profile jsonb not null default '{}'::jsonb,
  updated_at timestamptz not null default now()
);

create table if not exists student_memory (
  student_id text primary key,
  memory jsonb not null default '{}'::jsonb,
  updated_at timestamptz not null default now()
);

create table if not exists student_sessions (
  session_id bigserial primary key,
  student_id text not null,
  session_data jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now()
);
