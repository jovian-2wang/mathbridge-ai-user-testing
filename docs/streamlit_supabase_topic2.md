# Deploying Topic 2 through the existing curriculum runtime

Production app: https://mathbridge-ai-user-testing-kxnpfqdx5vvzhyzuvhrnmw.streamlit.app/

The deployment shown in the owner's dashboard uses this repository's `main`
branch and `app.py`. Keep the
existing Tutor, visual configuration, student authentication, and Similar
Problem implementation. Do not copy the local preview or enable
`MATHBRIDGE_TOPIC2_LOCAL` on Streamlit Cloud.

In Streamlit Cloud app settings, the existing Secrets must contain
`OPENAI_API_KEY`, `SUPABASE_URL`, and one backend key: `SUPABASE_SERVICE_KEY`,
`SUPABASE_SERVICE_ROLE_KEY`, or `SUPABASE_SECRET_KEY`. See the placeholder-only
`.streamlit/secrets.example.toml`. A database password is not required for
runtime reads or for executing imports in the Supabase SQL Editor.

Import curriculum SQL in the Supabase project selected by those Secrets.
Source tasks, skill links, vocabulary, vocabulary checks/support, visual
contracts, hints, validators and evidence rules use the existing tables.
Run `sql/20261121_topic2_runtime_readiness.sql` to check the imported data.

Student Chat reads `curriculum_runtime_source_tasks` and its linked runtime
views. These views enforce `approved` plus `runtime_enabled=true`, including
linked skills and candidate assets. Importing pending rows does not make them
student-visible. Teacher review and release follow
`docs/unified_assessment_item_runtime.md`; never remove the runtime gates to
make pending questions visible. The current Topic 2 candidate packet uses
`grading_mode=teacher_review_only`; formal automatic grading still requires
reviewed validators and evidence rules.

The Agent's course chooser groups released questions by their Supabase lesson
metadata. Get a practice question activates an unseen released task. Similar
Problem retains the existing same-micro-skill source/practice selection and
safe personalization. All images follow the existing Visual Contract path.

After merging, Streamlit Cloud redeploys the tracked branch. Verify the
deployment branch and entrypoint in app settings, then sign in and open
Student Chat -> Review Today's Math Course. A released Topic 2 lesson appears
under Problem type. Verify a question, its source identity, Similar Problem,
vocabulary and configured visual behavior online before calling the topic live.

## Verification for this integration

`tests/test_course_type_picker.py` covers release-only metadata discovery and
activating an unseen question from the selected type. The existing
`tests/test_source_task_runtime.py` suite has six pre-existing failures on
upstream `d06ba16` as well as this branch (two absent Supabase migration files,
two visual fixture assertions and two source-string assertions). This change
does not claim that upstream suite is passing.
