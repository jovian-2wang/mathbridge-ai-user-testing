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

The source-checked scoring packet is generated with:

```powershell
python scripts/build_topic2_assessment_release.py --tasks PATH_TO_EXPORTED_TOPIC2_TASKS.json
```

It produces a private review table and `Topic2_评分审核与正式发布.sql` under
`deliverables/topic2_assessment` (ignored by Git). The packet has 22 activities,
125 required actions (46 fixed numeric checks and 79 open rubrics), 22 evidence
rules, 110 reviewed hints and 14 vocabulary recognition checks. Open rubrics
use the existing Tutor's exact-quote evidence mechanism; numeric results cannot
be overridden by a model. No percentage-score interface is claimed. Physical
drawings require a sufficient textual description or teacher review.

Review crosschecks use the student edition G6_R029 printed pp.98-151 and the
corresponding teacher edition G6_R038 PDF pages recorded per task. The complex
angle diagram has two unknown 45-degree angles; the printed 35-degree angle is
a given. Student-created measurement tasks have no fixed answer. The second
trapezoid uses the diagram's 3-inch height, resolving a typo in the teacher's
worked-expression text. Full teacher pages are never student-facing assets.

Executing the generated SQL is the release action. Its transaction refuses
changed task prompts, hint text, vocabulary definitions and conflicting scoring
rules. It updates only the scoped Topic 2 records and referenced skills/assets,
and verifies 22 runtime tasks/rules, 110 hints, 14 visuals and 58 vocabulary links
before committing. It also aligns the existing evidence writer's storage:
`gap_summary` JSONB and nullable correctness for partial/ambiguous attempts.
Only the existing `service_role` backend receives necessary table permissions.
It creates no public-access policy and writes no student attempts.

`tests/test_topic2_assessment.py` checks exact arithmetic, units, equivalent
fractions, subpart binding, open-evidence quoting and the composite angle key.
The release SQL is tested in disposable PostgreSQL for success, idempotence,
full rollback and preserving changed content. Two real Tutor calls verify a
complete correct first-activity response and rejection of an incorrect one;
this is not a claim that every possible open response has been exhaustively tested.

`tests/test_course_type_picker.py` covers release-only metadata discovery and
activating an unseen question from the selected type. The existing
`tests/test_source_task_runtime.py` suite has six pre-existing failures on
upstream `d06ba16` as well as this branch (two absent Supabase migration files,
two visual fixture assertions and two source-string assertions). This change
does not claim that upstream suite is passing.

# Explicit picture requests

The Course Mode drawing fallback receives the student's actual request in
addition to the active problem and tutor reply. The existing drawing agent
and its single repair pass receive the same numeric layout limits enforced
by the shared quality gate. Canvas-sized background rectangles are excluded
from the inner-shape label check, consistently with the gate's existing
background detection; smaller mathematical rectangles retain that check.
An explicit request that yields no checked visual now includes a visible
failure message instead of silently returning only instructional prose.

Regression validation: 13 tests across the representation quality gate,
canvas-background cases, and course picker passed. A real drawing-agent call
for `None, One, or Many?` produced an SVG passing the unchanged layout limits.

Course tasks without an authored Visual Contract now explicitly enable the
existing same-response Tutor SVG/local-geometry handoff for picture requests.
The UI consumes that accepted SVG before the legacy second-call fallback;
authored contracts remain authoritative. The course response, action evidence,
and grading mode remain Course Mode. This closes the earlier mismatch where
the prompt disabled all Tutor SVG output even for courses with no visual.
Validation: 16 focused tests passed, including an actual Streamlit reply that
persists the Tutor SVG without calling the separate drawing agent. A real Tutor
call for the triangle interior-angle activity produced a usable 1,205-character
SVG accepted by the existing normalization/disclosure path. Production browser
verification is required separately.

Triangle comparison diagrams use the same scoped `local_geometry` handoff:
the Tutor owns layout, examples, labels and colors; `triangle_marks` owns only
an explicitly empty triangle group. Arcs are centered on the actual vertices,
side ticks cross the actual sides, and right-angle marks require perpendicular
edges. Equality marks are checked against computed angles/lengths. Explicit
schematic constructions fit equilateral, isosceles, right, or angle-defined
examples into the requested envelope; measured `from_vertices` figures are
never adjusted to force a measurement. Invalid metadata fails closed.
Ordinary SVG text opts out of inherited geometry outlines to prevent thick,
illegible labels. Prompt guidance reserves label bands and keeps prose in the
caption. Validation: 25 focused tests and 3 construction subtests passed; a
real Tutor comparison response produced 8 locally completed triangles, whose
PNG rendering was visually inspected for markings and spacing.

The browser verification also exposed an empty SVG display case. Cleanup now
accepts equivalent namespace-prefixed SVG serialization, and the Tutor handoff
never reports visual success if final normalization returns an empty string.
Regression validation: 27 tests plus 3 construction subtests passed.

A subsequent production follow-up isolated the actual reuse defect: the
history lookup deliberately returns metadata, not SVG data, but Course Mode
was passing that metadata directly to the renderer. Courses without authored
visuals now consume the current Tutor SVG on follow-ups. Reusing an approved
course visual restores its complete payload and verifies the visual ID; empty
SVG history entries are skipped. The Streamlit integration test now starts
with an earlier displayed image to cover this repeated-request failure.
Validation: 28 tests plus 3 construction subtests passed.

Production logs confirmed fresh Tutor SVG (2,162 characters) was discarded by
the previous metadata-only reuse branch even after GitHub pull events. A
dependency-manifest refresh requests a complete Cloud deployment refresh.
`MATHBRIDGE_RELEASE` now records a release tag, source checksum and checks of
the loaded Student module (reuse helper present, legacy empty-SVG warning
absent), once per process. This is server-log-only and includes no settings,
credentials, or student content. Pull success alone is not runtime validation.

The next production log confirms the reuse fix is loaded. Two successive
single-triangle requests rendered correctly, but two four-figure requests
ended in a fallback drawing timeout. The fallback request budget was only
12 seconds; it is now 45 seconds with no SDK retries. Rejected triangle
metadata is now captured with the candidate trace and explicit diagnostics.
Reference SVGs can contain completed local groups: the prompt requests fresh
empty owners, and explicit schematic owners may atomically replace a copied
polygon and marks. Labels, transformed owners and measured source groups
remain protected; contradictory metadata still fails closed. Validation:
31 tests and 5 subtests passed. Production four-figure validation is separate.

The 22-activity audit found a cropped base label in Calculating Areas of Figures,
five authored assets needing outer padding, and dynamic side labels crossing
edges. Six Supabase visual payloads were backed up, corrected and read back;
all 14 authored diagrams render and pass both their contract checks and the
additional layout checks. The repeatable patch is
`sql/20261122_topic2_visual_layout_fixes.sql`; it changes only SVG content.
Percentage-size canvas backgrounds are excluded from recoloring, preserving
white figure backgrounds. For courses without authored assets, the Tutor SVG
is reviewed for clipping, crowded labels and line collisions; one bounded
visual-only repair can correct layout or rejected geometry metadata. It uses
the existing strict Visual Output schema and revalidates the result. It never
changes tutoring answers or grading. A failed presentation repair preserves a
valid original; invalid geometry is still suppressed. Explicit polygon owners
are accepted only when their vertices exactly match the supplied descriptor.
Validation: 40 focused tests plus 5 subtests passed. LLM samples and rendered
asset previews are retained under `deliverables/topic2_assessment/visual_fixes`.


A fresh generation audit found triangle angle arcs drawn directly as SVG paths,
bypassing local vertex-based construction. Course Tutor review now routes that
combination through its one visual repair and rejects a repair that still
bypasses the geometry owner. The Tutor prompt explicitly requires the existing
triangle_marks handoff for angle arcs. This is a conservative triangle-polygon
plus arc-path check, not a general proof of all SVG geometry or semantic accuracy.
Validation: 41 focused tests plus 5 subtests passed.

Fresh measured-triangle samples exposed inconsistent edge proportions despite
correct numeric labels. The existing triangle_marks descriptor now accepts
nullable side_lengths in edge order. From-vertices figures validate one common
scale within 3 percent; an explicit sides construction fits supplied lengths
locally (SSS or two given sides with the illustrative included angle). The
existing angles construction accepts one unknown angle as null and completes
the geometry locally without printing that value. Numeric values still come
from the Tutor descriptor, so this is not independent verification against
all source wording. Unknown third sides/angles are never added as answer labels.
Validation: 44 focused tests plus 5 subtests passed.

## Course original, then reference-based LLM variants

Topic 2 opts in through `task_spec.visual_flow = "course_original_then_llm_variants"`.
Unflagged tasks keep their existing routing. The task presentation resolves only
an approved `task_asset`; it never starts with a model-created diagram. Subsequent
visual requests pass the pinned course original and current view to the existing
Tutor. Raster originals embedded in SVG are attached as actual image inputs;
large base64 strings are not silently removed from the only reference. An invalid
variant retains the checked course original; it does not enter a from-scratch
fallback. The visual-only repair receives the same original reference.

Eight activities with no configured source asset receive explicitly identified,
source-based course illustrations (not textbook-art reproductions). Their source
pages and provenance live in the visual metadata. The vector authoring code is
`scripts/build_topic2_course_originals.py`; approved display assets are its rendered
PNG crops wrapped in the existing SVG asset format, with visual review of labels
and geometry. Segments remain unjoined where closing a triangle would reveal a
classification. Unknown numeric answers remain unfilled. Dense grid artwork is
reviewed visually rather than passed off as vector-label validation.

Run `sql/20261122_topic2_original_reference_flow.sql` in Supabase SQL Editor, then
`scripts/check_topic2_reference_flow.py --env-file <env-file>` for a read-only check.
The migration modifies only Topic 2 assets, links and its opt-in field; it does not
alter scoring or Topic 1 rows. The website backend key may lack INSERT/UPDATE on
`curriculum_source_task_visuals`; use the migration through SQL Editor rather than
expanding backend-key privileges. The code can deploy before import, but the new
flow remains inactive on tasks until the migration is executed.

Validation: 51 focused tests and 5 subtests pass, including a two-turn Streamlit
integration check: first request uses the exact original and a second request
passes it to the Tutor and commits the checked variant. This does not certify
all future LLM diagrams or every Topic 1 question.
