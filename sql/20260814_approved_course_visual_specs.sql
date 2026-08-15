-- Approved-course visual contracts, version 1.
--
-- This migration adds render specifications to the already-linked textbook
-- visuals.  It does not create a task-specific Python route, calculate an
-- answer, modify approval status, or enable any record.  The student runtime
-- reads the same approval-gated visual row already attached to its selected
-- source task.
--
-- Every specification is declarative:
--   * kind selects a generic PIL renderer;
--   * *_path fields bind only existing structured task facts;
--   * no expression, total, unit-rate, ratio, answer, or LLM-derived field is
--     permitted in the visual data.

begin;

with approved_visual_specs(visual_id, render_spec) as (
  values
    (
      'G6.M2.VISUAL.PAINT_CUPS',
      $$
      {
        "schema_version": 1,
        "kind": "counted_objects",
        "title": "Paint-cup quantity model",
        "instruction": "Each cup represents one paint part. Read the labels and counts before writing a relationship.",
        "items_path": "givens",
        "count_field": "value",
        "label_fields": ["name", "value", "unit"],
        "object_shape": "paint_cup",
        "colors": ["#4A90E2", "#F5CF4F"],
        "min_stage": 0
      }
      $$::jsonb
    ),
    (
      'G6.M2.VISUAL.VOTE_TABLE',
      $$
      {
        "schema_version": 1,
        "kind": "relationship_table",
        "title": "Vote relationship table",
        "instruction": "Keep Tigers, Lions, differences, and total votes separate before deciding what each statement means.",
        "rows_path": "given_statements",
        "columns": [
          {"label": "Statement", "field": "id"},
          {"label": "Tigers", "field": "tigers"},
          {"label": "Lions", "field": "lions"},
          {"label": "Difference", "field": "difference"},
          {"label": "Total votes", "field": "total_votes"}
        ],
        "min_stage": 0
      }
      $$::jsonb
    ),
    (
      'G6.M2.VISUAL.MUFFIN_GROUPS',
      $$
      {
        "schema_version": 1,
        "kind": "paired_groups",
        "title": "Muffin-combo group model",
        "instruction": "One equal group connects muffins and people fed. Keep the pair together when the group changes.",
        "pair_path": "base_pair",
        "min_stage": 0
      }
      $$::jsonb
    ),
    (
      'G6.M2.VISUAL.EQUIVALENCE_ORGANIZER',
      $$
      {
        "schema_version": 1,
        "kind": "representation_organizer",
        "title": "Equivalent-ratio representation organizer",
        "instruction": "Choose one approved model and keep the red and blue quantities matched in every step.",
        "pair_path": "base_ratio",
        "choices": ["Scale up / scale down", "Ratio table", "Double number line", "Coordinate graph"],
        "min_stage": 0
      }
      $$::jsonb
    ),
    (
      'G6.M2.VISUAL.DETERGENT_STRIP',
      $$
      {
        "schema_version": 1,
        "kind": "comparison_strips",
        "title": "Detergent unit-rate strip model",
        "instruction": "Keep dollars and fluid ounces visible before choosing a unit-rate orientation.",
        "items_path": "exact_options",
        "label_field": "label",
        "metrics": [
          {"field": "fluid_ounces", "label": "fluid ounces"},
          {"field": "price_dollars", "label": "dollars"}
        ],
        "min_stage": 0
      }
      $$::jsonb
    ),
    (
      'G6.M2.VISUAL.UNIT_RATE_TABLE',
      $$
      {
        "schema_version": 1,
        "kind": "unit_rate_orientation_table",
        "title": "Two-orientation unit-rate table",
        "instruction": "Use the same row to decide whether the question needs price per item or items per dollar.",
        "rows_path": "contexts",
        "quantity_heading": "Number of items",
        "price_heading": "Price (dollars)",
        "min_stage": 0
      }
      $$::jsonb
    ),
    (
      'G6.M2.VISUAL.SHOWERHEAD_DNL',
      $$
      {
        "schema_version": 1,
        "kind": "double_number_lines",
        "title": "Showerhead double number lines",
        "instruction": "Read matching marks vertically. The shown values are the given pair, not a calculated per-minute answer.",
        "models_path": "models",
        "min_stage": 0
      }
      $$::jsonb
    ),
    (
      'G6.M2.VISUAL.WATER_RATE_GRAPH',
      $$
      {
        "schema_version": 1,
        "kind": "coordinate_graphs",
        "title": "Water-use coordinate graph",
        "instruction": "Trace from a plotted point to the labelled axes in horizontal-then-vertical order.",
        "graphs_path": "graph_sets",
        "min_stage": 0
      }
      $$::jsonb
    )
)
update public.curriculum_visuals as visual
set payload = coalesce(visual.payload, '{}'::jsonb)
  || jsonb_build_object(
    'render_spec', approved_visual_specs.render_spec,
    'visual_contract_version', '2026-08-14'
  )
from approved_visual_specs
where visual.visual_id = approved_visual_specs.visual_id;

commit;
notify pgrst, 'reload schema';
