#!/usr/bin/env python3
"""Build the source-grounded Grade 6 Module 2 curriculum migration.

The generated SQL is intentionally database-first: student runtime code never
reads an Excel workbook or a PDF to decide what to teach.  It reads the
relational graph seeded here after the normal teacher-review gate is opened.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT = PROJECT_ROOT / "supabase" / "migrations" / "20260812_g6m2_source_task_graph.sql"


def record(record_id: str, *args: Any, **payload: Any) -> dict[str, Any]:
    return {"id": record_id, "args": args, **payload}


LESSONS = [
    record(
        "M2.T1.L1",
        payload={
            "lesson_id": "M2.T1.L1",
            "module_number": 2,
            "topic_number": 1,
            "lesson_number": 1,
            "module_title": "Relating Quantities",
            "topic_title": "Ratios and Rates",
            "lesson_title": "Introduction to Ratio and Ratio Reasoning",
            "teks_codes": ["6.4A", "6.4C", "6.4E"],
            "source_file": "Sixth Grade Math Scope and Sequence 165-day.pdf",
            "source_page": 6,
            "teacher_review_status": "source_verified",
            "runtime_enabled": True,
        },
    ),
    record(
        "M2.T1.L3",
        payload={
            "lesson_id": "M2.T1.L3",
            "module_number": 2,
            "topic_number": 1,
            "lesson_number": 3,
            "module_title": "Relating Quantities",
            "topic_title": "Ratios and Rates",
            "lesson_title": "Determining Equivalent Ratios and Rates",
            "teks_codes": ["6.4B", "6.4C", "6.4E", "6.5A"],
            "source_file": "Sixth Grade Math Scope and Sequence 165-day.pdf",
            "source_page": 7,
            "teacher_review_status": "source_verified",
            "runtime_enabled": True,
        },
    ),
    record(
        "M2.T1.L6",
        payload={
            "lesson_id": "M2.T1.L6",
            "module_number": 2,
            "topic_number": 1,
            "lesson_number": 6,
            "module_title": "Relating Quantities",
            "topic_title": "Ratios and Rates",
            "lesson_title": "Using and Comparing Ratio and Rate Representations",
            "teks_codes": ["6.4A", "6.5A", "6.6C"],
            "source_file": "Sixth Grade Math Scope and Sequence 165-day.pdf",
            "source_page": 7,
            "teacher_review_status": "source_verified",
            "runtime_enabled": True,
        },
    ),
    record(
        "M2.T3.L2",
        payload={
            "lesson_id": "M2.T3.L2",
            "module_number": 2,
            "topic_number": 3,
            "lesson_number": 2,
            "module_title": "Relating Quantities",
            "topic_title": "Unit Rates and Conversions",
            "lesson_title": "Introduction to Unit Rates",
            "teks_codes": ["6.4B", "6.4D"],
            "source_file": "Sixth Grade Math Scope and Sequence 165-day.pdf",
            "source_page": 9,
            "teacher_review_status": "source_verified",
            "runtime_enabled": True,
        },
    ),
]

SOURCE_ROWS = [
    record(
        "G6_R030",
        payload={
            "source_id": "G6_R030",
            "provider": "TEA Bluebonnet",
            "resource_name": "Sixth Grade Student Edition, Volume 1 Module 2.pdf",
            "artifact_type": "PDF",
            "source_file_url": "https://tealearn.instructure.com/files/21754624/download?download_frd=1&verifier=L7StTmDc1h286NJdnpy0zo2mhAQImGANFCoe7UNf",
            "license_or_access": "CC BY-NC 4.0; attribution and authorized noncommercial use required",
            "sha256": "f574a0a8e30a3b4b103e070232adaa0613fc2c1db0dcc6baa5d3ef364ae970c1",
            "expected_storage_bucket": "mathbridge-curriculum",
            "storage_object_registration": "Preserve the existing private Storage object path; do not create a duplicate PDF object.",
            "runtime_role": "Canonical student-task source for Module 2 extraction",
            "checked_on": "2026-08-12",
        },
    ),
    record(
        "G6_R039",
        payload={
            "source_id": "G6_R039",
            "provider": "TEA Bluebonnet",
            "resource_name": "Sixth Grade Teacher Edition, Volume 1 Module 2.pdf",
            "artifact_type": "PDF",
            "source_file_url": "https://tealearn.instructure.com/files/21754593/download?download_frd=1&verifier=sA0bPr8VVmyWA108ecnsd4P2mrgA6jIPXDnkI0oo",
            "license_or_access": "CC BY-NC 4.0; attribution and authorized noncommercial use required",
            "sha256": "5791dadb17c0af29c76ff130cae1a778dc9ecdd518b2517b5c491156c281538d",
            "expected_storage_bucket": "mathbridge-curriculum",
            "storage_object_registration": "Preserve the existing private Storage object path; do not create a duplicate PDF object.",
            "runtime_role": "Teacher-model and expected-reasoning verification for Module 2 tasks",
            "checked_on": "2026-08-12",
        },
    ),
]

MICRO_SKILLS = [
    record(
        "G6.M2.R1",
        lesson_id="M2.T1.L1",
        payload={
            "micro_skill_id": "G6.M2.R1",
            "lesson_id": "M2.T1.L1",
            "pilot_sequence": 1,
            "micro_skill_label": "Interpret an ordered ratio as a named comparison.",
            "learning_target_draft": "I can name the two quantities in order and tell whether a ratio compares two parts or a part to the whole.",
            "success_criteria_draft": [
                "I label both quantities in the order requested.",
                "I distinguish part-to-part from part-to-whole comparisons.",
                "I do not treat an additive difference as a ratio.",
            ],
            "teks_codes": ["6.4B", "6.4C"],
            "source_anchor_ids": ["G6.M2.TASK.R1A", "G6.M2.TASK.R1B"],
            "teacher_review_status": "pending",
            "runtime_enabled": False,
        },
    ),
    record(
        "G6.M2.R2",
        lesson_id="M2.T1.L3",
        payload={
            "micro_skill_id": "G6.M2.R2",
            "lesson_id": "M2.T1.L3",
            "pilot_sequence": 2,
            "micro_skill_label": "Generate and verify equivalent ratios through multiplicative scaling.",
            "learning_target_draft": "I can use a model and the same scale factor on both quantities to make or verify an equivalent ratio.",
            "success_criteria_draft": [
                "I preserve corresponding quantities in a model.",
                "I multiply or divide both terms by the same nonzero factor.",
                "I explain why an additive change does not prove equivalence.",
            ],
            "teks_codes": ["6.4B", "6.4C", "6.5A"],
            "source_anchor_ids": ["G6.M2.TASK.R2A", "G6.M2.TASK.R2B"],
            "teacher_review_status": "pending",
            "runtime_enabled": False,
        },
    ),
    record(
        "G6.M2.R3",
        lesson_id="M2.T3.L2",
        payload={
            "micro_skill_id": "G6.M2.R3",
            "lesson_id": "M2.T3.L2",
            "pilot_sequence": 3,
            "micro_skill_label": "Choose and interpret the useful unit rate.",
            "learning_target_draft": "I can calculate a unit rate in the orientation that answers the question and explain it with units.",
            "success_criteria_draft": [
                "I make the requested comparison quantity equal to one.",
                "I preserve numerator and denominator units.",
                "I distinguish reciprocal rates by the question they answer.",
            ],
            "teks_codes": ["6.4B", "6.4D"],
            "source_anchor_ids": ["G6.M2.TASK.R3A", "G6.M2.TASK.R3B"],
            "teacher_review_status": "pending",
            "runtime_enabled": False,
        },
    ),
    record(
        "G6.M2.R4",
        lesson_id="M2.T1.L6",
        payload={
            "micro_skill_id": "G6.M2.R4",
            "lesson_id": "M2.T1.L6",
            "pilot_sequence": 4,
            "micro_skill_label": "Compare rates with a required representation and justification.",
            "learning_target_draft": "I can compare rates by finding a common per-one quantity and justify the comparison with the required visual representation.",
            "success_criteria_draft": [
                "I compare rates, not raw totals.",
                "I complete or correctly interpret the required representation.",
                "I state the comparison with units and a justification.",
            ],
            "teks_codes": ["6.4B", "6.4D", "6.5A"],
            "source_anchor_ids": ["G6.M2.TASK.R4A", "G6.M2.TASK.R4B"],
            "teacher_review_status": "pending",
            "runtime_enabled": False,
        },
    ),
]

PREREQUISITES = [
    record("G6.M2.PREQ.QTY_LABEL", "Name the compared quantities and keep their units visible."),
    record("G6.M2.PREQ.RELATIONSHIP_TYPE", "Tell whether the second quantity is another part or the total."),
    record("G6.M2.PREQ.COMMON_FACTOR", "Find the multiplicative factor connecting corresponding quantities."),
    record("G6.M2.PREQ.MODEL_PAIRS", "Read corresponding pairs from a drawing, table, double number line, or graph."),
    record("G6.M2.PREQ.DIVISION_UNITS", "Interpret a quotient using the numerator and denominator units."),
    record("G6.M2.PREQ.RATE_ORIENTATION", "Choose which quantity should be one to answer the question asked."),
    record("G6.M2.PREQ.COMMON_UNIT", "Compare two rates only after making the same comparison unit explicit."),
    record("G6.M2.PREQ.GRAPH_AXES", "Read a coordinate pair using the quantities labeled on the two axes."),
]

MISCONCEPTIONS = [
    record("G6.M2.MIS.RATIO_ORDER", "The student reverses the requested order of two quantities.", "Which named quantity belongs first in the comparison?"),
    record("G6.M2.MIS.PART_WHOLE", "The student confuses a part-to-part ratio with a part-to-whole ratio.", "Is the second quantity another part, or the whole amount?"),
    record("G6.M2.MIS.ADDITIVE_DIFFERENCE", "The student treats an additive difference as if it were a ratio.", "Does the statement compare by a difference, or by a multiplicative relationship?"),
    record("G6.M2.MIS.ADDITIVE_SCALING", "The student adds the same amount instead of scaling both terms by one factor.", "What one factor maps the first corresponding quantity to the next?"),
    record("G6.M2.MIS.ONE_TERM_SCALED", "The student changes only one term of a ratio or rate.", "What must happen to the other corresponding quantity?"),
    record("G6.M2.MIS.UNITS_OMITTED", "The student gives a number but omits the units needed to interpret the rate.", "What does your number mean after the word per?"),
    record("G6.M2.MIS.RECIPROCAL_WRONG", "The student calculates the reciprocal unit rate even though it does not answer the question.", "Which quantity should be one in the answer you need?"),
    record("G6.M2.MIS.TOTALS_NOT_RATES", "The student compares raw totals measured over different amounts of time or items.", "Are the totals measured over the same comparison unit?"),
    record("G6.M2.MIS.DOUBLE_LINE_UNLINKED", "The student labels a double number line without maintaining corresponding intervals.", "Which marks on the two lines describe the same situation?"),
    record("G6.M2.MIS.GRAPH_AXIS_SWAP", "The student reads a graph coordinate with the axes reversed.", "What quantity is on the horizontal axis, and what quantity is on the vertical axis?"),
]

VOCABULARY = [
    record("G6.M2.VOC.QUANTITY", "quantity", "An amount that can be counted or measured."),
    record("G6.M2.VOC.RATIO", "ratio", "A multiplicative comparison between two quantities."),
    record("G6.M2.VOC.PART_TO_PART", "part-to-part ratio", "A ratio comparing one part of a group to another part."),
    record("G6.M2.VOC.PART_TO_WHOLE", "part-to-whole ratio", "A ratio comparing one part of a group to the total group."),
    record("G6.M2.VOC.EQUIVALENT_RATIO", "equivalent ratio", "A ratio made by multiplying or dividing both quantities by the same factor."),
    record("G6.M2.VOC.SCALE_FACTOR", "scale factor", "The number used to multiply or divide every corresponding quantity."),
    record("G6.M2.VOC.RATE", "rate", "A comparison by division of two quantities with different units."),
    record("G6.M2.VOC.UNIT_RATE", "unit rate", "A rate written with one unit of the comparison quantity."),
    record("G6.M2.VOC.PER", "per", "For each or for every one."),
    record("G6.M2.VOC.DOUBLE_NUMBER_LINE", "double number line", "Two linked number lines that show corresponding quantities in the same relationship."),
    record("G6.M2.VOC.RATIO_TABLE", "ratio table", "A table that keeps corresponding quantities aligned while they are scaled."),
    record("G6.M2.VOC.COORDINATE_PAIR", "coordinate pair", "Two linked values read in horizontal-then-vertical order on a graph."),
]

VISUALS = [
    record("G6.M2.VISUAL.PAINT_CUPS", "Paint-cup quantity model", "Show two colored groups before a ratio is written.", "Do not use after students already demonstrate correct quantity labels.", "g6m2_paint_cups"),
    record("G6.M2.VISUAL.VOTE_TABLE", "Vote relationship table", "Show each statement type with named quantities and form.", "Do not reduce the task to a numeric fraction only.", "g6m2_vote_relationship_table"),
    record("G6.M2.VISUAL.MUFFIN_GROUPS", "Muffin-combo group model", "Show repeated equal groups and corresponding people.", "Do not replace a required student-drawn model with an answer image.", "g6m2_muffin_groups"),
    record("G6.M2.VISUAL.EQUIVALENCE_ORGANIZER", "Equivalent-ratio representation organizer", "Let the student select one of scale, table, double number line, or graph.", "Do not claim equivalence without linked pairs.", "g6m2_equivalence_organizer"),
    record("G6.M2.VISUAL.DETERGENT_STRIP", "Detergent unit-rate strip model", "Make dollars and fluid ounces visible before division.", "Do not hide units or show an unexplained decimal.", "g6m2_detergent_strip"),
    record("G6.M2.VISUAL.UNIT_RATE_TABLE", "Two-orientation unit-rate table", "Compare price-per-item with items-per-dollar.", "Do not present reciprocal rates as interchangeable without a question context.", "g6m2_unit_rate_orientation_table"),
    record("G6.M2.VISUAL.SHOWERHEAD_DNL", "Showerhead double number lines", "Require linked gallons and minutes for each model.", "Do not replace the required double number line with a bare calculation.", "g6m2_showerhead_double_number_lines"),
    record("G6.M2.VISUAL.WATER_RATE_GRAPH", "Water-use coordinate graph", "Read paired values, recognize equivalent rates, and solve forward/reverse questions.", "Do not swap horizontal and vertical quantities.", "g6m2_water_rate_graph"),
]

TASKS = [
    record(
        "G6.M2.TASK.R1A",
        lesson_id="M2.T1.L1",
        micro_skill_id="G6.M2.R1",
        student_pages=(216, 216),
        teacher_pages=(216, 216),
        activity_code="1.2",
        title="Comparing Quantities — Paint Mixture",
        summary="Paint cups make the difference between part-to-part and part-to-whole ratios visible.",
        spec={
            "source_task_type": "licensed_textbook_anchor",
            "student_prompt_storage_policy": "assemble_from_structured_fields_only; do_not_send_the_pdf_to_the_model",
            "context": "Mr. Park mixes 2 parts blue paint and 5 parts yellow paint.",
            "givens": [{"name": "blue paint", "value": 2, "unit": "parts"}, {"name": "yellow paint", "value": 5, "unit": "parts"}],
            "required_actions": [
                "Write both ordered part-to-part ratios.",
                "Write both ordered part-to-whole ratios.",
                "Explain how the two kinds of comparison differ.",
            ],
            "required_representation": "paint_cups",
            "response_mode": ["labeled_ratio", "relationship_type", "short_explanation"],
        },
        visual_id="G6.M2.VISUAL.PAINT_CUPS",
        prerequisites=["G6.M2.PREQ.QTY_LABEL", "G6.M2.PREQ.RELATIONSHIP_TYPE"],
        misconceptions=["G6.M2.MIS.RATIO_ORDER", "G6.M2.MIS.PART_WHOLE"],
        vocabulary=["G6.M2.VOC.QUANTITY", "G6.M2.VOC.RATIO", "G6.M2.VOC.PART_TO_PART", "G6.M2.VOC.PART_TO_WHOLE"],
        evidence={
            "rule_id": "G6.M2.EVIDENCE.R1A",
            "minimum_evidence": ["ordered_and_labeled_ratio", "relationship_type", "comparison_explanation"],
            "must_not_auto_master": "One correct ratio form alone is insufficient; require both relationship types and labels.",
            "events": ["ratio_order_preserved", "part_whole_classification", "units_present"],
        },
        hints=[
            ("clarify_task", "Name the two paint quantities before writing any ratio. Which one does the question ask you to name first?"),
            ("activate_prerequisite", "Is the second quantity another color of paint, or the total number of paint parts?"),
            ("offer_representation", "Use the paint cups: label 2 blue cups and 5 yellow cups. What total number of cups do you see?"),
            ("guide_next_operation", "For a part-to-whole comparison, use one color as the first quantity and all paint parts as the second quantity."),
            ("model_first_step", "One ordered comparison begins ‘2 blue parts to 5 yellow parts.’ Now use the same labels to make one part-to-whole comparison."),
        ],
    ),
    record(
        "G6.M2.TASK.R1B",
        lesson_id="M2.T1.L1",
        micro_skill_id="G6.M2.R1",
        student_pages=(219, 221),
        teacher_pages=(219, 221),
        activity_code="1.4",
        title="The Meanings of Ratios — Nickname Vote",
        summary="Vote statements distinguish additive difference, part-to-part ratio, and part-to-whole ratio across words, colon, and fraction forms.",
        spec={
            "source_task_type": "licensed_textbook_anchor",
            "student_prompt_storage_policy": "assemble_from_structured_fields_only; do_not_send_the_pdf_to_the_model",
            "context": "A middle-school nickname vote compares Tigers and Lions.",
            "given_statements": [
                {"id": "6A", "statement_type": "part_to_part_ratio", "tigers": 240, "lions": 160},
                {"id": "6B", "statement_type": "additive_difference", "difference": 80, "larger_quantity": "Tigers"},
                {"id": "7A", "statement_type": "part_to_part_ratio", "tigers": 3, "lions": 2},
                {"id": "7B", "statement_type": "part_to_whole_ratio", "tigers": 3, "total_votes": 5},
            ],
            "required_actions": ["Describe each statement.", "Classify each relationship.", "Convert valid ratios among words, colon, and fractional forms with labels.", "Decide which mascot was preferred."],
            "required_representation": "vote_relationship_table",
            "response_mode": ["classification", "labeled_ratio_forms", "short_explanation"],
        },
        visual_id="G6.M2.VISUAL.VOTE_TABLE",
        prerequisites=["G6.M2.PREQ.QTY_LABEL", "G6.M2.PREQ.RELATIONSHIP_TYPE"],
        misconceptions=["G6.M2.MIS.ADDITIVE_DIFFERENCE", "G6.M2.MIS.PART_WHOLE", "G6.M2.MIS.RATIO_ORDER"],
        vocabulary=["G6.M2.VOC.RATIO", "G6.M2.VOC.PART_TO_PART", "G6.M2.VOC.PART_TO_WHOLE"],
        evidence={
            "rule_id": "G6.M2.EVIDENCE.R1B",
            "minimum_evidence": ["statement_classification", "two_labeled_ratio_forms", "additive_difference_rejected_as_ratio"],
            "must_not_auto_master": "A correct numerical simplification without statement classification is insufficient.",
            "events": ["relationship_classified", "ratio_form_converted", "additive_vs_multiplicative_distinguished"],
        },
        hints=[
            ("clarify_task", "Read one vote statement at a time. Does it tell a difference, two parts, or a part out of all votes?"),
            ("activate_prerequisite", "For ‘3 out of 5,’ what does 5 represent: another mascot’s votes or all votes?"),
            ("offer_representation", "Place each statement in the vote table before converting it. Keep Tigers, Lions, and total votes in separate columns."),
            ("guide_next_operation", "Only after you identify the two compared quantities should you write the colon or fraction form in that same order."),
            ("model_first_step", "‘80 more Tigers than Lions’ describes a difference, not a ratio. Use that same test on the next statement."),
        ],
    ),
    record(
        "G6.M2.TASK.R2A",
        lesson_id="M2.T1.L3",
        micro_skill_id="G6.M2.R2",
        student_pages=(243, 244),
        teacher_pages=(243, 244),
        activity_code="3.1",
        title="Using Drawings to Model Equivalent Ratios and Rates — Muffin Combos",
        summary="Repeated muffin groups connect a drawing to equivalent relationships, including a fractional number of groups.",
        spec={
            "source_task_type": "licensed_textbook_anchor",
            "student_prompt_storage_policy": "assemble_from_structured_fields_only; do_not_send_the_pdf_to_the_model",
            "context": "One muffin combo contains 4 muffins and feeds 4 people.",
            "base_pair": [{"name": "muffin combos", "value": 1}, {"name": "people fed", "value": 4}],
            "subtasks": [
                {"given": {"friends": 6}, "find": "muffin_combos_needed", "representation": "drawing"},
                {"given": {"muffin_combos": "2 3/4"}, "find": "people_fed", "representation": "drawing"},
            ],
            "required_actions": ["Draw the relationship.", "Scale corresponding quantities.", "Explain how the drawing shows the relationship."],
            "required_representation": "muffin_combo_groups",
            "response_mode": ["student_drawn_model", "corresponding_pairs", "short_explanation"],
        },
        visual_id="G6.M2.VISUAL.MUFFIN_GROUPS",
        prerequisites=["G6.M2.PREQ.COMMON_FACTOR", "G6.M2.PREQ.MODEL_PAIRS"],
        misconceptions=["G6.M2.MIS.ADDITIVE_SCALING", "G6.M2.MIS.ONE_TERM_SCALED"],
        vocabulary=["G6.M2.VOC.EQUIVALENT_RATIO", "G6.M2.VOC.SCALE_FACTOR", "G6.M2.VOC.RATIO"],
        evidence={
            "rule_id": "G6.M2.EVIDENCE.R2A",
            "minimum_evidence": ["model_contains_corresponding_groups", "common_factor_or_partition", "explanation_links_model_to_pair"],
            "must_not_auto_master": "A final quantity without a model or evidence of the common factor is insufficient.",
            "events": ["model_completed", "common_factor_preserved", "fractional_group_reasoned"],
        },
        hints=[
            ("clarify_task", "What are the two quantities your drawing must connect: muffin combos and what?"),
            ("activate_prerequisite", "For one combo, how many people are fed? Keep that same relationship for every complete or partial combo."),
            ("offer_representation", "Draw one equal group of 4 muffins with 4 matching people. Repeat or partition that group as needed."),
            ("guide_next_operation", "If the number of combos is multiplied by a factor, multiply the number of people by that same factor."),
            ("model_first_step", "Start with one combo matched to 4 people. Show the next equal combo before deciding how to represent the remaining part."),
        ],
    ),
    record(
        "G6.M2.TASK.R2B",
        lesson_id="M2.T1.L6",
        micro_skill_id="G6.M2.R2",
        student_pages=(310, 310),
        teacher_pages=(310, 310),
        activity_code="Talk the Talk",
        title="In Goes the Kitchen Sink — Four Equivalent-Ratio Representations",
        summary="A red-to-blue marble ratio is scaled up and down in a graph, double number line, table, and scale organizer.",
        spec={
            "source_task_type": "licensed_textbook_anchor",
            "student_prompt_storage_policy": "assemble_from_structured_fields_only; do_not_send_the_pdf_to_the_model",
            "context": "A collection has 6 red marbles for every 9 blue marbles.",
            "base_ratio": [{"name": "red marbles", "value": 6}, {"name": "blue marbles", "value": 9}],
            "required_actions": ["Make one equivalent ratio with larger numbers.", "Make one equivalent ratio with smaller numbers.", "Use a selected model to show how both were determined."],
            "permitted_representations": ["scale_up_scale_down", "ratio_table", "double_number_line", "coordinate_graph"],
            "response_mode": ["two_equivalent_ratios", "selected_representation", "short_explanation"],
        },
        visual_id="G6.M2.VISUAL.EQUIVALENCE_ORGANIZER",
        prerequisites=["G6.M2.PREQ.COMMON_FACTOR", "G6.M2.PREQ.MODEL_PAIRS"],
        misconceptions=["G6.M2.MIS.ADDITIVE_SCALING", "G6.M2.MIS.ONE_TERM_SCALED"],
        vocabulary=["G6.M2.VOC.EQUIVALENT_RATIO", "G6.M2.VOC.SCALE_FACTOR", "G6.M2.VOC.DOUBLE_NUMBER_LINE", "G6.M2.VOC.RATIO_TABLE"],
        evidence={
            "rule_id": "G6.M2.EVIDENCE.R2B",
            "minimum_evidence": ["one_larger_equivalent_ratio", "one_smaller_equivalent_ratio", "same_factor_verified", "representation_completed"],
            "must_not_auto_master": "Both ratio terms must be scaled by the same factor; a graph/table with unpaired values is insufficient.",
            "events": ["scale_factor_used", "larger_ratio_valid", "smaller_ratio_valid", "representation_used"],
        },
        hints=[
            ("clarify_task", "Your two new ratios must keep red marbles compared with blue marbles in the same order."),
            ("activate_prerequisite", "What single factor changes 6 to a larger or smaller red-marble amount?"),
            ("offer_representation", "Choose one organizer. In each row or matched mark, keep the red and blue values together."),
            ("guide_next_operation", "Apply the same factor that changed 6 to the 9 blue marbles too."),
            ("model_first_step", "To make a smaller equivalent ratio, divide both 6 and 9 by the same factor. Record the two matching results in your chosen model."),
        ],
    ),
    record(
        "G6.M2.TASK.R3A",
        lesson_id="M2.T3.L2",
        micro_skill_id="G6.M2.R3",
        student_pages=(416, 418),
        teacher_pages=(416, 418),
        activity_code="2.1",
        title="Using Models to Estimate Unit Rates — Detergent",
        summary="Two detergent packages make both cost per ounce and ounces per dollar meaningful ways to compare value.",
        spec={
            "source_task_type": "licensed_textbook_anchor",
            "student_prompt_storage_policy": "assemble_from_structured_fields_only; do_not_send_the_pdf_to_the_model",
            "context": "A detergent brand is sold in two sizes.",
            "exact_options": [
                {"label": "larger", "fluid_ounces": 26, "price_dollars": 9.75},
                {"label": "smaller", "fluid_ounces": 20.5, "price_dollars": 7.25},
            ],
            "source_estimation_models": [
                {"label": "larger", "fluid_ounces": 25, "price_dollars": 10},
                {"label": "smaller", "fluid_ounces": 21, "price_dollars": 7},
            ],
            "required_actions": ["Estimate and calculate the unit rates in both orientations.", "Compare the two purchase options.", "Explain why the selected orientation supports the decision."],
            "required_representation": "detergent_strip_model",
            "response_mode": ["unit_rate_with_units", "comparison", "short_explanation"],
        },
        visual_id="G6.M2.VISUAL.DETERGENT_STRIP",
        prerequisites=["G6.M2.PREQ.DIVISION_UNITS", "G6.M2.PREQ.RATE_ORIENTATION"],
        misconceptions=["G6.M2.MIS.UNITS_OMITTED", "G6.M2.MIS.RECIPROCAL_WRONG"],
        vocabulary=["G6.M2.VOC.RATE", "G6.M2.VOC.UNIT_RATE", "G6.M2.VOC.PER"],
        evidence={
            "rule_id": "G6.M2.EVIDENCE.R3A",
            "minimum_evidence": ["two_unit_rate_orientations", "units_included", "comparison_uses_relevant_orientation"],
            "must_not_auto_master": "A bare decimal or a correct reciprocal rate that does not support the decision is insufficient.",
            "events": ["price_per_ounce_interpreted", "ounces_per_dollar_interpreted", "best_buy_justified"],
        },
        hints=[
            ("clarify_task", "Decide whether you are comparing dollars for one ounce or ounces for one dollar. Both are rates, but state which one answers your choice."),
            ("activate_prerequisite", "In a unit rate, which quantity should become one in the rate you are about to write?"),
            ("offer_representation", "Use the detergent strip: place the total price over the total fluid ounces, then mark one fluid ounce or one dollar."),
            ("guide_next_operation", "Divide the quantity you want ‘per one’ by the other quantity so the denominator unit becomes one."),
            ("model_first_step", "For the larger bottle, begin with dollars divided by fluid ounces to describe the cost of one fluid ounce. Keep the dollar and ounce units in your answer."),
        ],
    ),
    record(
        "G6.M2.TASK.R3B",
        lesson_id="M2.T3.L2",
        micro_skill_id="G6.M2.R3",
        student_pages=(419, 420),
        teacher_pages=(419, 420),
        activity_code="2.2",
        title="Writing Unit Rates — Useful Orientation",
        summary="Price/item and item/dollar pairs show that a valid reciprocal rate may still be the wrong answer for a question.",
        spec={
            "source_task_type": "licensed_textbook_anchor",
            "student_prompt_storage_policy": "assemble_from_structured_fields_only; do_not_send_the_pdf_to_the_model",
            "contexts": [
                {"item": "vitamins", "quantity": 250, "price_dollars": 12.50},
                {"item": "AAA batteries", "quantity": 40, "price_dollars": 25.95},
                {"item": "toilet-paper rolls", "quantity": 24, "price_dollars": 16.25},
                {"item": "business cards", "quantity": 500, "price_dollars": 19.95},
            ],
            "required_actions": ["Calculate price per item.", "Calculate items per dollar.", "Identify which orientation answers a stated question and explain why."],
            "required_representation": "two_orientation_unit_rate_table",
            "response_mode": ["two_labeled_unit_rates", "orientation_choice", "short_explanation"],
        },
        visual_id="G6.M2.VISUAL.UNIT_RATE_TABLE",
        prerequisites=["G6.M2.PREQ.DIVISION_UNITS", "G6.M2.PREQ.RATE_ORIENTATION"],
        misconceptions=["G6.M2.MIS.RECIPROCAL_WRONG", "G6.M2.MIS.UNITS_OMITTED"],
        vocabulary=["G6.M2.VOC.RATE", "G6.M2.VOC.UNIT_RATE", "G6.M2.VOC.PER"],
        evidence={
            "rule_id": "G6.M2.EVIDENCE.R3B",
            "minimum_evidence": ["two_reciprocal_rates", "unit_rate_denominator_is_one", "orientation_matches_question"],
            "must_not_auto_master": "Both reciprocal calculations can be numerically valid; only the rate that answers the prompt meets the orientation criterion.",
            "events": ["reciprocal_pair_calculated", "question_matched_to_rate", "units_preserved"],
        },
        hints=[
            ("clarify_task", "Read the question after you make the two rates. Does it ask about the cost of one item or the number of items for one dollar?"),
            ("activate_prerequisite", "What two units are being compared, and which one should be the ‘one’ in each rate?"),
            ("offer_representation", "Use the two-column table: one column is dollars per item; the other is items per dollar."),
            ("guide_next_operation", "For cost per item, divide dollars by items. For items per dollar, reverse the division and relabel the quotient."),
            ("model_first_step", "For 250 vitamins costing $12.50, start the first column as dollars divided by vitamins. Then explain what that quotient means before filling the second column."),
        ],
    ),
    record(
        "G6.M2.TASK.R4A",
        lesson_id="M2.T1.L6",
        micro_skill_id="G6.M2.R4",
        student_pages=(306, 306),
        teacher_pages=(306, 306),
        activity_code="6.3",
        title="Comparing Rates with Double Number Lines — Showerheads",
        summary="Three showerhead rates require comparison in gallons per minute and a double-number-line justification.",
        spec={
            "source_task_type": "licensed_textbook_anchor",
            "student_prompt_storage_policy": "assemble_from_structured_fields_only; do_not_send_the_pdf_to_the_model",
            "context": "Three showerheads use water at different rates.",
            "models": [
                {"label": "first", "gallons": 20, "minutes": 5},
                {"label": "second", "gallons": 25, "minutes": 10},
                {"label": "third", "gallons": 8, "minutes": 5},
            ],
            "required_actions": ["Determine which showerhead uses the least water per minute.", "Complete or interpret a double number line for each model.", "Justify the comparison with units."],
            "required_representation": "three_double_number_lines",
            "response_mode": ["completed_double_number_lines", "rate_comparison", "short_justification"],
        },
        visual_id="G6.M2.VISUAL.SHOWERHEAD_DNL",
        prerequisites=["G6.M2.PREQ.COMMON_UNIT", "G6.M2.PREQ.MODEL_PAIRS"],
        misconceptions=["G6.M2.MIS.TOTALS_NOT_RATES", "G6.M2.MIS.DOUBLE_LINE_UNLINKED"],
        vocabulary=["G6.M2.VOC.RATE", "G6.M2.VOC.UNIT_RATE", "G6.M2.VOC.DOUBLE_NUMBER_LINE", "G6.M2.VOC.PER"],
        evidence={
            "rule_id": "G6.M2.EVIDENCE.R4A",
            "minimum_evidence": ["linked_double_number_line", "gallons_per_minute", "least_rate_selection", "unit_based_justification"],
            "must_not_auto_master": "The correct showerhead selected without a linked representation and unit-rate comparison is incomplete evidence.",
            "events": ["double_number_line_completed", "common_unit_found", "rate_comparison_justified"],
        },
        hints=[
            ("clarify_task", "The question is not asking which showerhead uses the fewest total gallons in its listed time. It asks for gallons for one minute."),
            ("activate_prerequisite", "Choose the same time amount for all three models. What time amount would make the rates easy to compare?"),
            ("offer_representation", "On each double number line, align a time mark with its matching gallons mark before moving to the next equal interval."),
            ("guide_next_operation", "Find the gallons value that corresponds to 1 minute for each showerhead, then compare those three values."),
            ("model_first_step", "For the first showerhead, use the 5-minute mark and 20-gallon mark to find the matching amount for 1 minute on the same pair of lines."),
        ],
    ),
    record(
        "G6.M2.TASK.R4B",
        lesson_id="M2.T1.L6",
        micro_skill_id="G6.M2.R4",
        student_pages=(304, 305),
        teacher_pages=(304, 305),
        activity_code="6.2",
        title="Choosing a Strategy to Solve Rate Problems — Water-Use Graphs",
        summary="Coordinate graphs represent constant water-use rates and support forward and reverse reasoning.",
        spec={
            "source_task_type": "licensed_textbook_anchor",
            "student_prompt_storage_policy": "assemble_from_structured_fields_only; do_not_send_the_pdf_to_the_model",
            "graph_sets": [
                {"context": "toilet flushes", "x_axis": "flushes", "y_axis": "water gallons", "points": [[1, 3], [2, 6], [3, 9], [4, 12]], "forward_query": {"flushes": 8}, "reverse_query": {"water_gallons": 18}},
                {"context": "loads of laundry", "x_axis": "loads", "y_axis": "water gallons", "points": [[2, 18], [3, 27], [4, 36]], "forward_query": {"loads": 7}, "reverse_query": {"water_gallons": 45}},
            ],
            "required_actions": ["Write each point as an ordered rate.", "Describe what is constant about the rates.", "Solve one forward and one reverse rate question and explain the strategy."],
            "required_representation": "coordinate_rate_graph",
            "response_mode": ["ordered_rate_pairs", "constant_rate_statement", "forward_reverse_solution"],
        },
        visual_id="G6.M2.VISUAL.WATER_RATE_GRAPH",
        prerequisites=["G6.M2.PREQ.GRAPH_AXES", "G6.M2.PREQ.COMMON_UNIT"],
        misconceptions=["G6.M2.MIS.GRAPH_AXIS_SWAP", "G6.M2.MIS.TOTALS_NOT_RATES"],
        vocabulary=["G6.M2.VOC.RATE", "G6.M2.VOC.COORDINATE_PAIR", "G6.M2.VOC.PER"],
        evidence={
            "rule_id": "G6.M2.EVIDENCE.R4B",
            "minimum_evidence": ["axis_order_preserved", "equivalent_rates_noticed", "forward_query_solved", "reverse_query_solved"],
            "must_not_auto_master": "A plotted or read point alone is insufficient; require a consistent-rate claim plus forward and inverse use.",
            "events": ["graph_point_read", "constant_rate_recognized", "forward_rate_reasoning", "reverse_rate_reasoning"],
        },
        hints=[
            ("clarify_task", "Read the labels before reading a point: what does the horizontal value count, and what does the vertical value measure?"),
            ("activate_prerequisite", "For one point, say the relationship in words: how many gallons for how many flushes or loads?"),
            ("offer_representation", "Trace from one plotted point to each axis, then record the pair in the same horizontal-then-vertical order."),
            ("guide_next_operation", "Use two points to check whether the gallons-per-flush or gallons-per-load rate stays the same."),
            ("model_first_step", "Start with the first toilet point: match 1 flush with 3 gallons. Use that relationship to explain what one more equal step would represent."),
        ],
    ),
]


def js(value: Any) -> str:
    """Return a safely quoted JSONB SQL literal."""
    encoded = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return "'" + encoded.replace("'", "''") + "'::jsonb"


def qs(value: str | None) -> str:
    if value is None:
        return "null"
    return "'" + str(value).replace("'", "''") + "'"


def enum_array(values: list[str]) -> str:
    return "array[" + ",".join(qs(value) for value in values) + "]::text[]"


def build_sql() -> str:
    lines: list[str] = [
        "-- MathBridge Grade 6 Module 2 source-task graph.",
        "-- Generated by scripts/build_g6m2_source_task_migration.py; do not hand-edit.",
        "-- Safe to re-run. It preserves teacher review decisions and never modifies student profile, memory, or session rows.",
        "",
        "begin;",
        "",
        "create table if not exists public.curriculum_source_tasks (",
        "  source_task_id text primary key,",
        "  student_source_id text not null references public.curriculum_sources(source_id),",
        "  teacher_source_id text not null references public.curriculum_sources(source_id),",
        "  lesson_id text not null references public.curriculum_lessons(lesson_id),",
        "  activity_code text not null,",
        "  canonical_title text not null,",
        "  student_page_start integer not null check (student_page_start > 0),",
        "  student_page_end integer not null check (student_page_end >= student_page_start),",
        "  teacher_page_start integer not null check (teacher_page_start > 0),",
        "  teacher_page_end integer not null check (teacher_page_end >= teacher_page_start),",
        "  task_summary text not null,",
        "  task_spec jsonb not null,",
        "  adaptation_mode text not null default 'blocked_pending_source_review' check (adaptation_mode in ('blocked_pending_source_review','unchanged_source','faithful_digital_adaptation','approved_transfer')),",
        "  teacher_review_status text not null default 'pending' check (teacher_review_status in ('pending','approved','revised','rejected')),",
        "  runtime_enabled boolean not null default false,",
        "  reviewed_by text,",
        "  reviewed_at timestamptz,",
        "  updated_at timestamptz not null default now(),",
        "  check (runtime_enabled = false or teacher_review_status = 'approved')",
        ");",
        "",
        "create table if not exists public.curriculum_source_task_micro_skills (",
        "  source_task_id text not null references public.curriculum_source_tasks(source_task_id) on delete cascade,",
        "  micro_skill_id text not null references public.curriculum_micro_skills(micro_skill_id),",
        "  is_primary boolean not null default false,",
        "  sequence_in_skill smallint not null check (sequence_in_skill > 0),",
        "  primary key (source_task_id, micro_skill_id),",
        "  unique (micro_skill_id, sequence_in_skill)",
        ");",
        "",
        "create table if not exists public.curriculum_source_task_prerequisites (",
        "  source_task_id text not null references public.curriculum_source_tasks(source_task_id) on delete cascade,",
        "  prerequisite_id text not null references public.curriculum_prerequisites(prerequisite_id),",
        "  primary key (source_task_id, prerequisite_id)",
        ");",
        "",
        "create table if not exists public.curriculum_source_task_misconceptions (",
        "  source_task_id text not null references public.curriculum_source_tasks(source_task_id) on delete cascade,",
        "  misconception_id text not null references public.curriculum_misconceptions(misconception_id),",
        "  confirmation_required boolean not null default true,",
        "  primary key (source_task_id, misconception_id)",
        ");",
        "",
        "create table if not exists public.curriculum_source_task_vocabulary (",
        "  source_task_id text not null references public.curriculum_source_tasks(source_task_id) on delete cascade,",
        "  vocabulary_id text not null references public.curriculum_vocabulary(vocabulary_id),",
        "  is_required_before_procedural_hint boolean not null default false,",
        "  primary key (source_task_id, vocabulary_id)",
        ");",
        "",
        "create table if not exists public.curriculum_source_task_visuals (",
        "  source_task_id text not null references public.curriculum_source_tasks(source_task_id) on delete cascade,",
        "  visual_id text not null references public.curriculum_visuals(visual_id),",
        "  visual_role text not null check (visual_role in ('required','optional','teacher_reference')),",
        "  primary key (source_task_id, visual_id),",
        "  unique (source_task_id, visual_id)",
        ");",
        "",
        "create table if not exists public.curriculum_source_task_hints (",
        "  hint_id text primary key,",
        "  source_task_id text not null references public.curriculum_source_tasks(source_task_id) on delete cascade,",
        "  micro_skill_id text not null references public.curriculum_micro_skills(micro_skill_id),",
        "  level smallint not null check (level between 1 and 5),",
        "  purpose text not null check (purpose in ('clarify_task','activate_prerequisite','offer_representation','guide_next_operation','model_first_step')),",
        "  hint_text text not null,",
        "  visual_id text references public.curriculum_visuals(visual_id),",
        "  teacher_review_status text not null default 'pending' check (teacher_review_status in ('pending','approved','revised','rejected')),",
        "  runtime_enabled boolean not null default false,",
        "  updated_at timestamptz not null default now(),",
        "  unique (source_task_id, level),",
        "  unique (source_task_id, hint_id),",
        "  foreign key (source_task_id, visual_id) references public.curriculum_source_task_visuals(source_task_id, visual_id),",
        "  check (runtime_enabled = false or teacher_review_status = 'approved')",
        ");",
        "",
        "create table if not exists public.curriculum_source_task_evidence_rules (",
        "  evidence_rule_id text primary key,",
        "  source_task_id text not null references public.curriculum_source_tasks(source_task_id) on delete cascade,",
        "  micro_skill_id text not null references public.curriculum_micro_skills(micro_skill_id),",
        "  rule_spec jsonb not null,",
        "  teacher_review_status text not null default 'pending' check (teacher_review_status in ('pending','approved','revised','rejected')),",
        "  runtime_enabled boolean not null default false,",
        "  updated_at timestamptz not null default now(),",
        "  unique (source_task_id, micro_skill_id),",
        "  unique (source_task_id, evidence_rule_id),",
        "  check (runtime_enabled = false or teacher_review_status = 'approved')",
        ");",
        "",
        "alter table public.curriculum_source_tasks enable row level security;",
        "alter table public.curriculum_source_task_micro_skills enable row level security;",
        "alter table public.curriculum_source_task_prerequisites enable row level security;",
        "alter table public.curriculum_source_task_misconceptions enable row level security;",
        "alter table public.curriculum_source_task_vocabulary enable row level security;",
        "alter table public.curriculum_source_task_visuals enable row level security;",
        "alter table public.curriculum_source_task_hints enable row level security;",
        "alter table public.curriculum_source_task_evidence_rules enable row level security;",
        "",
        "create index if not exists curriculum_source_tasks_lesson_idx on public.curriculum_source_tasks(lesson_id);",
        "create index if not exists curriculum_source_task_skill_idx on public.curriculum_source_task_micro_skills(micro_skill_id, sequence_in_skill);",
        "create index if not exists curriculum_source_task_hints_task_idx on public.curriculum_source_task_hints(source_task_id, level);",
        "create index if not exists curriculum_source_task_evidence_skill_idx on public.curriculum_source_task_evidence_rules(micro_skill_id);",
        "",
        "-- Preserve legacy learning events while giving all new pilot evidence a referential path.",
        "alter table public.learning_evidence_events add column if not exists source_task_id text;",
        "alter table public.learning_evidence_events add column if not exists evidence_rule_id text;",
        "alter table public.learning_evidence_events add column if not exists source_task_hint_id text;",
        "alter table public.learning_evidence_events add column if not exists visual_id text;",
        "",
        "do $$ begin",
        "  if not exists (select 1 from pg_constraint where conname = 'learning_evidence_events_source_task_fk') then",
        "    alter table public.learning_evidence_events add constraint learning_evidence_events_source_task_fk foreign key (source_task_id) references public.curriculum_source_tasks(source_task_id);",
        "  end if;",
        "  if not exists (select 1 from pg_constraint where conname = 'learning_evidence_events_task_rule_fk') then",
        "    alter table public.learning_evidence_events add constraint learning_evidence_events_task_rule_fk foreign key (source_task_id, evidence_rule_id) references public.curriculum_source_task_evidence_rules(source_task_id, evidence_rule_id);",
        "  end if;",
        "  if not exists (select 1 from pg_constraint where conname = 'learning_evidence_events_task_hint_fk') then",
        "    alter table public.learning_evidence_events add constraint learning_evidence_events_task_hint_fk foreign key (source_task_id, source_task_hint_id) references public.curriculum_source_task_hints(source_task_id, hint_id);",
        "  end if;",
        "  if not exists (select 1 from pg_constraint where conname = 'learning_evidence_events_task_visual_fk') then",
        "    alter table public.learning_evidence_events add constraint learning_evidence_events_task_visual_fk foreign key (source_task_id, visual_id) references public.curriculum_source_task_visuals(source_task_id, visual_id);",
        "  end if;",
        "end $$;",
        "",
    ]

    lines.append("-- Source rows retain existing Storage locations; no PDF is uploaded or duplicated by this migration.")
    for item in SOURCE_ROWS:
        lines.append(
            "insert into public.curriculum_sources (source_id,payload) values "
            f"({qs(item['id'])},{js(item['payload'])}) on conflict (source_id) do nothing;"
        )
    lines.append("")

    lines.append("-- Course hierarchy references required by foreign keys.")
    for item in LESSONS:
        lines.append(
            "insert into public.curriculum_lessons (lesson_id,payload) values "
            f"({qs(item['id'])},{js(item['payload'])}) on conflict (lesson_id) do nothing;"
        )
    lines.append("")

    lines.append("-- Four pending pilot micro-skills. These are governed records, not runtime switches.")
    for item in MICRO_SKILLS:
        lines.append(
            "insert into public.curriculum_micro_skills (micro_skill_id,payload,teacher_review_status,runtime_enabled) values "
            f"({qs(item['id'])},{js(item['payload'])},'pending',false) on conflict (micro_skill_id) do nothing;"
        )
    lines.append("")

    lines.append("-- Canonical support records referenced by the source-task graph.")
    for item in PREREQUISITES:
        payload = {
            "prerequisite_id": item["id"],
            "prerequisite_label": item["args"][0],
            "teacher_review_status": "pending",
            "runtime_enabled": False,
        }
        lines.append(
            "insert into public.curriculum_prerequisites (prerequisite_id,payload,teacher_review_status,runtime_enabled) values "
            f"({qs(item['id'])},{js(payload)},'pending',false) on conflict (prerequisite_id) do nothing;"
        )
    for item in MISCONCEPTIONS:
        payload = {
            "misconception_id": item["id"],
            "error_pattern": item["args"][0],
            "confirm_question": item["args"][1],
            "teacher_review_status": "pending",
            "runtime_enabled": False,
        }
        lines.append(
            "insert into public.curriculum_misconceptions (misconception_id,payload,teacher_review_status,runtime_enabled) values "
            f"({qs(item['id'])},{js(payload)},'pending',false) on conflict (misconception_id) do nothing;"
        )
    for item in VOCABULARY:
        payload = {
            "vocabulary_id": item["id"],
            "canonical_term": item["args"][0],
            "student_friendly_definition_en": item["args"][1],
            "teacher_review_status": "pending",
            "runtime_enabled": False,
        }
        lines.append(
            "insert into public.curriculum_vocabulary (vocabulary_id,payload,teacher_review_status,runtime_enabled) values "
            f"({qs(item['id'])},{js(payload)},'pending',false) on conflict (vocabulary_id) do nothing;"
        )
    for item in VISUALS:
        payload = {
            "visual_id": item["id"],
            "canonical_name": item["args"][0],
            "use_when": item["args"][1],
            "avoid_when": item["args"][2],
            "renderer": item["args"][3],
            "source_task_graph": "G6 Module 2 actual textbook task anchor",
            "teacher_review_status": "pending",
            "runtime_enabled": False,
        }
        lines.append(
            "insert into public.curriculum_visuals (visual_id,payload,teacher_review_status,runtime_enabled) values "
            f"({qs(item['id'])},{js(payload)},'pending',false) on conflict (visual_id) do nothing;"
        )
    lines.append("")

    lines.append("-- Eight actual source tasks and their foreign-key graph.")
    for sequence, task in enumerate(TASKS, start=1):
        payload = {
            "source_task_id": task["id"],
            "student_source_id": "G6_R030",
            "teacher_source_id": "G6_R039",
            "lesson_id": task["lesson_id"],
            "activity_code": task["activity_code"],
            "canonical_title": task["title"],
            "task_summary": task["summary"],
            "task_spec": task["spec"],
            "source_provenance": {
                "student_edition": {"source_id": "G6_R030", "print_pages": list(task["student_pages"])},
                "teacher_edition": {"source_id": "G6_R039", "print_pages": list(task["teacher_pages"])},
                "source_text_storage": "private Supabase Storage; use the existing registered source object rather than duplicating raw files",
            },
            "teacher_review_status": "pending",
            "runtime_enabled": False,
        }
        lines.append(
            "insert into public.curriculum_source_tasks (source_task_id,student_source_id,teacher_source_id,lesson_id,activity_code,canonical_title,student_page_start,student_page_end,teacher_page_start,teacher_page_end,task_summary,task_spec,teacher_review_status,runtime_enabled) values "
            f"({qs(task['id'])},'G6_R030','G6_R039',{qs(task['lesson_id'])},{qs(task['activity_code'])},{qs(task['title'])},{task['student_pages'][0]},{task['student_pages'][1]},{task['teacher_pages'][0]},{task['teacher_pages'][1]},{qs(task['summary'])},{js(task['spec'])},'pending',false) "
            "on conflict (source_task_id) do update set student_source_id=excluded.student_source_id,teacher_source_id=excluded.teacher_source_id,lesson_id=excluded.lesson_id,activity_code=excluded.activity_code,canonical_title=excluded.canonical_title,student_page_start=excluded.student_page_start,student_page_end=excluded.student_page_end,teacher_page_start=excluded.teacher_page_start,teacher_page_end=excluded.teacher_page_end,task_summary=excluded.task_summary,task_spec=excluded.task_spec,updated_at=now();"
        )
        lines.append(
            "insert into public.curriculum_source_task_micro_skills (source_task_id,micro_skill_id,is_primary,sequence_in_skill) values "
            f"({qs(task['id'])},{qs(task['micro_skill_id'])},{'true' if task['id'].endswith('A') else 'false'},{1 if task['id'].endswith('A') else 2}) on conflict (source_task_id,micro_skill_id) do nothing;"
        )
        for prerequisite_id in task["prerequisites"]:
            lines.append(
                "insert into public.curriculum_source_task_prerequisites (source_task_id,prerequisite_id) values "
                f"({qs(task['id'])},{qs(prerequisite_id)}) on conflict do nothing;"
            )
        for misconception_id in task["misconceptions"]:
            lines.append(
                "insert into public.curriculum_source_task_misconceptions (source_task_id,misconception_id,confirmation_required) values "
                f"({qs(task['id'])},{qs(misconception_id)},true) on conflict do nothing;"
            )
        for vocabulary_id in task["vocabulary"]:
            lines.append(
                "insert into public.curriculum_source_task_vocabulary (source_task_id,vocabulary_id,is_required_before_procedural_hint) values "
                f"({qs(task['id'])},{qs(vocabulary_id)},true) on conflict do nothing;"
            )
        lines.append(
            "insert into public.curriculum_source_task_visuals (source_task_id,visual_id,visual_role) values "
            f"({qs(task['id'])},{qs(task['visual_id'])},'required') on conflict do nothing;"
        )
        for level, (purpose, hint_text) in enumerate(task["hints"], start=1):
            hint_id = f"{task['id']}.H{level}"
            visual_id = task["visual_id"] if level == 3 else None
            lines.append(
                "insert into public.curriculum_source_task_hints (hint_id,source_task_id,micro_skill_id,level,purpose,hint_text,visual_id,teacher_review_status,runtime_enabled) values "
                f"({qs(hint_id)},{qs(task['id'])},{qs(task['micro_skill_id'])},{level},{qs(purpose)},{qs(hint_text)},{qs(visual_id)},'pending',false) on conflict (hint_id) do nothing;"
            )
        rule = dict(task["evidence"])
        evidence_rule_id = rule.pop("rule_id")
        lines.append(
            "insert into public.curriculum_source_task_evidence_rules (evidence_rule_id,source_task_id,micro_skill_id,rule_spec,teacher_review_status,runtime_enabled) values "
            f"({qs(evidence_rule_id)},{qs(task['id'])},{qs(task['micro_skill_id'])},{js(rule)},'pending',false) on conflict (evidence_rule_id) do nothing;"
        )
        lines.append("")

    lines.extend([
        "-- Runtime-facing views remain empty until a teacher approves AND enables every governed record.",
        "create or replace view public.curriculum_runtime_source_tasks as",
        "select t.source_task_id,t.lesson_id,t.activity_code,t.canonical_title,t.student_page_start,t.student_page_end,t.task_summary,t.task_spec,link.micro_skill_id,link.is_primary,link.sequence_in_skill",
        "from public.curriculum_source_tasks t",
        "join public.curriculum_source_task_micro_skills link on link.source_task_id=t.source_task_id",
        "join public.curriculum_micro_skills skill on skill.micro_skill_id=link.micro_skill_id",
        "where t.teacher_review_status='approved' and t.runtime_enabled=true",
        "  and skill.teacher_review_status='approved' and skill.runtime_enabled=true;",
        "",
        "create or replace view public.curriculum_runtime_source_task_prerequisites as",
        "select link.source_task_id,link.prerequisite_id,p.payload as prerequisite_payload",
        "from public.curriculum_source_task_prerequisites link",
        "join public.curriculum_source_tasks t on t.source_task_id=link.source_task_id",
        "join public.curriculum_source_task_micro_skills task_skill on task_skill.source_task_id=link.source_task_id",
        "join public.curriculum_micro_skills skill on skill.micro_skill_id=task_skill.micro_skill_id",
        "join public.curriculum_prerequisites p on p.prerequisite_id=link.prerequisite_id",
        "where t.teacher_review_status='approved' and t.runtime_enabled=true",
        "  and skill.teacher_review_status='approved' and skill.runtime_enabled=true",
        "  and p.teacher_review_status='approved' and p.runtime_enabled=true;",
        "",
        "create or replace view public.curriculum_runtime_source_task_misconceptions as",
        "select link.source_task_id,link.misconception_id,link.confirmation_required,m.payload as misconception_payload",
        "from public.curriculum_source_task_misconceptions link",
        "join public.curriculum_source_tasks t on t.source_task_id=link.source_task_id",
        "join public.curriculum_source_task_micro_skills task_skill on task_skill.source_task_id=link.source_task_id",
        "join public.curriculum_micro_skills skill on skill.micro_skill_id=task_skill.micro_skill_id",
        "join public.curriculum_misconceptions m on m.misconception_id=link.misconception_id",
        "where t.teacher_review_status='approved' and t.runtime_enabled=true",
        "  and skill.teacher_review_status='approved' and skill.runtime_enabled=true",
        "  and m.teacher_review_status='approved' and m.runtime_enabled=true;",
        "",
        "create or replace view public.curriculum_runtime_source_task_vocabulary as",
        "select link.source_task_id,link.vocabulary_id,link.is_required_before_procedural_hint,v.payload as vocabulary_payload",
        "from public.curriculum_source_task_vocabulary link",
        "join public.curriculum_source_tasks t on t.source_task_id=link.source_task_id",
        "join public.curriculum_source_task_micro_skills task_skill on task_skill.source_task_id=link.source_task_id",
        "join public.curriculum_micro_skills skill on skill.micro_skill_id=task_skill.micro_skill_id",
        "join public.curriculum_vocabulary v on v.vocabulary_id=link.vocabulary_id",
        "where t.teacher_review_status='approved' and t.runtime_enabled=true",
        "  and skill.teacher_review_status='approved' and skill.runtime_enabled=true",
        "  and v.teacher_review_status='approved' and v.runtime_enabled=true;",
        "",
        "create or replace view public.curriculum_runtime_source_task_visuals as",
        "select link.source_task_id,link.visual_id,link.visual_role,v.payload as visual_payload",
        "from public.curriculum_source_task_visuals link",
        "join public.curriculum_source_tasks t on t.source_task_id=link.source_task_id",
        "join public.curriculum_source_task_micro_skills task_skill on task_skill.source_task_id=link.source_task_id",
        "join public.curriculum_micro_skills skill on skill.micro_skill_id=task_skill.micro_skill_id",
        "join public.curriculum_visuals v on v.visual_id=link.visual_id",
        "where t.teacher_review_status='approved' and t.runtime_enabled=true",
        "  and skill.teacher_review_status='approved' and skill.runtime_enabled=true",
        "  and v.teacher_review_status='approved' and v.runtime_enabled=true;",
        "",
        "create or replace view public.curriculum_runtime_source_task_hints as",
        "select h.hint_id,h.source_task_id,h.micro_skill_id,h.level,h.purpose,h.hint_text,h.visual_id",
        "from public.curriculum_source_task_hints h",
        "join public.curriculum_source_tasks t on t.source_task_id=h.source_task_id",
        "join public.curriculum_micro_skills skill on skill.micro_skill_id=h.micro_skill_id",
        "left join public.curriculum_visuals v on v.visual_id=h.visual_id",
        "where h.teacher_review_status='approved' and h.runtime_enabled=true",
        "  and t.teacher_review_status='approved' and t.runtime_enabled=true",
        "  and skill.teacher_review_status='approved' and skill.runtime_enabled=true",
        "  and (h.visual_id is null or (v.teacher_review_status='approved' and v.runtime_enabled=true));",
        "",
        "create or replace view public.curriculum_runtime_source_task_evidence_rules as",
        "select r.evidence_rule_id,r.source_task_id,r.micro_skill_id,r.rule_spec",
        "from public.curriculum_source_task_evidence_rules r",
        "join public.curriculum_source_tasks t on t.source_task_id=r.source_task_id",
        "join public.curriculum_micro_skills skill on skill.micro_skill_id=r.micro_skill_id",
        "where r.teacher_review_status='approved' and r.runtime_enabled=true",
        "  and t.teacher_review_status='approved' and t.runtime_enabled=true",
        "  and skill.teacher_review_status='approved' and skill.runtime_enabled=true;",
        "",
        "commit;",
    ])
    return "\n".join(lines) + "\n"


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(build_sql(), encoding="utf-8")
    print(OUTPUT)


if __name__ == "__main__":
    main()
