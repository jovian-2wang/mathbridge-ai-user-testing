"""Offline presentation regressions; approved fixtures captured from runtime data."""
import ast
from copy import deepcopy
from pathlib import Path
import re
from types import SimpleNamespace
from typing import Any

import pytest

SOURCE = Path(__file__).resolve().parents[1] / "ui/student.py"
TREE = ast.parse(SOURCE.read_text())
NAMES = {
    "_source_task_student_prompt", "_source_task_display_prompt", "_localized_source_task_prompt",
    "_visual_history_owner_problem_text", "latest_visual_for_problem",
    "_tutor_visual_candidate_payloads", "_is_change_visual_request",
    "hide_prior_visuals_for_problem", "append_problem_start",
}
NS = {"re": re}
exec(compile(ast.Module(body=[n for n in TREE.body if isinstance(n, ast.FunctionDef) and n.name in NAMES], type_ignores=[]), str(SOURCE), "exec"), NS)
TUTOR_SOURCE = Path(__file__).resolve().parents[1] / 'ai/hints/tutor_chain.py'
TUTOR_TREE = ast.parse(TUTOR_SOURCE.read_text())
TUTOR_NS = {"Any": Any}
exec(compile(ast.Module(
    body=[
        node for node in TUTOR_TREE.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {
            "_normalize_tutor_visual_candidate",
            "_normalize_tutor_visual_output",
        }
    ],
    type_ignores=[],
), str(TUTOR_SOURCE), "exec"), TUTOR_NS)
render = NS["_source_task_student_prompt"]
FORBIDDEN = ("task_spec", "exact_options", "Base Pair", "Graph Sets", "Forward Query", "Reverse Query", "Subtasks", "Required Actions")
TASKS = {'R2A': {'source_task_id': 'G6.M2.TASK.R2A',
         'canonical_title': 'Using Drawings to Model Equivalent Ratios and Rates — Muffin Combos',
         'task_spec': {'context': 'One muffin combo contains 4 muffins and feeds 4 people.',
                       'subtasks': [{'find': 'muffin_combos_needed',
                                     'given': {'friends': 6},
                                     'representation': 'drawing'},
                                    {'find': 'people_fed',
                                     'given': {'muffin_combos': '2 3/4'},
                                     'representation': 'drawing'}],
                       'base_pair': [{'name': 'muffin combos', 'value': 1},
                                     {'name': 'people fed', 'value': 4}],
                       'response_mode': ['student_drawn_model',
                                         'corresponding_pairs',
                                         'short_explanation'],
                       'required_actions': ['Draw the relationship.',
                                            'Scale corresponding quantities.',
                                            'Explain how the drawing shows the relationship.'],
                       'source_task_type': 'licensed_textbook_anchor',
                       'required_representation': 'muffin_combo_groups',
                       'student_prompt_storage_policy': 'assemble_from_structured_fields_only; '
                                                        'do_not_send_the_pdf_to_the_model'}},
 'R3A': {'source_task_id': 'G6.M2.TASK.R3A',
         'canonical_title': 'Using Models to Estimate Unit Rates — Detergent',
         'task_spec': {'context': 'A detergent brand is sold in two sizes.',
                       'exact_options': [{'label': 'larger',
                                          'fluid_ounces': 26,
                                          'price_dollars': 9.75},
                                         {'label': 'smaller',
                                          'fluid_ounces': 20.5,
                                          'price_dollars': 7.25}],
                       'response_mode': ['unit_rate_with_units', 'comparison', 'short_explanation'],
                       'required_actions': ['Estimate and calculate the unit rates in both '
                                            'orientations.',
                                            'Compare the two purchase options.',
                                            'Explain why the selected orientation supports the '
                                            'decision.'],
                       'source_task_type': 'licensed_textbook_anchor',
                       'required_representation': 'detergent_strip_model',
                       'source_estimation_models': [{'label': 'larger',
                                                     'fluid_ounces': 25,
                                                     'price_dollars': 10},
                                                    {'label': 'smaller',
                                                     'fluid_ounces': 21,
                                                     'price_dollars': 7}],
                       'student_prompt_storage_policy': 'assemble_from_structured_fields_only; '
                                                        'do_not_send_the_pdf_to_the_model'}},
 'R4B': {'source_task_id': 'G6.M2.TASK.R4B',
         'canonical_title': 'Choosing a Strategy to Solve Rate Problems — Water-Use Graphs',
         'task_spec': {'graph_sets': [{'points': [[1, 3], [2, 6], [3, 9], [4, 12]],
                                       'x_axis': 'flushes',
                                       'y_axis': 'water gallons',
                                       'context': 'toilet flushes',
                                       'forward_query': {'flushes': 8},
                                       'reverse_query': {'water_gallons': 18}},
                                      {'points': [[2, 18], [3, 27], [4, 36]],
                                       'x_axis': 'loads',
                                       'y_axis': 'water gallons',
                                       'context': 'loads of laundry',
                                       'forward_query': {'loads': 7},
                                       'reverse_query': {'water_gallons': 45}}],
                       'response_mode': ['ordered_rate_pairs',
                                         'constant_rate_statement',
                                         'forward_reverse_solution'],
                       'required_actions': ['Write each point as an ordered rate.',
                                            'Describe what is constant about the rates.',
                                            'Solve one forward and one reverse rate question and '
                                            'explain the strategy.'],
                       'source_task_type': 'licensed_textbook_anchor',
                       'required_representation': 'coordinate_rate_graph',
                       'student_prompt_storage_policy': 'assemble_from_structured_fields_only; '
                                                        'do_not_send_the_pdf_to_the_model'}}}

@pytest.mark.parametrize("key", TASKS)
def test_approved_facts_and_identity(key):
    task = deepcopy(TASKS[key])
    original = deepcopy(task)
    text = render(task)
    assert task == original
    assert not any(word.casefold() in text.casefold() for word in FORBIDDEN)
    if key == "R3A":
        for line in ("26 fl oz costs $9.75", "20.5 fl oz costs $7.25", "25 fl oz costs $10", "21 fl oz costs $7"):
            assert line in text
    elif key == "R2A":
        for fact in ("4 muffins", "4 people", "6 friends", "2 3/4 muffin combos"):
            assert fact in text
    else:
        for graph in task["task_spec"]["graph_sets"]:
            for x, y in graph["points"]:
                assert f"{x} {graph['x_axis']} goes with {y} {graph['y_axis']}" in text
            for kind in ("forward_query", "reverse_query"):
                for label, value in graph[kind].items():
                    assert f"{value} {label.replace(chr(95), chr(32))}" in text

@pytest.mark.parametrize("container", ["exact_options", "estimate_options", "estimation_options", "estimates", "sizes", "prices", "quantities", "givens", "rates", "contexts"])
def test_other_fact_containers_and_answer_exclusion(container):
    text = render({"task_spec": {container: [{"quantity": 17, "item": "pencils", "price_dollars": 4.25, "expected_answer": 99, "validator": {"answer": 98}}]}})
    assert "17 pencils costs $4.25" in text
    assert "99" not in text and "98" not in text
    assert not any(word.casefold() in text.casefold() for word in FORBIDDEN)

def test_nested_facts_and_extra_base_quantity():
    text = render({"task_spec": {"givens": {"options": [{"name": "rice", "value": 8, "unit": "kg"}]}, "base_pair": [{"name": n, "value": v} for n,v in [("red",2),("blue",3),("green",5)]]}})
    assert "8 kg rice" in text
    assert "5 green" in text

@pytest.mark.parametrize("mode", ["English/Spanish", "English/Chinese"])
def test_localization_receives_all_facts_unchanged(mode):
    calls = []
    def localize(text, language, context_note):
        calls.append((text, language, context_note))
        return "localized sentinel"
    NS.update(st=SimpleNamespace(session_state={}), _get_active_language_preference=lambda _: mode, enforce_response_language=localize)
    assert NS["_localized_source_task_prompt"](TASKS["R3A"]) == "localized sentinel"
    assert calls[0][0] == render(TASKS["R3A"])
    assert calls[0][1] == mode
    assert "Preserve every number" in calls[0][2]


def _norm_history(value):
    return " ".join(str(value or "").casefold().split()).strip(" .?!")


def test_redraw_hides_same_problem_images_but_leaves_other_problem_visible():
    history = [
        {"role": "assistant", "needs_visual": True, "visual_type": "llm_svg",
         "visual_problem_text": "Add 2/5 + 1/3", "visual_data": {"svg": "old-a"}},
        {"role": "assistant", "needs_visual": True, "visual_type": "llm_svg",
         "visual_problem_text": "Add 2/5 + 1/3", "visual_data": {"svg": "old-b"}},
        {"role": "assistant", "needs_visual": True, "visual_type": "llm_svg",
         "visual_problem_text": "Plot point (3, 2)", "visual_data": {"svg": "other"}},
    ]

    hidden = NS["hide_prior_visuals_for_problem"](history, "Add 2/5 + 1/3", _norm_history)

    assert hidden == 2
    assert all(item["visual_hidden"] for item in history[:2])
    assert all(item["visual_data"] == {} for item in history[:2])
    assert not history[2].get("visual_hidden", False)
    assert NS["latest_visual_for_problem"](history, "Add 2/5 + 1/3", _norm_history) == {}


def test_latest_visual_is_scoped_to_problem_and_representation():
    history = [
        {"role": "assistant", "needs_visual": True, "visual_type": "llm_svg",
         "visual_problem_text": "Add 2/5 + 1/3", "visual_data": {"svg": "first"},
         "representation_type": "fraction_addition_strips"},
        {"role": "assistant", "needs_visual": True, "visual_type": "llm_svg",
         "visual_problem_text": "Plot point (3, 2)", "visual_data": {"svg": "second"},
         "representation_type": "coordinate_plane_scaled"},
    ]

    visual = NS["latest_visual_for_problem"](history, "Add 2/5 + 1/3", _norm_history)

    assert visual["history_index"] == 0
    assert visual["representation_type"] == "fraction_addition_strips"


def test_latest_visual_supplies_text_summary_without_passing_old_svg():
    history = [
        {
            "role": "assistant",
            "needs_visual": True,
            "visual_type": "llm_svg",
            "visual_problem_text": "Compare 2/3 and 5/7",
            "visual_data": {
                "svg": "PRIVATE_OLD_SVG_PAYLOAD",
                "caption": "Two equal-length fraction bars with shaded parts.",
            },
            "representation_type": "none",
            "visual_variant_id": "fraction-bars",
        },
        {
            "role": "assistant",
            "needs_visual": True,
            "visual_type": "llm_svg",
            "visual_problem_text": "Compare 2/3 and 5/7",
            "visual_data": {
                "svg": "ANOTHER_PRIVATE_SVG_PAYLOAD",
                "caption": "Two color-coded cross-product rows.",
            },
            "representation_type": "custom fraction layout",
            "visual_variant_id": "cross-product-rows",
            "visual_summary": "Two horizontal rows of equal cells.",
        }
    ]

    visual = NS["latest_visual_for_problem"](
        history,
        "Compare 2/3 and 5/7",
        _norm_history,
    )

    assert visual["seen_visual_summaries"] == [
        "Representation: custom fraction layout; Layout/content: Two horizontal rows of equal cells.",
        "Layout/content: Two equal-length fraction bars with shaded parts.",
    ]
    assert visual["seen_visual_variants"] == [
        "cross-product-rows",
        "fraction-bars",
    ]
    assert "PRIVATE_OLD_SVG_PAYLOAD" not in str(visual["seen_visual_summaries"])
    assert "ANOTHER_PRIVATE_SVG_PAYLOAD" not in str(visual["seen_visual_summaries"])


def test_tutor_candidate_pool_keeps_primary_and_caps_same_call_alternatives():
    primary = {"svg": "primary", "alternatives": [
        {"svg": "alt-1"}, {"svg": "alt-2"}, {"svg": "alt-3"},
        {"svg": "alt-4"}, "invalid",
    ]}

    candidates = NS["_tutor_visual_candidate_payloads"](primary)

    assert [candidate["svg"] for candidate in candidates] == [
        "primary", "alt-1", "alt-2", "alt-3",
    ]
    assert "alternatives" not in candidates[0]
    assert NS["_tutor_visual_candidate_payloads"](None) == []


def test_tutor_visual_output_sanitizes_and_caps_model_alternatives():
    normalized = TUTOR_NS["_normalize_tutor_visual_output"]({
        "show_visual": "yes",
        "svg": " <svg /> ",
        "caption": "c" * 300,
        "visible_relations": [f"relation-{i}" for i in range(20)],
        "alternatives": [
            {"show_visual": True, "svg": f"<svg id='{i}' />"}
            for i in range(5)
        ] + ["invalid"],
    })

    assert normalized["show_visual"] is True
    assert normalized["svg"] == "<svg />"
    assert len(normalized["caption"]) == 240
    assert len(normalized["visible_relations"]) == 16
    assert len(normalized["alternatives"]) == 3
    assert [item["svg"] for item in normalized["alternatives"]] == [
        "<svg id='0' />", "<svg id='1' />", "<svg id='2' />",
    ]


def test_chinese_request_to_draw_something_else_is_a_redraw():
    assert NS["_is_change_visual_request"]("给我画别的图")
    assert NS["_is_change_visual_request"]("换一种画法")
    assert NS["_is_change_visual_request"]("画一个不同的图形")


def test_course_task_start_preserves_history_and_avoids_duplicate_append():
    history = [
        {"role": "assistant", "content": "First task", "voice_kind": "problem",
         "source_task_id": "task-1", "visual_problem_text": "First task",
         "needs_visual": True, "visual_data": {"svg": "first image"}},
    ]
    second = {
        "role": "assistant", "content": "Second task", "voice_kind": "problem",
        "source_task_id": "task-2", "visual_problem_text": "Second task",
        "needs_visual": True, "visual_data": {"svg": "second image"},
    }

    assert NS["append_problem_start"](history, second)
    assert not NS["append_problem_start"](history, second)
    assert len(history) == 2
    assert history[0]["visual_data"]["svg"] == "first image"
