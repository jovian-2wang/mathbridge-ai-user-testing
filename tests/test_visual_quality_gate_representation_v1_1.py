from __future__ import annotations

from ai.visuals.visual_quality_gate_v1_1 import evaluate_visual_quality
from ai.visuals.visual_renderer_registry_v1_1 import render_double_number_line
from ai.visuals.visual_renderer_registry_v1_1 import render_fraction_bar
from ai.visuals.visual_renderer_registry_v1_1 import render_named_count_model
from ai.visuals.visual_renderer_registry_v1_1 import render_ratio_table


def _contract(renderer: str, parameters: dict, **quality_overrides):
    quality_gate = {
        "enabled": True,
        "checks": [
            "safe_svg",
            "valid_viewbox",
            "text_bounds",
            "label_length",
            "numeric_text_consistency",
        ],
        "max_text_nodes": 48,
        "max_label_chars": 64,
        "allow_extra_numeric_text": False,
        # These layout checks are already tested elsewhere; the tests below
        # isolate representation mathematics.
        "disabled_checks": [
            "text_geometry_overlap",
            "minimum_text_shape_gap",
        ],
    }
    quality_gate.update(quality_overrides)
    return {
        "representation": {
            "renderer": renderer,
            "parameters": parameters,
        },
        "quality_gate": quality_gate,
    }


def test_fraction_bar_valid():
    params = {
        "bars": [
            {"numerator": 3, "denominator": 4, "label": "3/4"},
            {"numerator": 5, "denominator": 8, "label": "5/8"},
        ]
    }
    result = evaluate_visual_quality(
        render_fraction_bar(params),
        _contract("fraction_bar", params),
    )
    assert result.passed, result.violations


def test_ratio_table_rejects_nonproportional_pairs():
    params = {
        "top_label": "A",
        "bottom_label": "B",
        "top_values": [2, 4, 6],
        "bottom_values": [5, 9, 15],
    }
    result = evaluate_visual_quality(
        render_ratio_table(params),
        _contract("ratio_table", params),
    )
    assert not result.passed
    assert "ratio_table_nonproportional_complete_pairs" in result.violations


def test_double_number_line_valid():
    params = {
        "top_label": "A",
        "bottom_label": "B",
        "top_values": [0, 2, 4, 6],
        "bottom_values": [0, 5, 10, 15],
    }
    result = evaluate_visual_quality(
        render_double_number_line(params),
        _contract(
            "double_number_line",
            params,
            max_geometry_nodes=80,
            max_density_score=110,
        ),
    )
    assert result.passed, result.violations


def test_counted_objects_exact_count():
    params = {
        "groups": [
            {"label": "Blue", "count": 4},
            {"label": "Yellow", "count": 10},
        ]
    }
    result = evaluate_visual_quality(
        render_named_count_model(params),
        _contract(
            "named_count_model",
            params,
            safe_margin=8,
            max_geometry_nodes=60,
            max_density_score=90,
        ),
    )
    assert result.passed, result.violations
    assert result.metrics["counted_objects_rendered_total"] == 14


def test_tape_diagram_semantic_skeleton():
    params = {
        "bars": [
            {
                "segments": [
                    {"value": 3},
                    {"value": 3},
                ]
            }
        ]
    }
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 120">'
        '<rect x="0" y="0" width="400" height="120" fill="white"/>'
        '<rect x="50" y="50" width="100" height="30" fill="#ddd" stroke="#333"/>'
        '<rect x="150" y="50" width="100" height="30" fill="#ddd" stroke="#333"/>'
        '</svg>'
    )
    result = evaluate_visual_quality(
        svg,
        _contract(
            "tape_diagram",
            params,
            checks=["safe_svg", "valid_viewbox"],
            disabled_checks=[
                "text_geometry_overlap",
                "minimum_text_shape_gap",
                "safe_canvas_margin",
                "visual_density",
            ],
        ),
    )
    assert result.passed, result.violations
    assert result.metrics["tape_diagram_expected_segments"] == 2


def test_circle_and_ellipse_geometry_must_stay_inside_the_viewbox():
    contract = {
        "quality_gate": {
            "enabled": True,
            "checks": ["safe_svg", "valid_viewbox", "geometry_bounds"],
        }
    }
    for shape in (
        '<circle cx="5" cy="50" r="12" fill="#90CDF4"/>',
        '<ellipse cx="5" cy="50" rx="12" ry="8" fill="#90CDF4"/>',
    ):
        svg = (
            '<svg xmlns="http://www.w3.org/2000/svg" '
            'viewBox="0 0 100 100">'
            + shape
            + '</svg>'
        )
        result = evaluate_visual_quality(svg, contract)
        assert not result.passed
        assert any(
            violation.startswith("geometry_out_of_bounds:")
            for violation in result.violations
        ), result.violations
