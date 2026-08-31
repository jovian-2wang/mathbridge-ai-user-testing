from __future__ import annotations

"""Deterministic free-mode fraction-bar capability.

This is a rendering capability, not a curriculum rule.

Routing owner:
1. Approved course task / Visual Contract gets first priority.
2. Existing deterministic templates get the next chance.
3. This module handles a simple part-whole fraction-bar case that still has
   no approved/course template.
4. Only after this module is not applicable may free-form LLM SVG be used.

Mathematical invariants:
- segment_count == denominator
- every segment has equal width
- shaded_count == numerator
- all displayed wholes use the same total width
- label matches the represented fraction

The shared visual_quality_gate_v1_1 verifies those invariants before display.
"""

import html
import re
from typing import Any

from ai.visual_quality_gate_v1_1 import evaluate_visual_quality


SVG_WIDTH = 720
SVG_HEIGHT = 360
BAR_WIDTH = 480.0
BAR_X = 140.0
CELL_HEIGHT = 52.0


def _none(reason: str, *, applicable: bool = False) -> dict[str, Any]:
    return {
        "needs_visual": False,
        "visual_type": "none",
        "visual_data": {},
        "reason": reason,
        "reveals_answer": False,
        "generated_by": "Deterministic Fraction Bar Runtime V1",
        "fraction_bar_applicable": bool(applicable),
    }


def _fractions(text: str) -> list[tuple[int, int, str]]:
    result: list[tuple[int, int, str]] = []
    for match in re.finditer(r"(?<!\d)(\d+)\s*/\s*(\d+)(?!\d)", str(text or "")):
        numerator = int(match.group(1))
        denominator = int(match.group(2))
        result.append((numerator, denominator, f"{numerator}/{denominator}"))
    return result


def _build_contract(bars: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "representation": {
            "renderer": "fraction_bar",
            "parameters": {
                "bars": bars,
            },
        },
        "quality_gate": {
            "enabled": True,
            "checks": [
                "safe_svg",
                "valid_viewbox",
                "text_bounds",
                "text_overlap",
                "label_length",
                "representation_semantics",
            ],
            "safe_margin": 18.0,
            "min_text_shape_gap": 7.0,
            "max_text_nodes": 18,
            "max_label_chars": 28,
            "max_geometry_nodes": 42,
            "max_density_score": 54.0,
        },
    }


def _render_svg(bars: list[dict[str, Any]]) -> str:
    row_count = len(bars)
    if row_count == 1:
        ys = [156.0]
    else:
        ys = [120.0, 220.0]

    pieces: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" '
        f'viewBox="0 0 {SVG_WIDTH} {SVG_HEIGHT}" '
        f'width="{SVG_WIDTH}" height="{SVG_HEIGHT}" '
        f'role="img" aria-label="Fraction bar">',
        f'<rect x="0" y="0" width="{SVG_WIDTH}" height="{SVG_HEIGHT}" fill="#ffffff"/>',
        '<text x="360" y="48" text-anchor="middle" font-size="24" '
        'font-weight="700" fill="#1a202c">Fraction Bar</text>',
        '<text x="360" y="78" text-anchor="middle" font-size="15" '
        'fill="#4a5568">Each whole is divided into equal-size parts.</text>',
    ]

    for row_index, bar in enumerate(bars):
        numerator = int(bar["numerator"])
        denominator = int(bar["denominator"])
        label = html.escape(str(bar["label"]), quote=True)
        y = ys[row_index]
        cell_width = BAR_WIDTH / denominator

        pieces.append(
            f'<text x="{BAR_X - 24:.2f}" y="{y + 34:.2f}" '
            f'text-anchor="end" font-size="18" font-weight="700" '
            f'fill="#2d3748">{label}</text>'
        )

        # IMPORTANT: range(denominator) is the mathematical partition owner.
        # There is no LLM choice and no rounded segment count.
        for index in range(denominator):
            x = BAR_X + index * cell_width
            fill = "#90cdf4" if index < numerator else "#ffffff"
            pieces.append(
                f'<rect x="{x:.4f}" y="{y:.4f}" '
                f'width="{cell_width:.4f}" height="{CELL_HEIGHT:.4f}" '
                f'fill="{fill}" stroke="#2b6cb0" stroke-width="2"/>'
            )

    pieces.append(
        '<text x="360" y="326" text-anchor="middle" font-size="14" '
        'fill="#4a5568">Equal partitions represent the denominator; shaded parts represent the numerator.</text>'
    )
    pieces.append("</svg>")
    return "".join(pieces)


def plan_structured_fraction_bar(
    *,
    problem_text: str,
    tutor_reply: str = "",
) -> dict[str, Any]:
    """Return a deterministic fraction bar when a simple part-whole case applies.

    The existing deterministic visual planner should be called BEFORE this
    function so operations such as fraction addition/division can use their
    specialized templates first.
    """
    problem = str(problem_text or "").strip()
    if not problem:
        return _none("No problem text for fraction-bar capability.")

    found = _fractions(problem)
    if not found:
        return _none("No explicit fraction found for deterministic fraction bar.")

    # Keep this capability deliberately narrow and mechanically reliable.
    # More complex fraction operations should already have been handled by the
    # existing deterministic planner.  Here we show at most two part-whole bars.
    selected = found[:2]
    bars: list[dict[str, Any]] = []

    for numerator, denominator, label in selected:
        if denominator <= 1:
            return _none(
                f"Fraction denominator {denominator} is not a usable part-whole partition.",
                applicable=False,
            )

        # A single-whole bar is not the right capability for improper fractions.
        if numerator < 0 or numerator > denominator:
            return _none(
                "Improper fraction requires a different representation.",
                applicable=False,
            )

        # Very large denominators become visually unreadable as individual cells.
        if denominator > 16:
            return _none(
                "Denominator is too large for this compact equal-part bar.",
                applicable=False,
            )

        bars.append({
            "numerator": numerator,
            "denominator": denominator,
            "label": label,
        })

    if not bars:
        return _none("No usable fraction-bar parameters.")

    svg = _render_svg(bars)
    contract = _build_contract(bars)
    quality = evaluate_visual_quality(svg=svg, contract=contract)

    if not quality.passed:
        # Structural failures must not fall through to a free LLM redraw:
        # the representation was applicable, so an invalid fraction bar is
        # suppressed rather than replaced by an unconstrained one.
        return {
            **_none(
                "Deterministic fraction bar failed its structural quality gate.",
                applicable=True,
            ),
            "quality_gate": quality.to_dict(),
            "representation_type": "fraction_bar",
        }

    return {
        "needs_visual": True,
        "visual_type": "llm_svg",
        "visual_data": {
            "svg": svg,
            "caption": (
                "A fraction bar with equal partitions; the denominator controls "
                "the number of parts and the numerator controls the shaded parts."
            ),
        },
        "reason": "Deterministic equal-part fraction bar passed structural quality checks.",
        "reveals_answer": False,
        "generated_by": "Deterministic Fraction Bar Runtime V1",
        "fraction_bar_applicable": True,
        "representation_type": "fraction_bar",
        "quality_gate": quality.to_dict(),
    }


__all__ = ["plan_structured_fraction_bar"]
