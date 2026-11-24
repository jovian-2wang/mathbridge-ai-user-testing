from __future__ import annotations

"""Renderer capability registry. Knows HOW to render, never WHEN/WHY to render."""

import html
import math
import re
from typing import Any, Callable, Mapping

from ai.visuals.visual_color_palette import resolve_visual_color


def _e(v: Any) -> str:
    return html.escape(str(v if v is not None else ""), quote=True)


def render_ratio_table(params: Mapping[str, Any]) -> str:
    top_label = str(params.get("top_label") or "Top quantity")
    bottom_label = str(params.get("bottom_label") or "Bottom quantity")
    top = list(params.get("top_values") or [])
    bottom = list(params.get("bottom_values") or [])
    n = max(len(top), len(bottom), 1)
    top += [""] * (n - len(top))
    bottom += [""] * (n - len(bottom))

    left, right, y, row_h = 190, 650, 112, 72
    cell_w = (right - left) / n

    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 360" width="720" height="360">',
        '<rect width="720" height="360" fill="#fff"/>',
        '<text x="360" y="42" text-anchor="middle" font-size="24" font-weight="700">Ratio Table</text>',
        f'<text x="170" y="{y+43}" text-anchor="end" font-size="17" font-weight="700">{_e(top_label)}</text>',
        f'<text x="170" y="{y+row_h+43}" text-anchor="end" font-size="17" font-weight="700">{_e(bottom_label)}</text>',
    ]
    for i in range(n):
        x = left + i * cell_w
        parts += [
            f'<rect x="{x}" y="{y}" width="{cell_w}" height="{row_h}" fill="#ebf8ff" stroke="#4a5568" stroke-width="2"/>',
            f'<rect x="{x}" y="{y+row_h}" width="{cell_w}" height="{row_h}" fill="#fffaf0" stroke="#4a5568" stroke-width="2"/>',
            f'<text x="{x+cell_w/2}" y="{y+45}" text-anchor="middle" font-size="22" font-weight="700">{_e(top[i])}</text>',
            f'<text x="{x+cell_w/2}" y="{y+row_h+45}" text-anchor="middle" font-size="22" font-weight="700">{_e(bottom[i])}</text>',
        ]
    parts.append('</svg>')
    return "".join(parts)


def _line(params: Mapping[str, Any], yoff: int = 0, title: str = "") -> str:
    top_label = str(params.get("top_label") or "Top quantity")
    bottom_label = str(params.get("bottom_label") or "Bottom quantity")
    top = list(params.get("top_values") or [])
    bottom = list(params.get("bottom_values") or [])
    n = max(len(top), len(bottom), 2)
    top += [""] * (n - len(top))
    bottom += [""] * (n - len(bottom))
    x0, x1 = 180, 640
    step = (x1-x0) / max(n-1, 1)
    positions = None
    # Use an available complete numeric series; never infer missing values.
    for values in (top, bottom):
        try:
            numbers = [float(v) for v in values]
            if all(math.isfinite(v) for v in numbers) and max(numbers) > min(numbers):
                positions = [x0 + (v-min(numbers))/(max(numbers)-min(numbers))*(x1-x0) for v in numbers]
                break
        except (TypeError, ValueError):
            pass
    ty, by = 105+yoff, 190+yoff
    p = []
    if title:
        p.append(f'<text x="360" y="{70+yoff}" text-anchor="middle" font-size="16" font-weight="700">{_e(title)}</text>')
    p += [
        f'<text x="155" y="{ty+6}" text-anchor="end" font-size="15" font-weight="700">{_e(top_label)}</text>',
        f'<text x="155" y="{by+6}" text-anchor="end" font-size="15" font-weight="700">{_e(bottom_label)}</text>',
        f'<line x1="{x0}" y1="{ty}" x2="{x1}" y2="{ty}" stroke="#2b6cb0" stroke-width="4"/>',
        f'<line x1="{x0}" y1="{by}" x2="{x1}" y2="{by}" stroke="#c05621" stroke-width="4"/>',
    ]
    for i in range(n):
        x = positions[i] if positions is not None else x0 + i*step
        p += [
            f'<line x1="{x}" y1="{ty-10}" x2="{x}" y2="{ty+10}" stroke="#2d3748" stroke-width="2"/>',
            f'<line x1="{x}" y1="{by-10}" x2="{x}" y2="{by+10}" stroke="#2d3748" stroke-width="2"/>',
            f'<line x1="{x}" y1="{ty+12}" x2="{x}" y2="{by-12}" stroke="#cbd5e0" stroke-width="2" stroke-dasharray="5,5"/>',
            f'<text x="{x}" y="{ty-34}" text-anchor="middle" font-size="18" font-weight="700">{_e(top[i])}</text>',
            f'<text x="{x}" y="{by+50}" text-anchor="middle" font-size="18" font-weight="700">{_e(bottom[i])}</text>',
        ]
    return "".join(p)


def render_double_number_line(params: Mapping[str, Any]) -> str:
    series = params.get("series")
    if isinstance(series, list):
        usable = [x for x in series[:2] if isinstance(x, Mapping)]
        if len(usable) == 2:
            return "".join([
                '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 620" width="720" height="620">',
                '<rect width="720" height="620" fill="#fff"/>',
                '<text x="360" y="35" text-anchor="middle" font-size="24" font-weight="700">Double Number Lines</text>',
                _line(usable[0], 10, str(usable[0].get("label") or "Series A")),
                _line(usable[1], 285, str(usable[1].get("label") or "Series B")),
                '</svg>'
            ])
    return "".join([
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 360" width="720" height="360">',
        '<rect width="720" height="360" fill="#fff"/>',
        '<text x="360" y="38" text-anchor="middle" font-size="24" font-weight="700">Double Number Line</text>',
        _line(params),
        '</svg>',
    ])


def _named_count_groups(params: Mapping[str, Any]) -> list[dict[str, Any]]:
    """
    Normalize counted-object groups.

    The renderer uses only structured data and never infers a real-world
    object from labels such as apple/orange/cup/etc. A shared marker shape may
    come from the Visual Contract (object_shape/item_shape); individual groups
    may override it.
    """
    groups: list[dict[str, Any]] = []

    nested_spec = (
        params.get("render_spec")
        if isinstance(params.get("render_spec"), Mapping)
        else {}
    )
    default_shape = str(
        params.get("object_shape")
        or params.get("item_shape")
        or params.get("marker_shape")
        or nested_spec.get("object_shape")
        or nested_spec.get("item_shape")
        or nested_spec.get("marker_shape")
        or ""
    ).strip().casefold()

    def add(
        label: Any,
        count: Any,
        color: Any = None,
        shape: Any = None,
        symbol: Any = None,
    ) -> None:
        try:
            n = int(float(count))
        except (TypeError, ValueError):
            return

        if n < 0 or n > 40:
            return

        groups.append({
            "label": str(label or "Quantity"),
            "count": n,
            "color": str(color or "").strip(),
            "shape": str(shape or default_shape or "").strip().casefold(),
            "symbol": str(symbol or "").strip(),
        })

    for key in ("groups", "items", "quantities", "categories", "series"):
        value = params.get(key)
        if not isinstance(value, list):
            continue

        for i, item in enumerate(value):
            if not isinstance(item, Mapping):
                continue

            label = (
                item.get("label")
                or item.get("name")
                or item.get("title")
                or item.get("category")
                or f"Quantity {i + 1}"
            )
            count = (
                item.get("count")
                if item.get("count") is not None
                else item.get("value")
                if item.get("value") is not None
                else item.get("quantity")
                if item.get("quantity") is not None
                else item.get("parts")
            )
            color = item.get("color") or item.get("fill")
            shape = item.get("shape") or item.get("marker_shape")
            symbol = item.get("symbol") or item.get("marker_symbol")
            add(label, count, color, shape, symbol)

        if groups:
            return groups

    labels = params.get("labels") or params.get("names")
    values = params.get("values") or params.get("counts")
    colors = params.get("colors")
    shapes = params.get("shapes")
    symbols = params.get("symbols")

    if isinstance(labels, list) and isinstance(values, list):
        for i, (label, count) in enumerate(zip(labels, values)):
            color = colors[i] if isinstance(colors, list) and i < len(colors) else None
            shape = shapes[i] if isinstance(shapes, list) and i < len(shapes) else None
            symbol = symbols[i] if isinstance(symbols, list) and i < len(symbols) else None
            add(label, count, color, shape, symbol)

        if groups:
            return groups

    pairs = [
        ("left_label", "left_value", "left_color"),
        ("right_label", "right_value", "right_color"),
        ("first_label", "first_value", "first_color"),
        ("second_label", "second_value", "second_color"),
        ("top_label", "top_value", "top_color"),
        ("bottom_label", "bottom_value", "bottom_color"),
    ]
    used = set()
    for lk, vk, ck in pairs:
        if lk in params and vk in params and (lk, vk) not in used:
            add(params.get(lk), params.get(vk), params.get(ck))
            used.add((lk, vk))

    if groups:
        return groups

    skip = {
        "width", "height", "x", "y", "font_size", "size",
        "max", "min", "step", "columns", "rows", "total",
        "denominator", "shape", "shapes", "symbol", "symbols",
    }
    for key, value in params.items():
        if str(key).casefold() in skip:
            continue
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            label = str(key).replace("_", " ").strip().title()
            add(label, value)

    return groups


def _safe_fill(raw: str, index: int) -> str:
    color = str(raw or "").strip()
    if color and re.fullmatch(
        r"(?:#[0-9a-fA-F]{3,8}|[a-zA-Z]{3,20}|rgb\(\s*\d+\s*,\s*\d+\s*,\s*\d+\s*\))",
        color,
    ):
        return color

    defaults = ("#4C78A8", "#F2CF5B", "#72B7B2", "#F58518", "#B279A2")
    return defaults[index % len(defaults)]



def _canonical_marker_shape(shape: Any) -> str:
    """Convert structured object metadata to a generic renderer primitive."""
    raw = str(shape or "").strip().casefold()
    if not raw:
        return ""

    tokens = [
        token
        for token in re.split(r"[^a-z0-9]+", raw)
        if token
    ]
    supported = {
        "cup",
        "circle",
        "square",
        "rectangle",
        "block",
        "triangle",
        "diamond",
    }

    for token in reversed(tokens):
        if token in supported:
            return token

    return raw


def _render_count_marker(
    *,
    cx: float,
    cy: float,
    fill: str,
    shape: str = "",
    symbol: str = "",
) -> str:
    """
    Render one counted marker.

    If structured Visual Contract data supplies a symbol, use it.
    Otherwise use a generic shape. No real-world object noun is hard-coded.
    """
    safe_fill = _e(fill)
    stroke = "#2D3748"

    clean_symbol = str(symbol or "").strip()
    if clean_symbol:
        return (
            f'<text x="{cx:.1f}" y="{cy + 12:.1f}" text-anchor="middle" '
            f'font-size="36">{_e(clean_symbol)}</text>'
        )

    normalized_shape = _canonical_marker_shape(shape)

    if normalized_shape in {"square", "rectangle", "block"}:
        return (
            f'<rect x="{cx - 18:.1f}" y="{cy - 18:.1f}" width="36" height="36" '
            f'rx="4" fill="{safe_fill}" stroke="{stroke}" stroke-width="2"/>'
        )

    if normalized_shape == "cup":
        cup_w = 38
        cup_h = 36
        x0 = cx - cup_w / 2
        y0 = cy - cup_h / 2
        points = (
            f"{x0:.1f},{y0:.1f} "
            f"{x0 + cup_w:.1f},{y0:.1f} "
            f"{x0 + cup_w - 5:.1f},{y0 + cup_h:.1f} "
            f"{x0 + 5:.1f},{y0 + cup_h:.1f}"
        )
        return (
            f'<polygon points="{points}" fill="{safe_fill}" '
            f'stroke="{stroke}" stroke-width="2"/>'
            f'<line x1="{x0:.1f}" y1="{y0 + 4:.1f}" '
            f'x2="{x0 + cup_w:.1f}" y2="{y0 + 4:.1f}" '
            f'stroke="{stroke}" stroke-width="1.5"/>'
        )

    if normalized_shape == "triangle":
        points = (
            f"{cx:.1f},{cy - 21:.1f} "
            f"{cx + 21:.1f},{cy + 18:.1f} "
            f"{cx - 21:.1f},{cy + 18:.1f}"
        )
        return (
            f'<polygon points="{points}" fill="{safe_fill}" '
            f'stroke="{stroke}" stroke-width="2"/>'
        )

    if normalized_shape == "diamond":
        points = (
            f"{cx:.1f},{cy - 21:.1f} "
            f"{cx + 21:.1f},{cy:.1f} "
            f"{cx:.1f},{cy + 21:.1f} "
            f"{cx - 21:.1f},{cy:.1f}"
        )
        return (
            f'<polygon points="{points}" fill="{safe_fill}" '
            f'stroke="{stroke}" stroke-width="2"/>'
        )

    # Safe fallback: neutral count marker rather than an invented object.
    return (
        f'<circle cx="{cx:.1f}" cy="{cy:.1f}" r="18" '
        f'fill="{safe_fill}" stroke="{stroke}" stroke-width="2"/>'
    )


def render_named_count_model(params: Mapping[str, Any]) -> str:
    """
    Deterministic counted-quantity renderer.

    Count, label, optional shape and optional symbol come from the structured
    contract. The renderer does not guess object identity from the label.
    """
    groups = _named_count_groups(params)
    if not groups:
        return ""

    width = 720
    margin_x = 42
    label_w = 190
    icon_r = 22
    icon_gap = 14
    icons_per_row = 8
    row_gap = 58

    heights = []
    for group in groups:
        rows = max(1, (int(group["count"]) + icons_per_row - 1) // icons_per_row)
        heights.append(max(86, rows * row_gap + 28))

    height = 54 + sum(heights) + 28
    nested_spec = (
        params.get("render_spec")
        if isinstance(params.get("render_spec"), Mapping)
        else {}
    )
    title = str(
        params.get("title")
        or nested_spec.get("title")
        or "Quantity Model"
    ).strip()

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="360" y="48" text-anchor="middle" font-size="22" font-weight="700">{_e(title)}</text>',
    ]

    y = 78
    for gi, group in enumerate(groups):
        label = _e(group["label"])
        count = int(group["count"])
        fill = _safe_fill(group.get("color", ""), gi)
        shape = str(group.get("shape") or "")
        symbol = str(group.get("symbol") or "")

        block_h = heights[gi]
        center_y = y + block_h / 2
        parts.append(
            f'<text x="{margin_x}" y="{center_y + 6:.1f}" '
            f'font-size="18" font-weight="700">{label}</text>'
        )

        start_x = margin_x + label_w
        for j in range(count):
            row = j // icons_per_row
            col = j % icons_per_row
            cx = start_x + col * (2 * icon_r + icon_gap) + icon_r
            cy = y + 30 + row * row_gap

            parts.append(
                _render_count_marker(
                    cx=cx,
                    cy=cy,
                    fill=fill,
                    shape=shape,
                    symbol=symbol,
                )
            )

        y += block_h

    parts.append("</svg>")
    return "".join(parts)


def _fraction_bars(params: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Normalize fraction-bar semantics. No problem-text parsing happens here."""
    raw_bars = params.get("bars")
    bars: list[dict[str, Any]] = []

    if isinstance(raw_bars, list):
        for item in raw_bars[:4]:
            if not isinstance(item, Mapping):
                continue
            try:
                num = float(item.get("numerator"))
                den = float(item.get("denominator"))
            except (TypeError, ValueError):
                return []
            if not num.is_integer() or not den.is_integer() or den <= 0 or den > 24 or num < 0 or num > 24*den:
                return []
            num, den = int(num), int(den)
            bars.append({
                "numerator": num,
                "denominator": den,
                "label": str(item.get("label") or f"{num}/{den}"),
            })
        if bars:
            return bars

    try:
        num = float(params.get("numerator"))
        den = float(params.get("denominator"))
    except (TypeError, ValueError):
        return []

    if not num.is_integer() or not den.is_integer() or den <= 0 or den > 24 or num < 0 or num > 24*den:
        return []

    num, den = int(num), int(den)
    return [{
        "numerator": num,
        "denominator": den,
        "label": str(params.get("label") or f"{num}/{den}"),
    }]


def render_fraction_bar(params: Mapping[str, Any]) -> str:
    """Render equal-whole fraction bars from contract parameters."""
    bars = _fraction_bars(params)
    if not bars:
        return ""

    width = 720
    whole_x = 110
    whole_count = max(1, max((bar["numerator"] + bar["denominator"] - 1)//bar["denominator"] for bar in bars))
    whole_w = (500 - (whole_count-1)*12) / whole_count
    bar_h = 62
    row_gap = 112
    top = 86
    show_labels = bool(params.get("show_fraction_labels", True))
    height = top + len(bars) * row_gap + 38

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        '<text x="360" y="38" text-anchor="middle" font-size="24" font-weight="700">Fraction Bar</text>',
    ]

    for row, bar in enumerate(bars):
        y = top + row * row_gap
        num = int(bar["numerator"])
        den = int(bar["denominator"])
        cell_w = whole_w / den

        row_wholes = max(1, (num+den-1)//den)
        for i in range(den * row_wholes):
            fill = "#8EC5FF" if i < num else "#FFFFFF"
            x = whole_x + (i//den)*(whole_w+12) + (i%den)*cell_w
            parts.append(
                f'<rect x="{x:.2f}" y="{y}" width="{cell_w:.2f}" height="{bar_h}" '
                f'fill="{fill}" stroke="#2D3748" stroke-width="2"/>'
            )

        if show_labels:
            parts.append(
                f'<text x="{whole_x + whole_w / 2}" y="{y + bar_h + 29}" '
                f'text-anchor="middle" font-size="19" font-weight="700">{_e(bar["label"])}</text>'
            )

    parts.append("</svg>")
    return "".join(parts)


def _fraction_comparison_expressions(params: Mapping[str, Any]) -> list[str]:
    raw = params.get("expressions")
    if not isinstance(raw, list):
        raw = params.get("fractions")
    expressions = []
    if isinstance(raw, list):
        for item in raw[:2]:
            if isinstance(item, Mapping):
                numerator = item.get("numerator")
                denominator = item.get("denominator")
                label = str(item.get("label") or f"{numerator}/{denominator}")
            else:
                label = str(item or "")
            match = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", label)
            if not match or int(match.group(2)) <= 0:
                return []
            expressions.append(f"{int(match.group(1))}/{int(match.group(2))}")
    return expressions if len(expressions) == 2 else []


def render_fraction_comparison_scaffold(params: Mapping[str, Any]) -> str:
    """Draw two color-coded, answer-neutral cross-product rows."""
    expressions = _fraction_comparison_expressions(params)
    if not expressions:
        return ""

    values = [tuple(map(int, expression.split("/"))) for expression in expressions]
    (a, b), (c, d) = values
    row_products = (f"{a} × {d}", f"{c} × {b}")
    colors = tuple(
        resolve_visual_color(fallback_index=index)
        for index in range(2)
    )
    parts = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 360" width="720" height="360" role="img" aria-label="Two-row fraction comparison workspace">',
        '<title>Compare two fractions</title>',
        '<desc>Two color-coded cross-product rows with blank result spaces. The student explains the comparison in the chat.</desc>',
        '<rect x="0" y="0" width="720" height="360" fill="#ffffff"/>',
        '<g id="fraction-comparison-scaffold" data-representation="fraction_comparison_scaffold"',
        f' data-expression-a="{_e(expressions[0])}" data-expression-b="{_e(expressions[1])}">',
        '<text x="360" y="44" text-anchor="middle" font-size="24" font-weight="700">Compare the Fractions</text>',
        '<text x="360" y="72" text-anchor="middle" font-size="15">Find each cross-product. The answer boxes are blank.</text>',
    ]

    row_specs = (
        ("left", expressions[0], row_products[0], colors[0], 96),
        ("right", expressions[1], row_products[1], colors[1], 188),
    )
    for row_id, expression, product, color, y in row_specs:
        parts.extend([
            f'<g data-comparison-row="{row_id}" data-expression="{_e(expression)}">',
            f'<rect x="36" y="{y}" width="648" height="72" rx="10" fill="{color["fill"]}" stroke="{color["stroke"]}" stroke-width="2" data-row-background="true"/>',
            f'<text x="142" y="{y + 44}" text-anchor="middle" font-size="26" font-weight="700" fill="{color["text"]}">{_e(expression)}</text>',
            f'<text x="398" y="{y + 44}" text-anchor="middle" font-size="22" font-weight="700" fill="{color["stroke"]}">{_e(product)} =</text>',
            f'<rect x="534" y="{y + 15}" width="112" height="42" rx="6" fill="#ffffff" stroke="{color["stroke"]}" stroke-width="2" data-answer-slot="{row_id}"/>',
            '</g>',
        ])

    parts.extend([
        '<text x="360" y="306" text-anchor="middle" font-size="16">Calculate both products, then explain your comparison.</text>',
        '</g>',
        '</svg>',
    ])
    return "".join(parts)


def _tape_bars(params: Mapping[str, Any]) -> list[dict[str, Any]]:
    raw_bars = params.get("bars")
    bars: list[dict[str, Any]] = []

    if not isinstance(raw_bars, list):
        return bars

    for bar_index, raw_bar in enumerate(raw_bars[:4]):
        if not isinstance(raw_bar, Mapping):
            continue

        raw_segments = raw_bar.get("segments")
        if not isinstance(raw_segments, list) or not raw_segments:
            continue

        segments: list[dict[str, Any]] = []
        for segment in raw_segments[:12]:
            if not isinstance(segment, Mapping):
                continue
            try:
                value = float(segment.get("value"))
            except (TypeError, ValueError):
                continue

            if value <= 0:
                continue

            segments.append({
                "value": value,
                "label": str(segment.get("label") or ""),
            })

        if not segments:
            continue

        bars.append({
            "label": str(raw_bar.get("label") or f"Bar {bar_index + 1}"),
            "segments": segments,
        })

    return bars


def render_tape_diagram(params: Mapping[str, Any]) -> str:
    """
    Deterministic tape diagram renderer.

    Semantics come entirely from structured contract parameters.
    No problem-text, topic, grade, color-name, or curriculum routing lives here.
    """
    bars = _tape_bars(params)
    if not bars:
        return ""

    width = 760
    left = 150
    right = 690
    usable_w = right - left
    bar_h = 58
    row_gap = 120
    top = 88
    show_values = bool(params.get("show_segment_values", True))

    totals = [
        sum(float(seg["value"]) for seg in bar["segments"])
        for bar in bars
    ]
    max_total = max(totals) if totals else 0.0
    if max_total <= 0:
        return ""

    # Shared value-to-pixel scale across bars preserves honest comparison.
    scale = usable_w / max_total
    height = top + len(bars) * row_gap + 40

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        '<text x="380" y="38" text-anchor="middle" font-size="24" font-weight="700">Tape Diagram</text>',
    ]

    fills = ("#D7ECFF", "#FFE7B8", "#DDF5E6", "#F0E1FF", "#FFE0E6")

    for row, bar in enumerate(bars):
        y = top + row * row_gap
        x = left

        parts.append(
            f'<text x="{left - 20}" y="{y + bar_h/2 + 6:.1f}" '
            f'text-anchor="end" font-size="17" font-weight="700">{_e(bar["label"])}</text>'
        )

        for i, seg in enumerate(bar["segments"]):
            value = float(seg["value"])
            seg_w = value * scale
            fill = fills[i % len(fills)]

            parts.append(
                f'<rect x="{x:.2f}" y="{y}" width="{seg_w:.2f}" height="{bar_h}" '
                f'fill="{fill}" stroke="#2D3748" stroke-width="2"/>'
            )

            label = str(seg.get("label") or "").strip()
            value_text = (
                str(int(value))
                if float(value).is_integer()
                else f"{value:g}"
            )

            display = label
            if show_values:
                display = f"{label} {value_text}".strip() if label else value_text

            if display:
                parts.append(
                    f'<text x="{x + seg_w/2:.2f}" y="{y + bar_h/2 + 6:.1f}" '
                    f'text-anchor="middle" font-size="16" font-weight="700">{_e(display)}</text>'
                )

            x += seg_w

    parts.append("</svg>")
    return "".join(parts)


def _fraction_number_line_spec(params: Mapping[str, Any]) -> dict[str, Any]:
    try:
        start = float(params.get("start", 0))
        end = float(params.get("end", 1))
        partition_count = int(params.get("partition_count"))
    except (TypeError, ValueError):
        return {}

    if not (end > start):
        return {}
    if partition_count <= 0 or partition_count > 48:
        return {}

    raw_targets = params.get("targets")
    targets: list[dict[str, Any]] = []
    if isinstance(raw_targets, list):
        for item in raw_targets[:8]:
            if not isinstance(item, Mapping):
                continue
            try:
                value = float(item.get("value"))
            except (TypeError, ValueError):
                continue
            if value < start or value > end:
                continue
            targets.append({
                "value": value,
                "label": str(item.get("label") or "").strip(),
            })

    return {
        "start": start,
        "end": end,
        "partition_count": partition_count,
        "targets": targets,
        "show_tick_labels": bool(params.get("show_tick_labels", True)),
    }


def _format_number_line_value(value: float) -> str:
    if float(value).is_integer():
        return str(int(value))
    return f"{value:g}"


def render_fraction_number_line(params: Mapping[str, Any]) -> str:
    """
    Deterministic fraction number-line renderer.

    The renderer accepts only structured numeric semantics. It does not inspect
    problem text, grade, lesson, object names, task IDs, or curriculum keywords.
    """
    spec = _fraction_number_line_spec(params)
    if not spec:
        return ""

    start = float(spec["start"])
    end = float(spec["end"])
    partition_count = int(spec["partition_count"])
    targets = list(spec["targets"])
    show_tick_labels = bool(spec["show_tick_labels"])

    width = 760
    left = 90
    right = 670
    line_y = 150
    tick_half = 10
    target_y = 102
    usable_w = right - left
    step_px = usable_w / partition_count

    height = 250
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        '<text x="380" y="38" text-anchor="middle" font-size="24" font-weight="700">Fraction Number Line</text>',
        f'<line x1="{left}" y1="{line_y}" x2="{right}" y2="{line_y}" stroke="#2D3748" stroke-width="3"/>',
    ]

    labels = [_format_number_line_value(start + (end-start)*i/partition_count) for i in range(partition_count+1)]
    label_width = max(len(label) for label in labels) * 8 + 12
    label_stride = max(1, math.ceil(label_width / step_px))
    for i in range(partition_count + 1):
        x = left + i * step_px
        numeric_value = start + (end - start) * (i / partition_count)

        parts.append(
            f'<line x1="{x:.2f}" y1="{line_y - tick_half}" x2="{x:.2f}" y2="{line_y + tick_half}" '
            f'stroke="#2D3748" stroke-width="2"/>'
        )

        if show_tick_labels and (i in (0, partition_count) or (i % label_stride == 0 and (partition_count-i)*step_px >= label_width)):
            parts.append(
                f'<text x="{x:.2f}" y="{line_y + 36}" text-anchor="middle" '
                f'font-size="14">{_e(_format_number_line_value(numeric_value))}</text>'
            )

    fills = ("#4C78A8", "#F58518", "#72B7B2", "#B279A2", "#E45756", "#54A24B")
    for index, target in enumerate(targets):
        value = float(target["value"])
        x = left + ((value - start) / (end - start)) * usable_w
        label = str(target.get("label") or "").strip()
        if not label:
            label = _format_number_line_value(value)

        fill = fills[index % len(fills)]
        parts += [
            f'<line x1="{x:.2f}" y1="{target_y + 12}" x2="{x:.2f}" y2="{line_y - 12}" '
            f'stroke="{fill}" stroke-width="2" stroke-dasharray="4,4"/>',
            f'<circle cx="{x:.2f}" cy="{line_y}" r="7" fill="{fill}" stroke="#2D3748" stroke-width="1.5"/>',
            f'<text x="{x:.2f}" y="{target_y}" text-anchor="middle" font-size="16" font-weight="700">{_e(label)}</text>',
        ]

    parts.append("</svg>")
    return "".join(parts)



def _partial_quotients_spec(params: Mapping[str, Any]) -> dict[str, Any]:
    """Validate structured benchmark-multiple semantics for whole-number division."""
    try:
        total = int(float(params.get("total")))
        divisor = int(float(params.get("divisor")))
    except (TypeError, ValueError):
        return {}

    if total <= 0 or divisor <= 0:
        return {}

    raw_benchmarks = params.get("benchmarks")
    benchmarks: list[dict[str, int]] = []
    seen_groups: set[int] = set()

    if isinstance(raw_benchmarks, list):
        for item in raw_benchmarks[:4]:
            if not isinstance(item, Mapping):
                continue
            try:
                groups = int(float(item.get("groups")))
                value = int(float(item.get("value")))
            except (TypeError, ValueError):
                continue

            # A benchmark must be an honest multiple of the divisor and must
            # stay strictly below the target. The exact quotient is never
            # rendered as a benchmark marker.
            if groups <= 0 or groups in seen_groups:
                continue
            if value != groups * divisor:
                continue
            if not (0 < value < total):
                continue

            seen_groups.add(groups)
            benchmarks.append({"groups": groups, "value": value})

    benchmarks.sort(key=lambda item: item["value"])

    return {
        "total": total,
        "divisor": divisor,
        "benchmarks": benchmarks[:3],
        "item_label": str(params.get("item_label") or "items").strip(),
        "prompt": str(params.get("prompt") or "").strip(),
        "show_final_quotient": bool(params.get("show_final_quotient", False)),
    }


def render_partial_quotients_number_line(params: Mapping[str, Any]) -> str:
    """Render a compact benchmark-multiples model for whole-number division.

    This is intentionally *not* a repeated-jumps diagram. It shows a linear
    scale from 0 to the total and marks a few useful multiples of the divisor.
    Each marker states exactly what it means (for example, 3 × 100 = 300), so
    there is no unexplained ellipsis and no fake compression of missing jumps.
    """
    spec = _partial_quotients_spec(params)
    if not spec:
        return ""

    total = int(spec["total"])
    divisor = int(spec["divisor"])
    benchmarks = list(spec["benchmarks"])
    prompt = str(spec["prompt"] or "")

    width, height = 760, 360
    left, right = 92, 668
    line_y = 222
    usable_w = right - left

    def sx(value: int) -> float:
        return left + (float(value) / float(total)) * usable_w

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        '<text x="380" y="38" text-anchor="middle" font-size="24" font-weight="700">Division with Useful Multiples</text>',
        f'<text x="380" y="68" text-anchor="middle" font-size="15" fill="#4A5568">Use benchmark multiples of {divisor}; do not list every equal jump.</text>',
        f'<rect x="54" y="92" width="180" height="50" rx="10" fill="#F7FAFC" stroke="#CBD5E0"/>',
        f'<text x="144" y="113" text-anchor="middle" font-size="14" fill="#4A5568">One group</text>',
        f'<text x="144" y="134" text-anchor="middle" font-size="18" font-weight="700">1 × {divisor} = {divisor}</text>',
        f'<line x1="{left}" y1="{line_y}" x2="{right}" y2="{line_y}" stroke="#2D3748" stroke-width="3"/>',
        f'<line x1="{left}" y1="{line_y-11}" x2="{left}" y2="{line_y+11}" stroke="#2D3748" stroke-width="2"/>',
        f'<text x="{left}" y="{line_y+38}" text-anchor="middle" font-size="16" font-weight="700">0</text>',
        f'<line x1="{right}" y1="{line_y-11}" x2="{right}" y2="{line_y+11}" stroke="#2D3748" stroke-width="2"/>',
        f'<text x="{right}" y="{line_y+38}" text-anchor="middle" font-size="16" font-weight="700">{total}</text>',
        f'<text x="{right}" y="{line_y-22}" text-anchor="end" font-size="16" font-weight="700" fill="#C05621">target total</text>',
    ]

    # Alternate label heights so nearby useful multiples remain readable.
    label_levels = [154, 116, 154]
    colors = ["#2B6CB0", "#2F855A", "#805AD5"]

    for index, benchmark in enumerate(benchmarks):
        groups = int(benchmark["groups"])
        value = int(benchmark["value"])
        x = sx(value)
        label_y = label_levels[index % len(label_levels)]
        color = colors[index % len(colors)]

        parts += [
            f'<line x1="{x:.2f}" y1="{label_y+10}" x2="{x:.2f}" y2="{line_y-13}" stroke="{color}" stroke-width="2" stroke-dasharray="5,5"/>',
            f'<circle cx="{x:.2f}" cy="{line_y}" r="6.5" fill="{color}" stroke="#2D3748" stroke-width="1.4"/>',
            f'<text x="{x:.2f}" y="{label_y}" text-anchor="middle" font-size="14" font-weight="700" fill="{color}">{divisor} × {groups} = {value}</text>',
        ]

    if not benchmarks:
        parts.append(
            f'<text x="380" y="158" text-anchor="middle" font-size="16" font-weight="700" fill="#2B6CB0">Start with a useful multiple of {divisor} that stays below {total}.</text>'
        )

    if prompt:
        parts.append(
            f'<text x="380" y="318" text-anchor="middle" font-size="15" font-weight="700" fill="#DD6B20">{_e(prompt)}</text>'
        )
    else:
        parts.append(
            f'<text x="380" y="318" text-anchor="middle" font-size="15" font-weight="700" fill="#DD6B20">Which useful multiple helps you get closer to {total}?</text>'
        )

    parts.append('</svg>')
    return "".join(parts)


def render_reasoning_frame(params: Mapping[str, Any]) -> str:
    """Render a generic work scaffold with no completed mathematical values."""
    title = str(params.get("title") or "Your Turn")[:64]
    action = str(params.get("student_action") or "Show your next step.")[:140]
    raw_slots = params.get("slot_labels")
    slots = [str(x or "").strip()[:48] for x in raw_slots if str(x or "").strip()][:4] if isinstance(raw_slots, list) else []
    if not slots:
        slots = ["First step", "Next step", "Your conclusion"]

    height = max(300, 118 + len(slots) * 62)
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 {height}" width="720" height="{height}">',
        f'<rect width="720" height="{height}" fill="#ffffff"/>',
        f'<text x="360" y="42" text-anchor="middle" font-size="24" font-weight="700">{_e(title)}</text>',
        f'<text x="52" y="82" font-size="17">{_e(action)}</text>',
    ]
    for index, label in enumerate(slots):
        y = 108 + index * 62
        parts += [
            f'<rect x="48" y="{y}" width="624" height="48" rx="8" fill="#f7fafc" stroke="#718096" stroke-width="1.5"/>',
            f'<text x="64" y="{y + 29}" font-size="16" font-weight="600">{_e(label)}</text>',
            f'<line x1="250" y1="{y + 31}" x2="646" y2="{y + 31}" stroke="#a0aec0" stroke-width="1.5" stroke-dasharray="4 4"/>',
        ]
    parts.append("</svg>")
    return "".join(parts)


def _area_model_spec(params: Mapping[str, Any]) -> dict[str, Any]:
    try:
        rows = int(params.get("rows"))
        cols = int(params.get("cols"))
    except (TypeError, ValueError):
        return {}

    if rows <= 0 or cols <= 0 or rows > 20 or cols > 20:
        return {}

    raw_selected = params.get("selected_cells")
    selected: list[dict[str, int]] = []
    seen: set[tuple[int, int]] = set()

    if isinstance(raw_selected, list):
        for item in raw_selected[: rows * cols]:
            if not isinstance(item, Mapping):
                continue
            try:
                row = int(item.get("row"))
                col = int(item.get("col"))
            except (TypeError, ValueError):
                continue

            if not (1 <= row <= rows and 1 <= col <= cols):
                continue

            key = (row, col)
            if key in seen:
                continue
            seen.add(key)
            selected.append({"row": row, "col": col})

    return {
        "rows": rows,
        "cols": cols,
        "selected_cells": selected,
        "label": str(params.get("label") or "").strip(),
        "show_label": bool(params.get("show_label", True)),
    }


def render_area_model(params: Mapping[str, Any]) -> str:
    """
    Deterministic area-model renderer.

    The renderer accepts only structured grid semantics. It does not inspect
    problem text, grade, lesson, object names, task IDs, or curriculum keywords.
    """
    spec = _area_model_spec(params)
    if not spec:
        return ""

    rows = int(spec["rows"])
    cols = int(spec["cols"])
    selected = {(cell["row"], cell["col"]) for cell in spec["selected_cells"]}
    label = str(spec["label"])
    show_label = bool(spec["show_label"])

    width = 760
    left = 150
    top = 78

    cell_w = min(70.0, 420.0 / max(cols, 1))
    cell_h = min(70.0, 280.0 / max(rows, 1))
    grid_w = cell_w * cols
    grid_h = cell_h * rows

    height = int(top + grid_h + 90)
    title_x = width / 2

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        f'<text x="{title_x:.1f}" y="38" text-anchor="middle" font-size="24" font-weight="700">Area Model</text>',
    ]

    for r in range(1, rows + 1):
        for c in range(1, cols + 1):
            x = left + (c - 1) * cell_w
            y = top + (r - 1) * cell_h
            is_selected = (r, c) in selected
            fill = "#8EC5FF" if is_selected else "#FFFFFF"

            parts.append(
                f'<rect x="{x:.2f}" y="{y:.2f}" width="{cell_w:.2f}" height="{cell_h:.2f}" '
                f'fill="{fill}" stroke="#2D3748" stroke-width="2"/>'
            )

    if show_label and label:
        parts.append(
            f'<text x="{left + grid_w / 2:.2f}" y="{top + grid_h + 36:.2f}" '
            f'text-anchor="middle" font-size="18" font-weight="700">{_e(label)}</text>'
        )

    parts.append("</svg>")
    return "".join(parts)


def _proportional_graph_spec(params: Mapping[str, Any]) -> dict[str, Any]:
    raw_points = params.get("points")
    points: list[dict[str, Any]] = []
    if isinstance(raw_points, list):
        for item in raw_points[:20]:
            if not isinstance(item, Mapping):
                continue
            try:
                x = float(item.get("x"))
                y = float(item.get("y"))
            except (TypeError, ValueError):
                continue
            points.append({"x": x, "y": y, "label": str(item.get("label") or "").strip()})
    if not points:
        return {}
    return {
        "x_label": str(params.get("x_label") or "x"),
        "y_label": str(params.get("y_label") or "y"),
        "points": points,
        "show_origin": bool(params.get("show_origin", True)),
        "show_connecting_line": bool(params.get("show_connecting_line", True)),
    }


def _nice_axis_max(value: float) -> float:
    import math
    if value <= 1:
        return 1.0
    magnitude = 10 ** int(math.floor(math.log10(value)))
    normalized = value / magnitude
    nice = 1 if normalized <= 1 else 2 if normalized <= 2 else 5 if normalized <= 5 else 10
    return nice * magnitude


def render_proportional_graph(params: Mapping[str, Any]) -> str:
    spec = _proportional_graph_spec(params)
    if not spec:
        return ""

    points = list(spec["points"])
    width, height = 760, 540
    left, right, top, bottom = 95, 680, 70, 420
    plot_w, plot_h = right-left, bottom-top

    xs = [p["x"] for p in points]
    ys = [p["y"] for p in points]
    show_origin = bool(spec["show_origin"])

    min_x = min(0.0, min(xs)) if show_origin else min(xs)
    min_y = min(0.0, min(ys)) if show_origin else min(ys)
    max_x = _nice_axis_max(max(xs))
    max_y = _nice_axis_max(max(ys))
    if max_x <= min_x: max_x = min_x + 1.0
    if max_y <= min_y: max_y = min_y + 1.0

    def sx(x): return left + ((x-min_x)/(max_x-min_x))*plot_w
    def sy(y): return bottom - ((y-min_y)/(max_y-min_y))*plot_h

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" width="{width}" height="{height}">',
        f'<rect x="0" y="0" width="{width}" height="{height}" fill="#ffffff"/>',
        '<text x="380" y="50" text-anchor="middle" font-size="24" font-weight="700">Proportional Graph</text>',
        f'<line x1="{left}" y1="{bottom}" x2="{right}" y2="{bottom}" stroke="#2D3748" stroke-width="3"/>',
        f'<line x1="{left}" y1="{bottom}" x2="{left}" y2="{top}" stroke="#2D3748" stroke-width="3"/>',
        f'<text x="{(left+right)/2:.1f}" y="{height-20}" text-anchor="middle" font-size="16" font-weight="700">{_e(spec["x_label"])}</text>',
        f'<text x="{left}" y="{top-18}" text-anchor="start" font-size="16" font-weight="700">{_e(spec["y_label"])}</text>',
    ]

    for i in range(6):
        frac = i/5
        xv = min_x + (max_x-min_x)*frac
        yv = min_y + (max_y-min_y)*frac
        x, y = sx(xv), sy(yv)
        parts += [
            f'<line x1="{x:.2f}" y1="{bottom}" x2="{x:.2f}" y2="{bottom+8}" stroke="#2D3748" stroke-width="1.5"/>',
            f'<text x="{x:.2f}" y="{bottom+42}" text-anchor="middle" font-size="13">{_e(_format_number_line_value(xv))}</text>',
            f'<line x1="{left-8}" y1="{y:.2f}" x2="{left}" y2="{y:.2f}" stroke="#2D3748" stroke-width="1.5"/>',
            f'<text x="{left-24}" y="{y+4:.2f}" text-anchor="end" font-size="13">{_e(_format_number_line_value(yv))}</text>',
        ]

    ordered = sorted(points, key=lambda p:(p["x"], p["y"]))
    if spec["show_connecting_line"] and len(ordered) >= 2:
        coords = " ".join(f'{sx(p["x"]):.2f},{sy(p["y"]):.2f}' for p in ordered)
        parts.append(f'<polyline points="{coords}" fill="none" stroke="#4C78A8" stroke-width="2.5"/>')

    for p in points:
        x, y = sx(p["x"]), sy(p["y"])
        parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="6.5" fill="#4C78A8" stroke="#2D3748" stroke-width="1.5"/>')
        if p["label"]:
            label_y = 92 + points.index(p) * 22
            parts.append(
                f'<text x="690" y="{label_y:.2f}" font-size="13" font-weight="700">{_e(p["label"])}</text>'
            )

    if show_origin and min_x <= 0 <= max_x and min_y <= 0 <= max_y:
        parts.append(f'<circle cx="{sx(0):.2f}" cy="{sy(0):.2f}" r="4" fill="#2D3748"/>')

    parts.append("</svg>")
    return "".join(parts)


Renderer = Callable[[Mapping[str, Any]], str]

RENDERERS: dict[str, Renderer] = {
    "ratio_table": render_ratio_table,
    "double_number_line": render_double_number_line,
    "named_count_model": render_named_count_model,
    "fraction_bar": render_fraction_bar,
    "fraction_comparison_scaffold": render_fraction_comparison_scaffold,
    "tape_diagram": render_tape_diagram,
    "fraction_number_line": render_fraction_number_line,
    "partial_quotients_number_line": render_partial_quotients_number_line,
    "reasoning_frame": render_reasoning_frame,
    "area_model": render_area_model,
    "proportional_graph": render_proportional_graph,
}


def render_registered(name: str, parameters: Mapping[str, Any] | None) -> str:
    renderer = RENDERERS.get(str(name or "").strip())
    return str(renderer(parameters or {}) or "").strip() if renderer else ""


__all__ = [
    "RENDERERS",
    "render_registered",
    "render_named_count_model",
    "render_fraction_bar",
    "render_fraction_comparison_scaffold",
    "render_tape_diagram",
    "render_fraction_number_line",
    "render_partial_quotients_number_line",
    "render_reasoning_frame",
    "render_area_model",
    "render_proportional_graph",
]
