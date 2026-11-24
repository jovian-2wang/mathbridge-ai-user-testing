import re
from fractions import Fraction
from math import ceil, gcd
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from ai.visuals.visual_color_palette import resolve_visual_color


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = []

    if bold:
        candidates.extend(
            [
                "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                "/System/Library/Fonts/Supplemental/Helvetica Bold.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            ]
        )
    else:
        candidates.extend(
            [
                "/System/Library/Fonts/Supplemental/Arial.ttf",
                "/System/Library/Fonts/Supplemental/Helvetica.ttf",
                "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            ]
        )

    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)

    return ImageFont.load_default()


def _parse_fraction(value: Any) -> Fraction:
    text = str(value).strip()

    if not text:
        raise ValueError("A fraction value is required.")

    return Fraction(text)


def _lcm(a: int, b: int) -> int:
    return abs(a * b) // gcd(a, b)


def _format_fraction(value: Fraction) -> str:
    if value.denominator == 1:
        return str(value.numerator)

    return f"{value.numerator}/{value.denominator}"


def create_visual(
    visual_type: str,
    visual_data: dict[str, Any],
) -> Image.Image | None:
    """
    Create an accurate instructional visual and return a PIL Image.
    The image is not saved to disk.
    """

    try:
        if visual_type == "approved_course_visual":
            return _create_approved_course_visual(
                visual_spec=visual_data.get("visual_spec"),
                task_spec=visual_data.get("task_spec"),
                stage=int(visual_data.get("stage") or 0),
            )

        if visual_type == "fraction_division_bar":
            return _create_fraction_division_bar(
                dividend=_parse_fraction(
                    visual_data.get("dividend")
                ),
                divisor=_parse_fraction(
                    visual_data.get("divisor")
                ),
            )

        if visual_type == "ratio_bar":
            return _create_ratio_bar(
                label_a=str(visual_data.get("label_a", "Part A")),
                value_a=int(visual_data.get("value_a", 0)),
                label_b=str(visual_data.get("label_b", "Part B")),
                value_b=int(visual_data.get("value_b", 0)),
            )

        if visual_type == "unit_rate_table":
            # New explicit schema:
            #   total_quantity / quantity_label / total_units / unit_label
            # Legacy schema is still supported as a fallback.
            return _create_unit_rate_table(
                total_quantity=float(
                    visual_data.get(
                        "total_quantity",
                        visual_data.get("total_value", 0),
                    )
                ),
                total_units=float(visual_data.get("total_units", 1)),
                quantity_label=str(
                    visual_data.get(
                        "quantity_label",
                        visual_data.get("value_label", "miles"),
                    )
                ),
                unit_label=str(
                    visual_data.get(
                        "unit_label",
                        visual_data.get("item_label", "units"),
                    )
                ),
            )

        if visual_type == "whole_number_division_tape":
            return _create_whole_number_division_tape(
                total=float(visual_data.get("total", 0)),
                group_size=float(visual_data.get("group_size", 1)),
                group_count=visual_data.get("group_count"),
                mode=str(visual_data.get("mode", "measurement_division")),
            )


        if visual_type == "fraction_decimal_bar":
            return _create_fraction_decimal_bar(
                fraction_value=_parse_fraction(
                    visual_data.get("fraction")
                ),
                decimal_value=float(visual_data.get("decimal", 0)),
            )

    except (ValueError, ZeroDivisionError, TypeError):
        return None

    return None


# ---------------------------------------------------------------------------
# Approved course visuals
# ---------------------------------------------------------------------------
# These visuals deliberately have a different entry point from the older
# generic visual templates above.  The database record supplies both the
# *kind* of textbook representation and the task fields that may be shown.
# The renderer never derives a total, rate, ratio, or answer from those facts.
# Consequently a task such as a 2-and-5 paint model cannot become an invented
# "2:7" tape diagram merely because a student typed "?".


def _value_at_path(record: dict[str, Any], path: str) -> Any:
    """Read a declared dotted/list path; never evaluate an expression."""
    current: Any = record
    for part in str(path or "").replace("[", ".").replace("]", "").split("."):
        if not part:
            continue
        if isinstance(current, dict):
            current = current.get(part)
        elif isinstance(current, list) and part.isdigit():
            index = int(part)
            current = current[index] if 0 <= index < len(current) else None
        else:
            return None
    return current


def _display_number(value: Any) -> str:
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value)


def _text_width(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.ImageFont) -> int:
    box = draw.textbbox((0, 0), text, font=font)
    return int(box[2] - box[0])


def _draw_centered(
    draw: ImageDraw.ImageDraw,
    text: str,
    y: int,
    *,
    image_width: int,
    font: ImageFont.ImageFont,
    fill: str = "#172033",
) -> None:
    draw.text(
        ((image_width - _text_width(draw, text, font)) / 2, y),
        text,
        fill=fill,
        font=font,
    )


def _course_canvas(title: str, height: int = 520) -> tuple[Image.Image, ImageDraw.ImageDraw, ImageFont.ImageFont, ImageFont.ImageFont, ImageFont.ImageFont]:
    image = Image.new("RGB", (1200, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = _font(34, bold=True)
    body_font = _font(24)
    small_font = _font(20)
    _draw_centered(draw, title, 35, image_width=1200, font=title_font)
    return image, draw, title_font, body_font, small_font


def _draw_paint_cup(
    draw: ImageDraw.ImageDraw,
    *,
    x: int,
    y: int,
    fill: str,
    outline: str,
    text_fill: str,
    number: int,
    font: ImageFont.ImageFont,
) -> None:
    """A simple cup icon used only when the approved spec asks for cups."""
    width, height = 70, 82
    draw.rounded_rectangle(
        [x, y + 12, x + width, y + height],
        radius=10,
        fill=fill,
        outline=outline,
        width=3,
    )
    draw.ellipse(
        [x, y, x + width, y + 24],
        fill=fill,
        outline=outline,
        width=3,
    )
    number_text = str(number)
    draw.text(
        (x + (width - _text_width(draw, number_text, font)) / 2, y + 38),
        number_text,
        fill=text_fill,
        font=font,
    )


def _create_counted_objects(spec: dict[str, Any], task_spec: dict[str, Any]) -> Image.Image | None:
    items = _value_at_path(task_spec, str(spec.get("items_path") or ""))
    if not isinstance(items, list) or not items:
        return None

    count_field = str(spec.get("count_field") or "value")
    label_fields = [str(value) for value in spec.get("label_fields", []) if str(value)]
    colors = [str(value) for value in spec.get("colors", []) if str(value)]

    rows: list[tuple[dict[str, Any], int, str]] = []
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            return None
        raw_count = item.get(count_field)
        if not isinstance(raw_count, int) or not 0 < raw_count <= 12:
            return None
        label_parts = [_display_number(item.get(field)) for field in label_fields if item.get(field) not in (None, "")]
        if not label_parts:
            return None
        rows.append((item, raw_count, " ".join(label_parts)))

    capacity = (1200 - 410 - 40) // 82
    height = 210 + sum(((count+capacity-1)//capacity)*90+50 for _, count, _ in rows)
    image, draw, _title_font, body_font, small_font = _course_canvas(
        str(spec.get("title") or "Approved quantity model"), height=max(500, height)
    )
    instruction = str(spec.get("instruction") or "Read the labels and counts before writing a relationship.")
    _draw_centered(draw, instruction, 95, image_width=1200, font=small_font, fill="#475569")

    y = 155
    use_cups = str(spec.get("object_shape") or "").lower() == "paint_cup"
    for index, (_item, count, label) in enumerate(rows):
        draw.text((100, y + 25), label, fill="#172033", font=body_font)
        start_x = 410
        fallback_hex = (
            colors[index % len(colors)]
            if colors
            else ""
        )
        color = resolve_visual_color(
            label,
            fallback_index=index,
            fallback_hex=fallback_hex,
        )
        for number in range(1, count + 1):
            x = start_x + ((number - 1) % capacity) * 82
            item_y = y + ((number - 1) // capacity) * 90
            if use_cups:
                _draw_paint_cup(
                    draw,
                    x=x,
                    y=item_y,
                    fill=color["fill"],
                    outline=color["stroke"],
                    text_fill=color["text"],
                    number=number,
                    font=small_font,
                )
            else:
                draw.ellipse(
                    [x, item_y + 8, x + 56, item_y + 64],
                    fill=color["fill"],
                    outline=color["stroke"],
                    width=3,
                )
                draw.text(
                    (x + 18, item_y + 23),
                    str(number),
                    fill=color["text"],
                    font=small_font,
                )
        y += ((count+capacity-1)//capacity)*90+50
    return image


def _create_relationship_table(spec: dict[str, Any], task_spec: dict[str, Any]) -> Image.Image | None:
    rows = _value_at_path(task_spec, str(spec.get("rows_path") or ""))
    columns = spec.get("columns")
    if not isinstance(rows, list) or not rows or not isinstance(columns, list) or not columns:
        return None
    if not all(isinstance(row, dict) for row in rows) or not all(isinstance(column, dict) for column in columns):
        return None
    image, draw, _title_font, body_font, small_font = _course_canvas(
        str(spec.get("title") or "Approved relationship table"),
        height=max(440, 190 + 68 * (len(rows) + 1)),
    )
    left, top, total_width, row_height = 70, 130, 1060, 62
    column_width = total_width / len(columns)
    for index, column in enumerate(columns):
        x0 = left + index * column_width
        x1 = left + (index + 1) * column_width
        draw.rectangle([x0, top, x1, top + row_height], fill="#DDEAF7", outline="#475569", width=2)
        label = str(column.get("label") or column.get("field") or "")
        draw.text((x0 + 10, top + 17), label, fill="#172033", font=small_font)
    for row_index, row in enumerate(rows, start=1):
        y0 = top + row_index * row_height
        for column_index, column in enumerate(columns):
            x0 = left + column_index * column_width
            x1 = left + (column_index + 1) * column_width
            draw.rectangle([x0, y0, x1, y0 + row_height], fill="#FFFFFF", outline="#64748B", width=2)
            value = _value_at_path(row, str(column.get("field") or ""))
            if value is None:
                value = "—"
            text = _display_number(value).replace("_", " ")
            draw.text((x0 + 10, y0 + 17), text[:30], fill="#172033", font=small_font)
    instruction = str(spec.get("instruction") or "Keep the named quantities in separate columns before converting any statement.")
    _draw_centered(draw, instruction, top + (len(rows) + 1) * row_height + 22, image_width=1200, font=small_font, fill="#475569")
    return image


def _create_paired_groups(spec: dict[str, Any], task_spec: dict[str, Any]) -> Image.Image | None:
    pair = _value_at_path(task_spec, str(spec.get("pair_path") or ""))
    if not isinstance(pair, list) or len(pair) < 2 or not all(isinstance(item, dict) for item in pair[:2]):
        return None
    left, right = pair[0], pair[1]
    left_value, right_value = left.get("value"), right.get("value")
    if not isinstance(left_value, int) or not isinstance(right_value, int) or left_value < 1 or right_value < 1 or max(left_value, right_value) > 12:
        return None
    capacity = (1200 - 480 - 40) // 80
    group_heights = [((v+capacity-1)//capacity)*80+65 for v in (left_value, right_value)]
    image, draw, _title_font, body_font, small_font = _course_canvas(str(spec.get("title") or "Approved equal-group model"), max(510, 170+sum(group_heights)))
    _draw_centered(draw, str(spec.get("instruction") or "Match each quantity in one equal group."), 95, image_width=1200, font=small_font, fill="#475569")
    rows = [(left, left_value), (right, right_value)]
    for row_index, (item, value) in enumerate(rows):
        y = 170 + sum(group_heights[:row_index])
        label = f"{_display_number(value)} {str(item.get('name') or '')}".strip()
        color = resolve_visual_color(
            str(item.get("name") or label),
            fallback_index=row_index,
        )
        draw.text((110, y + 25), label, fill="#172033", font=body_font)
        for number in range(value):
            x = 480 + (number % capacity) * 80
            item_y = y + (number // capacity)*80
            draw.rounded_rectangle(
                [x, item_y, x + 54, item_y + 54],
                radius=12,
                fill=color["fill"],
                outline=color["stroke"],
                width=2,
            )
            draw.text(
                (x + 19, item_y + 16),
                str(number + 1),
                fill=color["text"],
                font=small_font,
            )
    return image


def _create_representation_organizer(spec: dict[str, Any], task_spec: dict[str, Any]) -> Image.Image | None:
    pair = _value_at_path(task_spec, str(spec.get("pair_path") or ""))
    choices = spec.get("choices")
    if not isinstance(pair, list) or len(pair) < 2 or not isinstance(choices, list) or not choices:
        return None
    first, second = pair[0], pair[1]
    if not isinstance(first, dict) or not isinstance(second, dict):
        return None
    image, draw, _title_font, body_font, small_font = _course_canvas(str(spec.get("title") or "Approved representation organizer"), 510)
    pair_text = f"{first.get('name', '')}: {_display_number(first.get('value'))}     {second.get('name', '')}: {_display_number(second.get('value'))}"
    _draw_centered(draw, pair_text, 110, image_width=1200, font=body_font)
    _draw_centered(draw, str(spec.get("instruction") or "Choose one approved representation. Keep the two quantities matched."), 155, image_width=1200, font=small_font, fill="#475569")
    for index, choice in enumerate(choices[:4]):
        row, col = divmod(index, 2)
        x, y = 155 + col * 470, 235 + row * 110
        draw.rounded_rectangle([x, y, x + 400, y + 78], radius=12, fill="#F8FAFC", outline="#64748B", width=2)
        draw.text((x + 22, y + 25), str(choice), fill="#172033", font=body_font)
    return image


def _create_comparison_strips(spec: dict[str, Any], task_spec: dict[str, Any]) -> Image.Image | None:
    items = _value_at_path(task_spec, str(spec.get("items_path") or ""))
    metrics = spec.get("metrics")
    if not isinstance(items, list) or not items or not isinstance(metrics, list) or not metrics:
        return None
    image, draw, _title_font, body_font, small_font = _course_canvas(str(spec.get("title") or "Approved comparison model"), max(480, 210 + 115 * len(items)))
    _draw_centered(draw, str(spec.get("instruction") or "Keep the given amounts and units visible before calculating."), 95, image_width=1200, font=small_font, fill="#475569")
    for index, item in enumerate(items):
        if not isinstance(item, dict):
            return None
        y = 155 + index * 112
        draw.rounded_rectangle([110, y, 1090, y + 80], radius=12, fill="#F8FAFC", outline="#64748B", width=2)
        draw.text((140, y + 26), str(item.get(spec.get("label_field", "label"), "")), fill="#172033", font=body_font)
        x = 410
        for metric in metrics:
            if not isinstance(metric, dict):
                return None
            value = item.get(str(metric.get("field") or ""))
            label = str(metric.get("label") or metric.get("field") or "")
            draw.text((x, y + 28), f"{_display_number(value)} {label}", fill="#172033", font=small_font)
            x += 250
    return image


def _create_unit_rate_orientation_table(spec: dict[str, Any], task_spec: dict[str, Any]) -> Image.Image | None:
    rows = _value_at_path(task_spec, str(spec.get("rows_path") or ""))
    if not isinstance(rows, list) or not rows or not all(isinstance(row, dict) for row in rows):
        return None
    image, draw, _title_font, _body_font, small_font = _course_canvas(str(spec.get("title") or "Approved unit-rate table"), max(480, 190 + 62 * (len(rows) + 1)))
    columns = [
        ("Item", "item"),
        (str(spec.get("quantity_heading") or "Quantity"), "quantity"),
        (str(spec.get("price_heading") or "Price"), "price_dollars"),
        ("Price per item", None),
        ("Items per dollar", None),
    ]
    left, top, width, row_h = 45, 125, 1110, 58
    cell_w = width / len(columns)
    for index, (label, _field) in enumerate(columns):
        x0 = left + index * cell_w
        draw.rectangle([x0, top, x0 + cell_w, top + row_h], fill="#DDEAF7", outline="#475569", width=2)
        draw.text((x0 + 8, top + 17), label, fill="#172033", font=small_font)
    for row_index, row in enumerate(rows, start=1):
        y = top + row_index * row_h
        for col_index, (_label, field) in enumerate(columns):
            x = left + col_index * cell_w
            draw.rectangle([x, y, x + cell_w, y + row_h], fill="#FFFFFF", outline="#64748B", width=2)
            if field is None:
                value = "student work"
            elif field == "quantity":
                value = row.get("quantity")
            else:
                value = row.get(field)
            draw.text((x + 8, y + 17), _display_number(value), fill="#64748B" if field is None else "#172033", font=small_font)
    _draw_centered(draw, str(spec.get("instruction") or "Use the same row to decide which rate orientation answers the question."), top + (len(rows) + 1) * row_h + 20, image_width=1200, font=small_font, fill="#475569")
    return image


def _create_double_number_lines(spec: dict[str, Any], task_spec: dict[str, Any]) -> Image.Image | None:
    models = _value_at_path(task_spec, str(spec.get("models_path") or ""))
    if not isinstance(models, list) or not models or not all(isinstance(model, dict) for model in models):
        return None
    image, draw, _title_font, body_font, small_font = _course_canvas(str(spec.get("title") or "Approved double number lines"), max(520, 165 + 125 * len(models)))
    _draw_centered(draw, str(spec.get("instruction") or "Read matching marks vertically; do not calculate a new value from the diagram."), 95, image_width=1200, font=small_font, fill="#475569")
    for index, model in enumerate(models):
        minutes, gallons = model.get("minutes"), model.get("gallons")
        if not isinstance(minutes, (int, float)) or not isinstance(gallons, (int, float)) or minutes <= 0 or gallons < 0:
            return None
        y = 165 + index * 125
        draw.text((95, y + 25), str(model.get("label") or f"model {index + 1}"), fill="#172033", font=body_font)
        x0, x1 = 330, 1040
        for offset, unit, value in ((0, "minutes", minutes), (45, "gallons", gallons)):
            line_y = y + offset
            draw.line([x0, line_y, x1, line_y], fill="#334155", width=3)
            for fraction, text in ((0, "0"), (1, _display_number(value))):
                x = x0 + (x1 - x0) * fraction
                draw.line([x, line_y - 9, x, line_y + 9], fill="#334155", width=3)
                draw.text((x - 8, line_y + 12), text, fill="#172033", font=small_font)
            draw.text((x0 - 115, line_y - 12), unit, fill="#172033", font=small_font)
        draw.line([x1, y, x1, y + 45], fill="#94A3B8", width=2)
    return image


def _create_coordinate_graphs(spec: dict[str, Any], task_spec: dict[str, Any]) -> Image.Image | None:
    graphs = _value_at_path(task_spec, str(spec.get("graphs_path") or ""))
    if not isinstance(graphs, list) or not graphs or not all(isinstance(graph, dict) for graph in graphs):
        return None
    image, draw, _title_font, _body_font, small_font = _course_canvas(str(spec.get("title") or "Approved coordinate graph"), 620)
    graph_width = 480
    for graph_index, graph in enumerate(graphs[:2]):
        points = graph.get("points")
        if not isinstance(points, list) or not points:
            return None
        typed_points = [point for point in points if isinstance(point, list) and len(point) == 2 and all(isinstance(value, (int, float)) for value in point)]
        if len(typed_points) != len(points):
            return None
        left = 110 + graph_index * 580
        top, bottom = 185, 505
        right = left + graph_width
        max_x = max(point[0] for point in typed_points)
        max_y = max(point[1] for point in typed_points)
        if max_x <= 0 or max_y <= 0:
            return None
        draw.text((left, 120), str(graph.get("context") or ""), fill="#172033", font=small_font)
        draw.line([left, bottom, right, bottom], fill="#334155", width=3)
        draw.line([left, bottom, left, top], fill="#334155", width=3)
        for point in typed_points:
            x = left + (point[0] / max_x) * (right - left - 20)
            y = bottom - (point[1] / max_y) * (bottom - top - 20)
            draw.ellipse([x - 6, y - 6, x + 6, y + 6], fill="#2563EB", outline="#1E3A8A")
        draw.text((left + 145, bottom + 20), str(graph.get("x_axis") or "x"), fill="#172033", font=small_font)
        draw.text((left - 10, top - 30), str(graph.get("y_axis") or "y"), fill="#172033", font=small_font)
    _draw_centered(draw, str(spec.get("instruction") or "Trace from a plotted point to the labelled axes in the stated order."), 550, image_width=1200, font=small_font, fill="#475569")
    return image


def _create_approved_course_visual(
    visual_spec: Any,
    task_spec: Any,
    stage: int,
) -> Image.Image | None:
    """Render only an approval-gated database visual specification.

    No visual ID, source-task ID, grade, or natural-language math text is used
    as a rendering switch.  New courses work by publishing another approved
    ``render_spec`` using one of these generic kinds (or by adding a reviewed
    generic kind), not by adding task-specific Python conditionals.
    """
    if not isinstance(visual_spec, dict) or not isinstance(task_spec, dict):
        return None
    spec = visual_spec.get("render_spec")
    if not isinstance(spec, dict) or int(spec.get("schema_version") or 0) != 1:
        return None
    min_stage = int(spec.get("min_stage") or 0)
    if stage < min_stage:
        return None
    kind = str(spec.get("kind") or "")
    creators = {
        "counted_objects": _create_counted_objects,
        "relationship_table": _create_relationship_table,
        "paired_groups": _create_paired_groups,
        "representation_organizer": _create_representation_organizer,
        "comparison_strips": _create_comparison_strips,
        "unit_rate_orientation_table": _create_unit_rate_orientation_table,
        "double_number_lines": _create_double_number_lines,
        "coordinate_graphs": _create_coordinate_graphs,
    }
    creator = creators.get(kind)
    return creator(spec, task_spec) if creator else None


def _create_fraction_division_bar(
    dividend: Fraction,
    divisor: Fraction,
) -> Image.Image | None:
    if dividend < 0 or divisor <= 0:
        return None

    common_denominator = _lcm(
        dividend.denominator,
        divisor.denominator,
    )

    dividend_units_fraction = (
        dividend * common_denominator
    )
    divisor_units_fraction = (
        divisor * common_denominator
    )

    if (
        dividend_units_fraction.denominator != 1
        or divisor_units_fraction.denominator != 1
    ):
        return None

    dividend_units = dividend_units_fraction.numerator
    divisor_units = divisor_units_fraction.numerator

    if divisor_units <= 0:
        return None

    whole_count = max(1, ceil(float(dividend)))
    total_units = whole_count * common_denominator

    # Keep the first version readable and prevent excessively large images.
    if total_units > 48 or common_denominator > 24:
        return None

    image_width = 1200
    margin_x = 80
    title_y = 45
    bar_y = 190
    bar_height = 170

    image = Image.new(
        "RGB",
        (image_width, 520),
        "white",
    )
    draw = ImageDraw.Draw(image)

    title_font = _font(38, bold=True)
    body_font = _font(27)
    result_font = _font(31, bold=True)

    dividend_text = _format_fraction(dividend)
    divisor_text = _format_fraction(divisor)
    quotient = dividend / divisor
    quotient_text = _format_fraction(quotient)

    title = (
        f"Visual explanation: "
        f"{dividend_text} ÷ {divisor_text}"
    )
    draw.text(
        (margin_x, title_y),
        title,
        fill="black",
        font=title_font,
    )

    available_width = image_width - (2 * margin_x)
    cell_width = available_width / total_units

    for index in range(total_units):
        x0 = margin_x + (index * cell_width)
        x1 = margin_x + ((index + 1) * cell_width)

        is_in_dividend = index < dividend_units
        fill = "#B8D8F0" if is_in_dividend else "#F3F3F3"

        draw.rectangle(
            [x0, bar_y, x1, bar_y + bar_height],
            fill=fill,
            outline="#6E6E6E",
            width=2,
        )

    # Draw whole-number boundaries.
    for whole_index in range(whole_count + 1):
        x = (
            margin_x
            + whole_index
            * common_denominator
            * cell_width
        )
        draw.line(
            [x, bar_y, x, bar_y + bar_height],
            fill="black",
            width=5,
        )

    # Outline each divisor-sized group inside the dividend.
    group_start = 0
    while group_start < dividend_units:
        group_end = min(
            group_start + divisor_units,
            dividend_units,
        )

        x0 = margin_x + (group_start * cell_width)
        x1 = margin_x + (group_end * cell_width)

        draw.rectangle(
            [
                x0,
                bar_y - 10,
                x1,
                bar_y + bar_height + 10,
            ],
            outline="#C84B31",
            width=5,
        )

        group_start += divisor_units

    note = (
        f"Each red outline represents a group of "
        f"{divisor_text}."
    )
    draw.text(
        (margin_x, 400),
        note,
        fill="black",
        font=body_font,
    )

    result = (
        f"{dividend_text} contains "
        f"{quotient_text} groups of {divisor_text}."
    )
    draw.text(
        (margin_x, 448),
        result,
        fill="black",
        font=result_font,
    )

    return image
def _create_ratio_bar(
    label_a: str,
    value_a: int,
    label_b: str,
    value_b: int,
) -> Image.Image | None:
    if value_a <= 0 or value_b <= 0:
        return None

    image = Image.new("RGB", (1200, 520), "white")
    draw = ImageDraw.Draw(image)

    title_font = _font(38, bold=True)
    body_font = _font(27)
    result_font = _font(31, bold=True)

    margin_x = 80
    bar_y = 170
    bar_height = 80
    total = value_a + value_b
    cell_count = total
    available_width = 1000
    cell_width = available_width / cell_count

    draw.text(
        (margin_x, 40),
        f"Visual explanation: ratio of {label_a} to {label_b}",
        fill="black",
        font=title_font,
    )

    color_a = resolve_visual_color(
        label_a,
        fallback_index=0,
    )
    color_b = resolve_visual_color(
        label_b,
        fallback_index=1,
    )

    current_x = margin_x
    for _ in range(value_a):
        draw.rectangle(
            [current_x, bar_y, current_x + cell_width, bar_y + bar_height],
            fill=color_a["fill"],
            outline=color_a["stroke"],
            width=2,
        )
        current_x += cell_width

    for _ in range(value_b):
        draw.rectangle(
            [current_x, bar_y, current_x + cell_width, bar_y + bar_height],
            fill=color_b["fill"],
            outline=color_b["stroke"],
            width=2,
        )
        current_x += cell_width

    draw.text(
        (margin_x, 280),
        f"{label_a}: {value_a}",
        fill="black",
        font=body_font,
    )
    draw.text(
        (margin_x + 260, 280),
        f"{label_b}: {value_b}",
        fill="black",
        font=body_font,
    )
    draw.text(
        (margin_x, 340),
        f"Ratio = {value_a}:{value_b}",
        fill="black",
        font=result_font,
    )

    return image
def _clean_unit_label(label: str) -> str:
    text = str(label).strip()
    text = re.sub(r"^1\s+", "", text)
    return text or "unit"


def _format_labeled_amount(
    amount: float,
    label: str,
) -> str:
    label = _clean_unit_label(label)

    if amount == int(amount):
        amount_text = str(int(amount))
    else:
        amount_text = f"{amount:g}"

    # Simple singular/plural cleanup for demo labels such as hours/miles/items.
    display_label = label
    if amount == 1 and display_label.endswith("s"):
        display_label = display_label[:-1]
    elif amount != 1 and not display_label.endswith("s"):
        display_label = display_label + "s"

    return f"{amount_text} {display_label}"


def _create_unit_rate_table(
    total_quantity: float,
    total_units: float,
    quantity_label: str,
    unit_label: str,
) -> Image.Image | None:
    """
    Render a deterministic unit-rate table.

    Example:
    total_quantity=180, quantity_label="miles",
    total_units=3, unit_label="hours"

    The table should read:
    3 hours -> 180 miles
    1 hour  -> 60 miles
    Unit rate = 60 miles per hour
    """

    if total_units <= 0:
        return None

    unit_rate = total_quantity / total_units

    image = Image.new("RGB", (1200, 520), "white")
    draw = ImageDraw.Draw(image)

    title_font = _font(38, bold=True)
    body_font = _font(27)
    result_font = _font(31, bold=True)

    quantity_label = _clean_unit_label(quantity_label)
    unit_label = _clean_unit_label(unit_label)
    singular_unit = unit_label[:-1] if unit_label.endswith("s") else unit_label

    draw.text(
        (80, 40),
        "Visual explanation: unit rate",
        fill="black",
        font=title_font,
    )

    draw.text(
        (80, 92),
        f"Find how many {quantity_label} there are for 1 {singular_unit}.",
        fill="#4B5563",
        font=body_font,
    )

    # table
    x0, y0 = 120, 170
    col1 = 440
    col2 = 820
    row_h = 80

    # header
    draw.rectangle([x0, y0, col1, y0 + row_h], outline="black", width=3, fill="#EAF2F8")
    draw.rectangle([col1, y0, col2, y0 + row_h], outline="black", width=3, fill="#EAF2F8")
    draw.text((150, y0 + 22), "Units", fill="black", font=body_font)
    draw.text((485, y0 + 22), "Quantity", fill="black", font=body_font)

    # total row
    draw.rectangle([x0, y0 + row_h, col1, y0 + 2 * row_h], outline="black", width=3)
    draw.rectangle([col1, y0 + row_h, col2, y0 + 2 * row_h], outline="black", width=3)
    draw.text(
        (150, y0 + row_h + 22),
        _format_labeled_amount(total_units, unit_label),
        fill="black",
        font=body_font,
    )
    draw.text(
        (485, y0 + row_h + 22),
        _format_labeled_amount(total_quantity, quantity_label),
        fill="black",
        font=body_font,
    )

    # unit row
    draw.rectangle([x0, y0 + 2 * row_h, col1, y0 + 3 * row_h], outline="black", width=3)
    draw.rectangle([col1, y0 + 2 * row_h, col2, y0 + 3 * row_h], outline="black", width=3)
    draw.text(
        (150, y0 + 2 * row_h + 22),
        _format_labeled_amount(1, unit_label),
        fill="black",
        font=body_font,
    )
    draw.text(
        (485, y0 + 2 * row_h + 22),
        _format_labeled_amount(unit_rate, quantity_label),
        fill="black",
        font=body_font,
    )

    draw.text(
        (120, 430),
        f"Unit rate = {unit_rate:.2f} {quantity_label} per {singular_unit}",
        fill="black",
        font=result_font,
    )

    return image

def _format_number(value: float) -> str:
    if value == int(value):
        return str(int(value))
    return f"{value:g}"


def _optional_float(value: Any) -> float | None:
    if value is None or value == "":
        return None

    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _create_whole_number_division_tape(
    total: float,
    group_size: float,
    group_count: Any = None,
    mode: str = "measurement_division",
) -> Image.Image | None:
    """
    Deterministic tape diagram for whole-number division.

    Measurement division:
        total and group size are known; number of groups is unknown.
        Example: 365 ÷ 23 means "How many groups of 23 are in 365?"

    Equal sharing:
        total and number of groups are known; group size is unknown.
    """

    if total <= 0 or group_size <= 0:
        return None

    known_group_count = _optional_float(group_count)

    image = Image.new("RGB", (1200, 520), "white")
    draw = ImageDraw.Draw(image)

    title_font = _font(38, bold=True)
    body_font = _font(27)
    small_font = _font(23)
    result_font = _font(31, bold=True)

    total_text = _format_number(total)
    group_size_text = _format_number(group_size)

    draw.text(
        (80, 40),
        "Visual explanation: division tape diagram",
        fill="black",
        font=title_font,
    )

    draw.text(
        (80, 92),
        f"Think of {total_text} as groups of {group_size_text}.",
        fill="#4B5563",
        font=body_font,
    )

    bar_x = 120
    bar_y = 210
    bar_width = 900
    bar_height = 90

    if known_group_count and known_group_count > 0 and known_group_count <= 8:
        display_parts = int(known_group_count)
        show_exact_count = True
    else:
        display_parts = 6
        show_exact_count = False

    cell_width = bar_width / display_parts

    for index in range(display_parts):
        x0 = bar_x + index * cell_width
        x1 = bar_x + (index + 1) * cell_width

        draw.rectangle(
            [x0, bar_y, x1, bar_y + bar_height],
            fill="#D9F2F2",
            outline="#1F6F68",
            width=3,
        )

        if show_exact_count or index < display_parts - 1:
            label = group_size_text
        else:
            label = "..."

        draw.text(
            (x0 + cell_width / 2 - 16, bar_y + 28),
            label,
            fill="#1F6F68",
            font=body_font,
        )

    # Total label above the tape.
    total_label = f"Total = {total_text}"
    draw.text(
        (bar_x + 330, bar_y - 52),
        total_label,
        fill="#1F6F68",
        font=result_font,
    )

    # Unknown / known group count below the tape.
    if show_exact_count:
        group_label = f"{display_parts} groups of {group_size_text}"
    else:
        group_label = f"Number of groups of {group_size_text} = ?"

    draw.text(
        (bar_x + 260, bar_y + bar_height + 35),
        group_label,
        fill="#1F6F68",
        font=result_font,
    )

    # Estimation support, without giving the final answer.
    draw.text(
        (80, 430),
        (
            f"Use multiples of {group_size_text} to estimate how many "
            f"groups fit into {total_text}."
        ),
        fill="black",
        font=small_font,
    )

    return image


def _create_fraction_decimal_bar(
    fraction_value: Fraction,
    decimal_value: float,
) -> Image.Image | None:
    if fraction_value < 0 or fraction_value > 1:
        return None

    image = Image.new("RGB", (1200, 520), "white")
    draw = ImageDraw.Draw(image)

    title_font = _font(38, bold=True)
    body_font = _font(27)
    result_font = _font(31, bold=True)

    draw.text(
        (80, 40),
        "Visual explanation: fraction and decimal",
        fill="black",
        font=title_font,
    )

    bar_x = 100
    bar_y = 180
    bar_width = 900
    bar_height = 80

    denominator = fraction_value.denominator
    numerator = fraction_value.numerator
    cell_width = bar_width / denominator

    for i in range(denominator):
        x0 = bar_x + i * cell_width
        x1 = bar_x + (i + 1) * cell_width
        fill = "#B8D8F0" if i < numerator else "#F3F3F3"
        draw.rectangle(
            [x0, bar_y, x1, bar_y + bar_height],
            fill=fill,
            outline="black",
            width=2,
        )

    draw.text(
        (100, 300),
        f"Fraction: {numerator}/{denominator}",
        fill="black",
        font=body_font,
    )
    draw.text(
        (100, 350),
        f"Decimal: {decimal_value}",
        fill="black",
        font=body_font,
    )
    draw.text(
        (100, 420),
        f"{numerator}/{denominator} = {decimal_value}",
        fill="black",
        font=result_font,
    )

    return image
