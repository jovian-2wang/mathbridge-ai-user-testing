"""Render only approved, database-authored curriculum visual specifications.

There is intentionally no LLM SVG path, generic visual planner fallback, or
legacy problem-specific template in this module. If a curriculum record has no
supported visual specification, the caller receives ``None`` and shows no
visual rather than inventing one.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont


def _font(size: int, bold: bool = False) -> ImageFont.ImageFont:
    candidates = []
    if bold:
        candidates.extend(
            [
                "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
                "/System/Library/Fonts/Supplemental/Helvetica Bold.ttf",
            ]
        )
    else:
        candidates.extend(
            [
                "/System/Library/Fonts/Supplemental/Arial.ttf",
                "/System/Library/Fonts/Supplemental/Helvetica.ttf",
            ]
        )
    for candidate in candidates:
        if Path(candidate).exists():
            return ImageFont.truetype(candidate, size=size)
    return ImageFont.load_default()


def create_visual(
    visual_type: str,
    visual_data: dict[str, Any],
) -> Image.Image | None:
    """Render one approved visual type; reject every legacy or invented type."""
    if not isinstance(visual_data, dict):
        return None
    try:
        if visual_type == "source_task_count_model":
            return _create_source_task_count_model(
                title=str(visual_data.get("title") or "Reviewed class-task model"),
                caption=str(visual_data.get("caption") or ""),
                instruction=str(visual_data.get("instruction") or ""),
                item_shape=str(visual_data.get("item_shape") or ""),
                groups=visual_data.get("groups"),
                object_singular=str(visual_data.get("object_singular") or "object"),
                object_plural=str(visual_data.get("object_plural") or "objects"),
            )
        if visual_type == "source_task_ratio_table":
            return _create_ratio_table(visual_data)
        if visual_type == "source_task_double_number_line":
            return _create_double_number_line(visual_data)
        return None
    except (TypeError, ValueError):
        return None


def _approved_hex_color(value: Any) -> str | None:
    """Accept only an explicit color defined by the curriculum record."""
    color = str(value or "").strip()
    return color if re.fullmatch(r"#[0-9a-fA-F]{6}", color) else None


def _create_source_task_count_model(
    *,
    title: str,
    caption: str,
    instruction: str,
    item_shape: str,
    groups: Any,
    object_singular: str,
    object_plural: str,
) -> Image.Image | None:
    """Render exact names, counts, and colors supplied by Supabase."""
    if not isinstance(groups, list) or not groups or len(groups) > 6:
        return None

    if item_shape not in {"circle", "cup", "square"}:
        return None

    approved_groups: list[dict[str, Any]] = []
    for group in groups:
        if not isinstance(group, dict):
            return None
        try:
            count = int(group.get("count"))
        except (TypeError, ValueError):
            return None
        label = str(group.get("label") or "").strip()
        color = _approved_hex_color(group.get("color"))
        if not label or not color or count <= 0 or count > 20:
            return None
        approved_groups.append({"label": label, "count": count, "color": color})

    width = 1200
    group_height = 150
    height = 150 + group_height * len(approved_groups) + 110
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font = _font(35, bold=True)
    label_font = _font(26, bold=True)
    body_font = _font(23)
    count_font = _font(21, bold=True)
    margin_x = 70

    draw.text((margin_x, 38), title, fill="#1F2937", font=title_font)
    if instruction:
        draw.text((margin_x, 86), instruction, fill="#374151", font=body_font)

    for row_index, group in enumerate(approved_groups):
        y = 145 + row_index * group_height
        count = group["count"]
        label = group["label"]
        color = group["color"]
        noun = object_singular if count == 1 else object_plural
        draw.text(
            (margin_x, y),
            f"{count} {label} {noun}",
            fill="#111827",
            font=label_font,
        )
        for index in range(count):
            x0 = margin_x + index * 96
            x1 = x0 + 78
            cup_y = y + 45
            if item_shape == "circle":
                draw.ellipse(
                    [x0, cup_y, x1, cup_y + 78],
                    fill=color,
                    outline="#374151",
                    width=3,
                )
            elif item_shape == "square":
                draw.rounded_rectangle(
                    [x0, cup_y, x1, cup_y + 78],
                    radius=4,
                    fill=color,
                    outline="#374151",
                    width=3,
                )
            else:
                draw.rounded_rectangle(
                    [x0, cup_y, x1, cup_y + 70],
                    radius=10,
                    fill=color,
                    outline="#374151",
                    width=3,
                )
                draw.ellipse(
                    [x0 + 4, cup_y - 8, x1 - 4, cup_y + 12],
                    fill=color,
                    outline="#374151",
                    width=2,
                )
            draw.text(
                (x0 + 30, cup_y + 24),
                str(index + 1),
                fill="#111827",
                font=count_font,
            )

    if caption:
        draw.text((margin_x, height - 58), caption, fill="#4B5563", font=body_font)
    return image


def _create_ratio_table(specification: dict[str, Any]) -> Image.Image | None:
    """Draw only labels and values explicitly supplied by the visual record."""
    parameters = specification.get("parameters")
    if not isinstance(parameters, dict):
        return None
    top_label = str(parameters.get("top_label") or "").strip()
    bottom_label = str(parameters.get("bottom_label") or "").strip()
    columns = parameters.get("columns")
    if not isinstance(columns, list):
        top_values = parameters.get("top_values") or []
        bottom_values = parameters.get("bottom_values") or []
        if not isinstance(top_values, list) or not isinstance(bottom_values, list) or len(top_values) != len(bottom_values):
            return None
        columns = [{"label": "", "top": top, "bottom": bottom} for top, bottom in zip(top_values, bottom_values)]
    if not top_label or not bottom_label or not columns or len(columns) > 4:
        return None
    width, height = 1200, 350
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font, label_font, body_font = _font(32, True), _font(24, True), _font(24)
    draw.text((65, 32), str(specification.get("title") or "Approved ratio table"), fill="#1F2937", font=title_font)
    x, y, label_width, cell_width, cell_height = 65, 105, 250, 200, 72
    for row_index, label in enumerate((top_label, bottom_label)):
        row_y = y + row_index * cell_height
        draw.rounded_rectangle([x, row_y, x + label_width, row_y + cell_height], radius=8, fill="#EAF2FF", outline="#64748B", width=2)
        draw.text((x + 18, row_y + 22), label, fill="#111827", font=label_font)
    for index, column in enumerate(columns):
        if not isinstance(column, dict):
            return None
        col_x = x + label_width + index * cell_width
        column_label = str(column.get("label") or "").strip()
        if column_label:
            draw.text((col_x + 12, y - 32), column_label, fill="#374151", font=body_font)
        for row_index, value in enumerate((column.get("top"), column.get("bottom"))):
            row_y = y + row_index * cell_height
            draw.rounded_rectangle([col_x, row_y, col_x + cell_width, row_y + cell_height], radius=8, fill="#FFFFFF", outline="#64748B", width=2)
            draw.text((col_x + 78, row_y + 22), str(value), fill="#111827", font=label_font)
    caption = str(specification.get("caption") or "")
    if caption:
        draw.text((65, 295), caption, fill="#4B5563", font=body_font)
    return image


def _create_double_number_line(specification: dict[str, Any]) -> Image.Image | None:
    """Render the database's paired values; no numbers are inferred in code."""
    parameters = specification.get("parameters")
    if not isinstance(parameters, dict):
        return None
    raw_series = parameters.get("series")
    if isinstance(raw_series, list):
        series = raw_series
    else:
        series = [{
            "label": "", "top_label": parameters.get("top_label"), "bottom_label": parameters.get("bottom_label"),
            "top_values": parameters.get("top_values"), "bottom_values": parameters.get("bottom_values"),
        }]
    if not series or len(series) > 3:
        return None
    width, height = 1200, 190 + len(series) * 175
    image = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(image)
    title_font, label_font, body_font = _font(32, True), _font(23, True), _font(21)
    draw.text((65, 32), str(specification.get("title") or "Approved double number line"), fill="#1F2937", font=title_font)
    for series_index, item in enumerate(series):
        if not isinstance(item, dict):
            return None
        top_values, bottom_values = item.get("top_values"), item.get("bottom_values")
        if not isinstance(top_values, list) or not isinstance(bottom_values, list) or len(top_values) != len(bottom_values) or not top_values or len(top_values) > 5:
            return None
        y = 115 + series_index * 175
        label = str(item.get("label") or "").strip()
        if label:
            draw.text((65, y - 28), label, fill="#374151", font=label_font)
        for row_offset, label_key, values, color in ((0, "top_label", top_values, "#2563EB"), (68, "bottom_label", bottom_values, "#D97706")):
            draw.text((65, y + row_offset), str(item.get(label_key) or ""), fill="#111827", font=body_font)
            x0, x1 = 290, 1020
            draw.line((x0, y + row_offset + 15, x1, y + row_offset + 15), fill=color, width=4)
            for index, value in enumerate(values):
                x = x0 + index * ((x1 - x0) // max(len(values) - 1, 1))
                draw.ellipse([x - 7, y + row_offset + 8, x + 7, y + row_offset + 22], fill=color)
                draw.text((x - 20, y + row_offset + 32), str(value), fill="#111827", font=body_font)
    caption = str(specification.get("caption") or "")
    if caption:
        draw.text((65, height - 45), caption, fill="#4B5563", font=body_font)
    return image
