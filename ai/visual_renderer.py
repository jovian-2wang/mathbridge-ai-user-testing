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
    if visual_type != "source_task_count_model" or not isinstance(visual_data, dict):
        return None
    try:
        return _create_source_task_count_model(
            title=str(visual_data.get("title") or "Reviewed class-task model"),
            caption=str(visual_data.get("caption") or ""),
            instruction=str(visual_data.get("instruction") or ""),
            item_shape=str(visual_data.get("item_shape") or ""),
            groups=visual_data.get("groups"),
            object_singular=str(visual_data.get("object_singular") or "object"),
            object_plural=str(visual_data.get("object_plural") or "objects"),
        )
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
