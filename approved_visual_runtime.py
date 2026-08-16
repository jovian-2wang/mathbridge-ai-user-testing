from __future__ import annotations

"""Controlled, database-first visual runtime for MathBridge approved tasks."""

import html
from typing import Any

SVG_WIDTH = 720
SVG_HEIGHT = 360


def _escape(value: Any) -> str:
    return html.escape(str(value if value is not None else ""), quote=True)


def _none(reason: str) -> dict[str, Any]:
    return {
        "needs_visual": False,
        "visual_type": "none",
        "visual_data": {},
        "reason": reason,
        "reveals_answer": False,
        "generated_by": "Approved Visual Runtime",
        "visual_id": None,
        "representation_type": "none",
        "approved_visual_attached": False,
        "show_rule_active": False,
    }


def _svg_plan(*, svg: str, caption: str, reason: str, visual_id: str, representation_type: str) -> dict[str, Any]:
    return {
        "needs_visual": True,
        "visual_type": "llm_svg",  # reuse the existing SVG rendering branch in student.py
        "visual_data": {"svg": svg, "caption": caption},
        "reason": reason,
        "reveals_answer": False,
        "generated_by": "Approved Visual Runtime",
        "visual_id": visual_id,
        "representation_type": representation_type,
        "approved_visual_attached": True,
        "show_rule_active": True,
    }


def _visual_requested(user_text: str) -> bool:
    text = str(user_text or "").casefold()
    markers = (
        "show me", "visual", "diagram", "draw", "picture", "graph", "table", "number line",
        "图", "画", "图片", "图形", "表格", "数轴",
        "mostrar", "muéstrame", "muestrame", "diagrama", "gráfica", "grafica", "tabla",
    )
    return any(marker in text for marker in markers)


def _should_show(show_rule: str, hint_level: int, user_text: str, *, task_presentation: bool) -> bool:
    rule = str(show_rule or "").strip().casefold()
    if rule in {"always", "on_load", "on_task_start"}:
        return True
    if _visual_requested(user_text):
        return True
    if rule in {"on_hint_level_3_or_request", "hint_level_3_or_request", "on_hint_3_or_request"}:
        # student.py passes the hint level before it increments the turn.
        return (not task_presentation) and int(hint_level or 0) >= 2
    return False


def _first_task_visual(task: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(task, dict):
        return None
    visuals = [item for item in (task.get("visuals") or []) if isinstance(item, dict)]
    if not visuals:
        return None
    for role in ("required", "primary", "support"):
        for item in visuals:
            if str(item.get("visual_role") or "").casefold() == role:
                return item
    return visuals[0]


def _normalise_visual_entry(entry: dict[str, Any]) -> dict[str, Any]:
    spec = entry.get("visual_spec") if isinstance(entry.get("visual_spec"), dict) else {}
    visual_id = str(entry.get("visual_id") or spec.get("visual_id") or spec.get("renderer") or "").strip()
    renderer = str(spec.get("renderer") or entry.get("renderer") or entry.get("representation_type") or visual_id).strip()
    parameters = (
        spec.get("parameters") if isinstance(spec.get("parameters"), dict)
        else entry.get("parameters") if isinstance(entry.get("parameters"), dict)
        else {}
    )
    show = str(spec.get("show") or entry.get("show") or "on_hint_level_3_or_request")
    caption = str(spec.get("caption") or entry.get("caption") or f"Approved {renderer.replace('_', ' ')} representation.")
    svg = str(spec.get("svg") or entry.get("svg") or "").strip()
    return {
        "visual_id": visual_id or renderer,
        "renderer": renderer,
        "parameters": parameters,
        "show": show,
        "caption": caption,
        "svg": svg,
    }


def _row_values(params: dict[str, Any]) -> tuple[str, str, list[Any], list[Any], list[str]]:
    top_label = str(params.get("top_label") or "Top quantity")
    bottom_label = str(params.get("bottom_label") or "Bottom quantity")
    columns = params.get("columns")
    if isinstance(columns, list) and columns:
        labels, top_values, bottom_values = [], [], []
        for index, column in enumerate(columns):
            if not isinstance(column, dict):
                continue
            labels.append(str(column.get("label") or f"Column {index + 1}"))
            top_values.append(column.get("top", ""))
            bottom_values.append(column.get("bottom", ""))
        return top_label, bottom_label, top_values, bottom_values, labels

    top_values = list(params.get("top_values") or [])
    bottom_values = list(params.get("bottom_values") or [])
    count = max(len(top_values), len(bottom_values), 1)
    top_values += [""] * (count - len(top_values))
    bottom_values += [""] * (count - len(bottom_values))
    return top_label, bottom_label, top_values, bottom_values, [""] * count


def _ratio_table_svg(params: dict[str, Any]) -> str:
    top_label, bottom_label, top_values, bottom_values, labels = _row_values(params)
    n = max(len(top_values), len(bottom_values), 1)
    left, right = 190, 650
    cell_w = (right - left) / n
    y_top, row_h = 112, 72
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {SVG_WIDTH} {SVG_HEIGHT}" width="{SVG_WIDTH}" height="{SVG_HEIGHT}" role="img" aria-label="Approved ratio table">',
        '<rect width="720" height="360" fill="#ffffff"/>',
        '<text x="360" y="42" text-anchor="middle" font-size="24" font-weight="700" fill="#1a202c">Ratio Table</text>',
        f'<text x="170" y="{y_top + 43}" text-anchor="end" font-size="17" font-weight="700" fill="#2d3748">{_escape(top_label)}</text>',
        f'<text x="170" y="{y_top + row_h + 43}" text-anchor="end" font-size="17" font-weight="700" fill="#2d3748">{_escape(bottom_label)}</text>',
    ]
    for i in range(n):
        x = left + i * cell_w
        parts += [
            f'<rect x="{x}" y="{y_top}" width="{cell_w}" height="{row_h}" fill="#ebf8ff" stroke="#4a5568" stroke-width="2"/>',
            f'<rect x="{x}" y="{y_top + row_h}" width="{cell_w}" height="{row_h}" fill="#fffaf0" stroke="#4a5568" stroke-width="2"/>',
            f'<text x="{x + cell_w/2}" y="{y_top + 45}" text-anchor="middle" font-size="22" font-weight="700" fill="#2b6cb0">{_escape(top_values[i])}</text>',
            f'<text x="{x + cell_w/2}" y="{y_top + row_h + 45}" text-anchor="middle" font-size="22" font-weight="700" fill="#c05621">{_escape(bottom_values[i])}</text>',
        ]
        if labels[i]:
            parts.append(f'<text x="{x + cell_w/2}" y="{y_top - 16}" text-anchor="middle" font-size="14" font-weight="700" fill="#4a5568">{_escape(labels[i])}</text>')
    parts += [
        '<text x="360" y="310" text-anchor="middle" font-size="15" fill="#4a5568">Read each vertical column as one paired relationship.</text>',
        '</svg>',
    ]
    return "".join(parts)


def _single_number_line(params: dict[str, Any], *, y_offset: int = 0, title: str = "") -> str:
    top_label = str(params.get("top_label") or "Top quantity")
    bottom_label = str(params.get("bottom_label") or "Bottom quantity")
    top_values = list(params.get("top_values") or [])
    bottom_values = list(params.get("bottom_values") or [])
    n = max(len(top_values), len(bottom_values), 2)
    top_values += [""] * (n - len(top_values))
    bottom_values += [""] * (n - len(bottom_values))
    x0, x1 = 180, 640
    step = (x1 - x0) / max(n - 1, 1)
    top_y, bottom_y = 105 + y_offset, 190 + y_offset
    parts = []
    if title:
        parts.append(f'<text x="360" y="{70 + y_offset}" text-anchor="middle" font-size="16" font-weight="700" fill="#2d3748">{_escape(title)}</text>')
    parts += [
        f'<text x="155" y="{top_y + 6}" text-anchor="end" font-size="15" font-weight="700" fill="#2d3748">{_escape(top_label)}</text>',
        f'<text x="155" y="{bottom_y + 6}" text-anchor="end" font-size="15" font-weight="700" fill="#2d3748">{_escape(bottom_label)}</text>',
        f'<line x1="{x0}" y1="{top_y}" x2="{x1}" y2="{top_y}" stroke="#2b6cb0" stroke-width="4"/>',
        f'<line x1="{x0}" y1="{bottom_y}" x2="{x1}" y2="{bottom_y}" stroke="#c05621" stroke-width="4"/>',
    ]
    for i in range(n):
        x = x0 + i * step
        parts += [
            f'<line x1="{x}" y1="{top_y - 10}" x2="{x}" y2="{top_y + 10}" stroke="#2d3748" stroke-width="2"/>',
            f'<line x1="{x}" y1="{bottom_y - 10}" x2="{x}" y2="{bottom_y + 10}" stroke="#2d3748" stroke-width="2"/>',
            f'<line x1="{x}" y1="{top_y + 12}" x2="{x}" y2="{bottom_y - 12}" stroke="#cbd5e0" stroke-width="2" stroke-dasharray="5,5"/>',
            f'<text x="{x}" y="{top_y - 18}" text-anchor="middle" font-size="18" font-weight="700" fill="#2b6cb0">{_escape(top_values[i])}</text>',
            f'<text x="{x}" y="{bottom_y + 34}" text-anchor="middle" font-size="18" font-weight="700" fill="#c05621">{_escape(bottom_values[i])}</text>',
        ]
    return "".join(parts)


def _double_number_line_svg(params: dict[str, Any]) -> str:
    series = params.get("series")
    if isinstance(series, list):
        usable = [item for item in series[:2] if isinstance(item, dict)]
        if len(usable) == 2:
            return "".join([
                '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 620" width="720" height="620" role="img" aria-label="Approved double number line comparison">',
                '<rect width="720" height="620" fill="#ffffff"/>',
                '<text x="360" y="35" text-anchor="middle" font-size="24" font-weight="700" fill="#1a202c">Double Number Lines</text>',
                _single_number_line(usable[0], y_offset=10, title=str(usable[0].get("label") or "Series A")),
                _single_number_line(usable[1], y_offset=285, title=str(usable[1].get("label") or "Series B")),
                '<text x="360" y="595" text-anchor="middle" font-size="14" fill="#4a5568">Compare corresponding positions using the same unit basis.</text>',
                '</svg>',
            ])
    return "".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {SVG_WIDTH} {SVG_HEIGHT}" width="{SVG_WIDTH}" height="{SVG_HEIGHT}" role="img" aria-label="Approved double number line">',
        '<rect width="720" height="360" fill="#ffffff"/>',
        '<text x="360" y="38" text-anchor="middle" font-size="24" font-weight="700" fill="#1a202c">Double Number Line</text>',
        _single_number_line(params),
        '<text x="360" y="325" text-anchor="middle" font-size="14" fill="#4a5568">Aligned marks show corresponding quantities.</text>',
        '</svg>',
    ])


def plan_approved_task_visual(*, task: dict[str, Any] | None, hint_level: int = 0, user_text: str = "", task_presentation: bool = False) -> dict[str, Any]:
    entry = _first_task_visual(task)
    if not entry:
        return _none("The active approved task has no attached visual.")
    visual = _normalise_visual_entry(entry)
    if not _should_show(visual["show"], hint_level, user_text, task_presentation=task_presentation):
        plan = _none(f"Approved visual exists but its show rule '{visual['show']}' is not active yet.")
        plan["approved_visual_attached"] = True
        return plan
    if visual["svg"]:
        return _svg_plan(svg=visual["svg"], caption=visual["caption"], reason="Using the exact reviewed SVG attached to the approved task.", visual_id=visual["visual_id"], representation_type=visual["renderer"] or visual["visual_id"])
    renderer = str(visual["renderer"] or visual["visual_id"]).casefold()
    if renderer == "ratio_table":
        return _svg_plan(svg=_ratio_table_svg(visual["parameters"]), caption=visual["caption"], reason="Rendered from the approved ratio-table specification attached to the task.", visual_id=visual["visual_id"], representation_type="ratio_table")
    if renderer == "double_number_line":
        return _svg_plan(svg=_double_number_line_svg(visual["parameters"]), caption=visual["caption"], reason="Rendered from the approved double-number-line specification attached to the task.", visual_id=visual["visual_id"], representation_type="double_number_line")
    plan = _none(f"Approved visual '{visual['visual_id']}' is attached, but no deterministic renderer is implemented for '{renderer}'.")
    plan["approved_visual_attached"] = True
    plan["show_rule_active"] = True
    return plan


__all__ = ["plan_approved_task_visual"]
