from __future__ import annotations

"""Renderer capability registry. Knows HOW to render, never WHEN/WHY to render."""

import html
from typing import Any, Callable, Mapping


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
        x = x0 + i*step
        p += [
            f'<line x1="{x}" y1="{ty-10}" x2="{x}" y2="{ty+10}" stroke="#2d3748" stroke-width="2"/>',
            f'<line x1="{x}" y1="{by-10}" x2="{x}" y2="{by+10}" stroke="#2d3748" stroke-width="2"/>',
            f'<line x1="{x}" y1="{ty+12}" x2="{x}" y2="{by-12}" stroke="#cbd5e0" stroke-width="2" stroke-dasharray="5,5"/>',
            f'<text x="{x}" y="{ty-18}" text-anchor="middle" font-size="18" font-weight="700">{_e(top[i])}</text>',
            f'<text x="{x}" y="{by+34}" text-anchor="middle" font-size="18" font-weight="700">{_e(bottom[i])}</text>',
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


Renderer = Callable[[Mapping[str, Any]], str]

RENDERERS: dict[str, Renderer] = {
    "ratio_table": render_ratio_table,
    "double_number_line": render_double_number_line,
}


def render_registered(name: str, parameters: Mapping[str, Any] | None) -> str:
    renderer = RENDERERS.get(str(name or "").strip())
    return str(renderer(parameters or {}) or "").strip() if renderer else ""


__all__ = ["RENDERERS", "render_registered"]
