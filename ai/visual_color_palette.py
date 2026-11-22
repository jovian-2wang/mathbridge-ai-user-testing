from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from typing import Any


# Shared semantic palette for student-facing math visuals.
#
# Design goals:
# - labels that name a color render with that color;
# - renderers can share the same palette instead of inventing their own
#   unrelated color constants;
# - explicit approved colors remain usable as a fallback when a label does not
#   contain a recognized color word;
# - dark outlines/text are chosen so light fills remain readable for children.
VISUAL_COLOR_PALETTE: dict[str, dict[str, str]] = {
    "blue":      {"fill": "#90CDF4", "stroke": "#2B6CB0", "text": "#1A365D"},
    "navy":      {"fill": "#7F9CF5", "stroke": "#2C5282", "text": "#1A365D"},
    "yellow":    {"fill": "#F6E05E", "stroke": "#B7791F", "text": "#744210"},
    "gold":      {"fill": "#F6C453", "stroke": "#B7791F", "text": "#744210"},
    "red":       {"fill": "#FC8181", "stroke": "#C53030", "text": "#742A2A"},
    "maroon":    {"fill": "#E28A8A", "stroke": "#822727", "text": "#5B1A1A"},
    "green":     {"fill": "#68D391", "stroke": "#2F855A", "text": "#22543D"},
    "lime":      {"fill": "#9AE66E", "stroke": "#4C8A2B", "text": "#27551A"},
    "orange":    {"fill": "#F6AD55", "stroke": "#C05621", "text": "#7B341E"},
    "purple":    {"fill": "#B794F4", "stroke": "#6B46C1", "text": "#44337A"},
    "violet":    {"fill": "#C4A7E7", "stroke": "#805AD5", "text": "#44337A"},
    "pink":      {"fill": "#FBB6CE", "stroke": "#B83280", "text": "#702459"},
    "teal":      {"fill": "#4FD1C5", "stroke": "#2C7A7B", "text": "#234E52"},
    "cyan":      {"fill": "#76E4F7", "stroke": "#0987A0", "text": "#065666"},
    "turquoise": {"fill": "#63D7C7", "stroke": "#238A7E", "text": "#174F49"},
    "indigo":    {"fill": "#A3BFFA", "stroke": "#4C51BF", "text": "#3C366B"},
    "brown":     {"fill": "#D6A77A", "stroke": "#8B5E34", "text": "#5C3B20"},
    "beige":     {"fill": "#E8D8B8", "stroke": "#9C7A4A", "text": "#5C4630"},
    "gray":      {"fill": "#CBD5E0", "stroke": "#4A5568", "text": "#1A202C"},
    "black":     {"fill": "#2D3748", "stroke": "#1A202C", "text": "#FFFFFF"},
    "white":     {"fill": "#FFFFFF", "stroke": "#718096", "text": "#1A202C"},
}

# Longer / more specific phrases are checked first.
_COLOR_ALIASES: tuple[tuple[str, str], ...] = (
    ("navy blue", "navy"),
    ("dark blue", "navy"),
    ("light blue", "blue"),
    ("sky blue", "blue"),
    ("golden", "gold"),
    ("gold", "gold"),
    ("yellow", "yellow"),
    ("maroon", "maroon"),
    ("burgundy", "maroon"),
    ("red", "red"),
    ("light green", "green"),
    ("dark green", "green"),
    ("lime green", "lime"),
    ("lime", "lime"),
    ("green", "green"),
    ("orange", "orange"),
    ("lavender", "violet"),
    ("violet", "violet"),
    ("purple", "purple"),
    ("magenta", "pink"),
    ("pink", "pink"),
    ("turquoise", "turquoise"),
    ("aqua", "cyan"),
    ("cyan", "cyan"),
    ("teal", "teal"),
    ("indigo", "indigo"),
    ("brown", "brown"),
    ("tan", "beige"),
    ("beige", "beige"),
    ("grey", "gray"),
    ("gray", "gray"),
    ("black", "black"),
    ("white", "white"),
    ("blue", "blue"),
)

# Used when a story label does not name a color and the approved spec does not
# provide one. Keep adjacent fallback rows visually distinct.
_DEFAULT_DISTINCT_ORDER: tuple[str, ...] = (
    "blue",
    "orange",
    "green",
    "purple",
    "yellow",
    "teal",
    "red",
    "pink",
    "cyan",
    "brown",
    "indigo",
    "lime",
)


def infer_semantic_color_name(label: Any) -> str:
    """Return a canonical color named in a story/object label, if present."""
    text = str(label or "").strip().casefold()
    if not text:
        return ""

    for alias, canonical in _COLOR_ALIASES:
        if re.search(rf"(?<![a-z]){re.escape(alias)}(?![a-z])", text):
            return canonical
    return ""


def _valid_hex(value: Any) -> str:
    text = str(value or "").strip()
    if re.fullmatch(r"#[0-9a-fA-F]{6}", text):
        return text.upper()
    return ""


def resolve_visual_color(
    label: Any = "",
    *,
    fallback_index: int = 0,
    fallback_hex: Any = "",
) -> dict[str, str]:
    """Resolve one reusable visual color.

    Priority:
    1. A semantic color explicitly named by the quantity/object label.
    2. An approved/spec-provided hex color.
    3. A stable distinct palette fallback.

    The returned dict always has: name, fill, stroke, text, source.
    """
    semantic = infer_semantic_color_name(label)
    if semantic:
        item = dict(VISUAL_COLOR_PALETTE[semantic])
        item.update({"name": semantic, "source": "semantic_label"})
        return item

    explicit = _valid_hex(fallback_hex)
    if explicit:
        return {
            "name": "custom",
            "fill": explicit,
            "stroke": "#334155",
            "text": "#172033",
            "source": "approved_hex",
        }

    canonical = _DEFAULT_DISTINCT_ORDER[
        int(fallback_index or 0) % len(_DEFAULT_DISTINCT_ORDER)
    ]
    item = dict(VISUAL_COLOR_PALETTE[canonical])
    item.update({"name": canonical, "source": "palette_fallback"})
    return item


# Keep monochrome SVG correction beside the palette it uses. This is part of
# the existing visual runtime, not a separate renderer or fallback route.
_SVG_SHAPES = {"rect", "circle", "ellipse", "polygon", "polyline", "line", "path", "use"}
_SVG_NEUTRAL = {
    "", "none", "transparent", "black", "white", "gray", "grey", "silver",
    "#000", "#000000", "#111", "#111111", "#222", "#222222", "#333", "#333333",
    "#444", "#444444", "#555", "#555555", "#666", "#666666", "#777", "#777777",
    "#888", "#888888", "#999", "#999999", "#aaa", "#aaaaaa", "#bbb", "#bbbbbb",
    "#ccc", "#cccccc", "#ddd", "#dddddd", "#eee", "#eeeeee", "#fff", "#ffffff",
}


def _svg_local_name(tag: str) -> str:
    return str(tag).rsplit("}", 1)[-1].casefold()


def _svg_style_map(node: ET.Element) -> dict[str, str]:
    pairs = {}
    for item in str(node.attrib.get("style") or "").split(";"):
        key, sep, value = item.partition(":")
        if sep and key.strip():
            pairs[key.strip().casefold()] = value.strip()
    return pairs


def _svg_paint(node: ET.Element, key: str) -> str:
    return str(_svg_style_map(node).get(key) or node.attrib.get(key) or "").strip().casefold()


def _is_chromatic_svg_paint(value: str) -> bool:
    text = str(value or "").strip().casefold()
    if text in _SVG_NEUTRAL:
        return False
    match = re.fullmatch(r"#([0-9a-f]{6})", text)
    if match:
        rgb = tuple(int(match.group(1)[i:i + 2], 16) for i in (0, 2, 4))
        return max(rgb) - min(rgb) >= 28
    match = re.fullmatch(r"#([0-9a-f]{3})", text)
    if match:
        rgb = tuple(int(ch * 2, 16) for ch in match.group(1))
        return max(rgb) - min(rgb) >= 28
    match = re.fullmatch(r"rgb\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)\s*\)", text)
    if match:
        rgb = tuple(int(v) for v in match.groups())
        return max(rgb) - min(rgb) >= 28
    return text not in _SVG_NEUTRAL


def _is_svg_canvas_background(node: ET.Element, root: ET.Element) -> bool:
    if _svg_local_name(node.tag) != "rect":
        return False
    try:
        x, y, width, height = [float(v) for v in re.findall(r"[-+]?\d+(?:\.\d+)?", root.attrib.get("viewBox", ""))]
        rx = float(node.attrib.get("x", 0))
        ry = float(node.attrib.get("y", 0))
        def extent(value, total):
            value = str(value).strip()
            return float(value[:-1])*total/100 if value.endswith('%') else float(value.replace('px',''))
        rw = extent(node.attrib.get("width", "0"), width)
        rh = extent(node.attrib.get("height", "0"), height)
        return rx <= x and ry <= y and rw >= width and rh >= height
    except (TypeError, ValueError):
        return False


def _set_svg_paint(node: ET.Element, key: str, value: str) -> None:
    node.attrib[key] = value
    styles = _svg_style_map(node)
    styles[key] = value
    node.attrib["style"] = ";".join(f"{name}:{paint}" for name, paint in styles.items())


def svg_has_chromatic_geometry(svg: str) -> bool:
    try:
        root = ET.fromstring(str(svg or ""))
    except Exception:
        return False
    for node in root.iter():
        if _svg_local_name(node.tag) not in _SVG_SHAPES or _is_svg_canvas_background(node, root):
            continue
        if _is_chromatic_svg_paint(_svg_paint(node, "fill")) or _is_chromatic_svg_paint(_svg_paint(node, "stroke")):
            return True
    return False


def colorize_svg_if_monochrome(svg: str) -> str:
    """Preserve authored color; tint neutral geometric marks when needed."""
    text = str(svg or "").strip()
    if not text or svg_has_chromatic_geometry(text):
        return text
    try:
        root = ET.fromstring(text)
    except Exception:
        return text

    ET.register_namespace("", "http://www.w3.org/2000/svg")
    geometries = [
        node for node in root.iter()
        if _svg_local_name(node.tag) in _SVG_SHAPES and not _is_svg_canvas_background(node, root)
    ]
    for index, node in enumerate(geometries):
        palette = resolve_visual_color(fallback_index=index)
        fill = _svg_paint(node, "fill")
        stroke = _svg_paint(node, "stroke")
        tag = _svg_local_name(node.tag)
        if tag in {"line", "polyline"} or fill in {"none", "transparent"}:
            _set_svg_paint(node, "stroke", palette["stroke"])
            if fill in {"none", "transparent"}:
                _set_svg_paint(node, "fill", "none")
        else:
            _set_svg_paint(node, "fill", palette["fill"])
            _set_svg_paint(node, "stroke", palette["stroke"])
            if fill in {"", "white", "#fff", "#ffffff", "transparent"}:
                node.attrib.setdefault("fill-opacity", "0.42")
        if not fill and tag in {"line", "polyline"} and not stroke:
            _set_svg_paint(node, "stroke", palette["stroke"])

    return ET.tostring(root, encoding="unicode")


def shade_fraction_bars_from_labels(
    svg: str,
    math_context: str,
) -> tuple[str, list[dict[str, int | str]]]:
    """Fill labeled fraction-bar cells from their stated numerator/denominator.

    This is a semantic correction for an SVG that already contains separate,
    equal-sized rectangle cells and matching fraction labels. It does not add
    geometry or choose a diagram type. If the SVG cannot be mapped
    unambiguously, it is returned unchanged.
    """
    source = str(svg or "").strip()
    context = str(math_context or "")
    if not source or not context:
        return source, []

    fraction_matches = []
    seen_fractions = set()
    for match in re.finditer(r"(?<!\d)(\d{1,2})\s*/\s*(\d{1,2})(?!\d)", context):
        numerator, denominator = int(match.group(1)), int(match.group(2))
        key = (numerator, denominator)
        if (
            denominator < 2
            or denominator > 20
            or numerator < 0
            or numerator > denominator
            or key in seen_fractions
        ):
            continue
        seen_fractions.add(key)
        fraction_matches.append((numerator, denominator, f"{numerator}/{denominator}"))
    if len(fraction_matches) < 2:
        return source, []

    try:
        root = ET.fromstring(source)
    except Exception:
        return source, []

    labels: dict[str, list[tuple[float, float]]] = {}
    for node in root.iter():
        if _svg_local_name(node.tag) != "text":
            continue
        value = "".join(node.itertext()).strip()
        match = re.fullmatch(r"(\d{1,2})\s*/\s*(\d{1,2})", value)
        if not match:
            continue
        label = f"{int(match.group(1))}/{int(match.group(2))}"
        try:
            x = float(node.attrib.get("x", "0"))
            y = float(node.attrib.get("y", "0"))
        except (TypeError, ValueError):
            continue
        labels.setdefault(label, []).append((x, y))

    if any(label not in labels for _, _, label in fraction_matches[:2]):
        return source, []

    # A candidate row is a horizontal run of denominator equal-sized cells.
    rows: dict[tuple[float, float], list[tuple[float, ET.Element]]] = {}
    for node in root.iter():
        if _svg_local_name(node.tag) != "rect" or _is_svg_canvas_background(node, root):
            continue
        try:
            x = float(node.attrib.get("x", "0"))
            y = float(node.attrib.get("y", "0"))
            width = float(str(node.attrib.get("width", "0")).replace("px", ""))
            height = float(str(node.attrib.get("height", "0")).replace("px", ""))
        except (TypeError, ValueError):
            continue
        if width < 8 or height < 12:
            continue
        rows.setdefault((round(y, 1), round(height, 1)), []).append((x, node))

    candidate_rows = []
    expected_denominators = {den for _, den, _ in fraction_matches[:2]}
    for (y, height), entries in rows.items():
        entries.sort(key=lambda item: item[0])
        widths = []
        for _, node in entries:
            try:
                widths.append(float(str(node.attrib.get("width", "0")).replace("px", "")))
            except (TypeError, ValueError):
                widths.append(0.0)
        if not widths or not all(width > 0 for width in widths):
            continue
        if len(entries) not in expected_denominators:
            continue
        if max(widths) - min(widths) > max(widths) * 0.04:
            continue
        if any(
            entries[index + 1][0] - (entries[index][0] + widths[index]) > max(widths) * 0.12
            for index in range(len(entries) - 1)
        ):
            continue
        candidate_rows.append({
            "y": y,
            "height": height,
            "entries": entries,
            "denominator": len(entries),
        })

    used_row_ids: set[int] = set()
    assignments = []
    for numerator, denominator, label in fraction_matches[:2]:
        label_x, label_y = labels[label][0]
        choices = []
        for row_index, row in enumerate(candidate_rows):
            if row_index in used_row_ids or row["denominator"] != denominator:
                continue
            cell_center_y = row["y"] + row["height"] / 2
            # The fraction label must sit beside its own row, not another bar.
            distance = abs(label_y - cell_center_y)
            if distance <= max(2 * row["height"], 72):
                row_left = row["entries"][0][0]
                try:
                    first_cell_width = float(
                        str(row["entries"][0][1].attrib.get("width", "0")).replace("px", "")
                    )
                except (TypeError, ValueError):
                    first_cell_width = 0.0
                if label_x <= row_left + first_cell_width:
                    choices.append((distance, row_index, row))
        if not choices:
            return source, []
        _, row_index, row = min(choices, key=lambda choice: choice[0])
        used_row_ids.add(row_index)
        assignments.append((numerator, denominator, label, row))

    if len(assignments) != 2:
        return source, []

    ET.register_namespace("", "http://www.w3.org/2000/svg")
    metadata = []
    for visual_row, (numerator, denominator, label, row) in enumerate(
        sorted(assignments, key=lambda item: item[3]["y"])
    ):
        palette = resolve_visual_color(fallback_index=visual_row)
        for index, (_, cell) in enumerate(row["entries"]):
            shaded = index < numerator
            _set_svg_paint(cell, "fill", palette["fill"] if shaded else "#FFFFFF")
            _set_svg_paint(cell, "stroke", palette["stroke"])
            cell.attrib["fill-opacity"] = "1"
            cell.attrib["data-fraction"] = label
            cell.attrib["data-part-index"] = str(index + 1)
            cell.attrib["data-shaded"] = "true" if shaded else "false"
        metadata.append({
            "fraction": label,
            "numerator": numerator,
            "denominator": denominator,
            "shaded_count": numerator,
        })

    return ET.tostring(root, encoding="unicode"), metadata
