from __future__ import annotations

"""
MathBridge Visual Quality Gate V1.1

Generic SVG quality gate for all visual sources:
- task assets
- approved deterministic renderers
- constrained LLM renderers

This module checks presentation quality and mathematical text consistency.
It does NOT choose curriculum representations or instructional timing.

V1.1 layout protections include:
- safe SVG / valid viewBox
- text bounds
- text ↔ text overlap
- text crossing geometry borders / lines
- minimum text ↔ geometry gap
- safe canvas margins
- visual density / clutter
- geometry fully inside canvas
- minimum font size
- minimum text-to-text spacing
- text padding inside rectangles
- numeric text consistency
- required text presence

Important behavior:
- Text that is intentionally INSIDE a rectangle is allowed.
- Text that crosses a rectangle border is rejected.
- Text that collides with a line/path/polyline/polygon is rejected.
- Text outside a shape but too close to that shape can be rejected.
"""

import math
import hashlib
import json
import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, asdict
from typing import Any, Mapping


_NUM = re.compile(r"[-+]?\d+(?:\.\d+)?")
_FORBIDDEN_TAGS = {"script", "foreignObject", "iframe"}

# These are universal cleanliness checks.  They are visual-quality capabilities,
# not curriculum rules.  Contracts may tune thresholds through quality_gate.
_BASELINE_LAYOUT_CHECKS = {
    "safe_canvas_margin",
    "text_geometry_overlap",
    "minimum_text_shape_gap",
    "visual_density",
}

# Representation-specific mathematical checks are capability checks, not
# curriculum rules.  They validate the contract parameters and the rendered
# geometry for standard representations.  They can be disabled explicitly
# with quality_gate.disable_representation_semantics = true.
_REPRESENTATION_SEMANTIC_RENDERERS = {
    "fraction_bar",
    "fraction_comparison_scaffold",
    "ratio_table",
    "double_number_line",
    "named_count_model",
    "counted_objects",
    "tape_diagram",
    "fraction_number_line",
}


@dataclass
class QualityResult:
    passed: bool
    violations: list[str]
    checks_run: list[str]
    metrics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# ---------------------------------------------------------------------------
# XML / geometry helpers
# ---------------------------------------------------------------------------

def _local(tag: str) -> str:
    return str(tag).split("}")[-1]


def visual_layout_fingerprint(svg: str) -> str:
    """Hash SVG geometry while ignoring color, IDs, and text content.

    This catches a redraw that changes its labels or self-reported layout name
    while leaving the actual drawing unchanged. It is a structural comparison,
    not a vision model; unsupported drawing primitives are omitted safely.
    """
    try:
        root = ET.fromstring(str(svg or ""))
        if _local(root.tag).casefold() != "svg":
            return ""
    except Exception:
        return ""

    geometry_attributes = {
        "svg": {"viewbox"},
        "g": {"transform"},
        "rect": {"x", "y", "width", "height", "rx", "ry", "transform"},
        "circle": {"cx", "cy", "r", "transform"},
        "ellipse": {"cx", "cy", "rx", "ry", "transform"},
        "line": {"x1", "y1", "x2", "y2", "transform"},
        "polygon": {"points", "transform"},
        "polyline": {"points", "transform"},
        "path": {"d", "transform"},
        "text": {"x", "y", "dx", "dy", "text-anchor", "transform"},
        "tspan": {"x", "y", "dx", "dy", "text-anchor", "transform"},
    }
    drawable_tags = {
        "rect", "circle", "ellipse", "line", "polygon", "polyline", "path"
    }
    drawable_count = 0

    def normalize_value(value: str) -> str:
        value = " ".join(str(value or "").split())
        if not value:
            return ""
        token_pattern = re.compile(
            r"[A-Za-z]+|[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?|[^A-Za-z0-9\s]"
        )
        normalized = []
        for token in token_pattern.findall(value):
            if re.fullmatch(r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?", token):
                try:
                    number = round(float(token), 4)
                    token = f"{number:.4f}".rstrip("0").rstrip(".")
                except ValueError:
                    pass
            normalized.append(token)
        return "".join(normalized)

    def signature(node):
        nonlocal drawable_count
        tag = _local(node.tag).casefold()
        if tag not in geometry_attributes:
            return None
        if tag in drawable_tags:
            drawable_count += 1
        allowed = geometry_attributes[tag]
        attrs = tuple(sorted(
            (key.casefold(), normalize_value(value))
            for key, value in node.attrib.items()
            if key.casefold() in allowed
        ))
        children = [item for child in list(node) if (item := signature(child)) is not None]
        children.sort(key=repr)
        return tag, attrs, tuple(children)

    layout = signature(root)
    if drawable_count == 0 or layout is None:
        return ""
    payload = json.dumps(layout, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:24]


def _parse(svg: str):
    try:
        return ET.fromstring(svg)
    except Exception:
        return None


def sanitize_svg(svg: str) -> str:
    text = str(svg or "").strip()

    text = re.sub(
        r"<script\b[^>]*>.*?</script>",
        "",
        text,
        flags=re.I | re.S,
    )
    text = re.sub(
        r"<foreignObject\b[^>]*>.*?</foreignObject>",
        "",
        text,
        flags=re.I | re.S,
    )
    text = re.sub(
        r"<iframe\b[^>]*>.*?</iframe>",
        "",
        text,
        flags=re.I | re.S,
    )
    text = re.sub(
        r"\son\w+\s*=\s*(['\"]).*?\1",
        "",
        text,
        flags=re.I | re.S,
    )
    text = re.sub(
        r"\s(?:href|xlink:href)\s*=\s*(['\"])\s*javascript:.*?\1",
        "",
        text,
        flags=re.I | re.S,
    )

    return text


def _float_attr(el, name: str, default=None):
    try:
        raw = el.attrib.get(name)
        if raw is None:
            return default
        return float(str(raw).replace("px", "").strip())
    except Exception:
        return default


def _viewbox(root) -> tuple[float, float, float, float] | None:
    raw = str(root.attrib.get("viewBox") or "").strip()
    vals = [float(x) for x in _NUM.findall(raw)]

    if len(vals) != 4:
        return None

    x, y, w, h = vals

    if w <= 0 or h <= 0:
        return None

    return x, y, w, h


def _text_anchor(el) -> str:
    return str(el.attrib.get("text-anchor") or "start").strip().lower()


def _text_nodes(root):
    result = []

    for el in root.iter():
        if _local(el.tag) != "text":
            continue

        text = "".join(el.itertext()).strip()
        x = _float_attr(el, "x")
        y = _float_attr(el, "y")
        font_size = _float_attr(el, "font-size", 16.0) or 16.0

        result.append({
            "text": text,
            "x": x,
            "y": y,
            "font_size": font_size,
            "anchor": _text_anchor(el),
        })

    return result


def _text_bbox(node):
    """Approximate the rendered text box.

    This intentionally errs slightly on the conservative side so severe
    clipping / collision is caught without needing a browser layout engine.
    """
    if node["x"] is None or node["y"] is None:
        return None

    fs = max(float(node["font_size"] or 16), 8.0)
    text = str(node["text"] or "")
    width = max(len(text), 1) * fs * 0.56
    height = fs * 1.12

    anchor = str(node.get("anchor") or "start").lower()

    if anchor == "middle":
        left = node["x"] - width / 2
        right = node["x"] + width / 2
    elif anchor == "end":
        left = node["x"] - width
        right = node["x"]
    else:
        left = node["x"]
        right = node["x"] + width

    top = node["y"] - height
    bottom = node["y"] + fs * 0.18

    return left, top, right, bottom


def _bbox_intersection(a, b):
    if not a or not b:
        return None

    x0 = max(a[0], b[0])
    y0 = max(a[1], b[1])
    x1 = min(a[2], b[2])
    y1 = min(a[3], b[3])

    if x1 <= x0 or y1 <= y0:
        return None

    return x0, y0, x1, y1


def _bbox_area(box) -> float:
    if not box:
        return 0.0
    return max(box[2] - box[0], 0.0) * max(box[3] - box[1], 0.0)


def _overlap_ratio(a, b) -> float:
    inter = _bbox_intersection(a, b)
    if not inter:
        return 0.0

    denom = min(max(_bbox_area(a), 1.0), max(_bbox_area(b), 1.0))
    return _bbox_area(inter) / denom


def _contains(outer, inner, *, inset: float = 0.0) -> bool:
    if not outer or not inner:
        return False

    return (
        inner[0] >= outer[0] + inset
        and inner[1] >= outer[1] + inset
        and inner[2] <= outer[2] - inset
        and inner[3] <= outer[3] - inset
    )


def _bbox_distance(a, b) -> float:
    """Shortest axis-aligned distance between two boxes.

    0 means overlap.
    """
    if not a or not b:
        return math.inf

    dx = max(a[0] - b[2], b[0] - a[2], 0.0)
    dy = max(a[1] - b[3], b[1] - a[3], 0.0)

    return math.hypot(dx, dy)


def _x_overlap(a, b) -> bool:
    return bool(a and b and min(a[2], b[2]) > max(a[0], b[0]))


def _geometry_nodes(root):
    """Extract approximate geometry boxes.

    Rectangles are treated specially because text inside them is often
    intentional.  Lines / paths / polygons are treated as collision geometry.
    """
    items = []

    for el in root.iter():
        tag = _local(el.tag)

        if tag == "rect":
            x = _float_attr(el, "x", 0.0) or 0.0
            y = _float_attr(el, "y", 0.0) or 0.0
            w = _float_attr(el, "width")
            h = _float_attr(el, "height")

            if w is None or h is None or w <= 0 or h <= 0:
                continue

            items.append({
                "tag": "rect",
                "bbox": (x, y, x + w, y + h),
            })

        elif tag == "circle":
            cx = _float_attr(el, "cx")
            cy = _float_attr(el, "cy")
            radius = _float_attr(el, "r")

            if None in {cx, cy, radius} or radius < 0:
                continue

            stroke = _float_attr(el, "stroke-width", 2.0) or 2.0
            pad = max(stroke / 2, 1.5)
            items.append({
                "tag": "circle",
                "bbox": (
                    cx - radius - pad,
                    cy - radius - pad,
                    cx + radius + pad,
                    cy + radius + pad,
                ),
            })

        elif tag == "ellipse":
            cx = _float_attr(el, "cx")
            cy = _float_attr(el, "cy")
            rx = _float_attr(el, "rx")
            ry = _float_attr(el, "ry")

            if None in {cx, cy, rx, ry} or rx < 0 or ry < 0:
                continue

            stroke = _float_attr(el, "stroke-width", 2.0) or 2.0
            pad = max(stroke / 2, 1.5)
            items.append({
                "tag": "ellipse",
                "bbox": (
                    cx - rx - pad,
                    cy - ry - pad,
                    cx + rx + pad,
                    cy + ry + pad,
                ),
            })

        elif tag == "line":
            x1 = _float_attr(el, "x1")
            y1 = _float_attr(el, "y1")
            x2 = _float_attr(el, "x2")
            y2 = _float_attr(el, "y2")

            if None in {x1, y1, x2, y2}:
                continue

            stroke = _float_attr(el, "stroke-width", 2.0) or 2.0
            pad = max(stroke / 2, 1.5)

            items.append({
                "tag": "line",
                "bbox": (
                    min(x1, x2) - pad,
                    min(y1, y2) - pad,
                    max(x1, x2) + pad,
                    max(y1, y2) + pad,
                ),
            })

        elif tag in {"polyline", "polygon"}:
            points = [
                float(v)
                for v in _NUM.findall(str(el.attrib.get("points") or ""))
            ]

            if len(points) < 4:
                continue

            xs = points[0::2]
            ys = points[1::2]
            stroke = _float_attr(el, "stroke-width", 2.0) or 2.0
            pad = max(stroke / 2, 1.5)

            items.append({
                "tag": tag,
                "bbox": (
                    min(xs) - pad,
                    min(ys) - pad,
                    max(xs) + pad,
                    max(ys) + pad,
                ),
            })

        elif tag == "path":
            # Full SVG path geometry requires a renderer.  For quality gating,
            # use numeric coordinates as a conservative approximate envelope.
            nums = [
                float(v)
                for v in _NUM.findall(str(el.attrib.get("d") or ""))
            ]

            if len(nums) < 4:
                continue

            xs = nums[0::2]
            ys = nums[1::2]

            if not xs or not ys:
                continue

            stroke = _float_attr(el, "stroke-width", 2.0) or 2.0
            pad = max(stroke / 2, 2.0)

            items.append({
                "tag": "path",
                "bbox": (
                    min(xs) - pad,
                    min(ys) - pad,
                    max(xs) + pad,
                    max(ys) + pad,
                ),
            })

    return items



def _bbox_inside(outer, inner, *, tolerance: float = 0.0) -> bool:
    if not outer or not inner:
        return False
    return (
        inner[0] >= outer[0] - tolerance
        and inner[1] >= outer[1] - tolerance
        and inner[2] <= outer[2] + tolerance
        and inner[3] <= outer[3] + tolerance
    )


def _orthogonal_gap(a, b) -> tuple[float, float]:
    """Return horizontal and vertical gaps between two boxes.

    A zero gap on an axis means the boxes overlap on that axis.
    """
    if not a or not b:
        return math.inf, math.inf

    hgap = max(a[0] - b[2], b[0] - a[2], 0.0)
    vgap = max(a[1] - b[3], b[1] - a[3], 0.0)
    return hgap, vgap


# ---------------------------------------------------------------------------
# Math/text consistency helpers
# ---------------------------------------------------------------------------

def _flatten_scalars(value: Any):
    if isinstance(value, Mapping):
        for v in value.values():
            yield from _flatten_scalars(v)

    elif isinstance(value, list):
        for v in value:
            yield from _flatten_scalars(v)

    elif isinstance(value, (str, int, float)):
        yield value


def _numeric_texts(text_nodes):
    nums = []

    for node in text_nodes:
        nums.extend(_NUM.findall(str(node["text"] or "")))

    return nums


def _allowed_numbers(contract: Mapping[str, Any]) -> set[str]:
    rep = (
        contract.get("representation")
        if isinstance(contract.get("representation"), Mapping)
        else {}
    )
    params = (
        rep.get("parameters")
        if isinstance(rep.get("parameters"), Mapping)
        else {}
    )

    allowed = set()

    for scalar in _flatten_scalars(params):
        for number in _NUM.findall(str(scalar)):
            allowed.add(number)

    qg = (
        contract.get("quality_gate")
        if isinstance(contract.get("quality_gate"), Mapping)
        else {}
    )

    for scalar in qg.get("allowed_extra_numeric_text") or []:
        for number in _NUM.findall(str(scalar)):
            allowed.add(number)

    return allowed


# ---------------------------------------------------------------------------
# Representation-specific mathematical quality helpers
# ---------------------------------------------------------------------------

def _representation_name(contract: Mapping[str, Any]) -> str:
    rep = (
        contract.get("representation")
        if isinstance(contract.get("representation"), Mapping)
        else {}
    )
    return str(rep.get("renderer") or "").strip()


def _representation_params(contract: Mapping[str, Any]) -> Mapping[str, Any]:
    rep = (
        contract.get("representation")
        if isinstance(contract.get("representation"), Mapping)
        else {}
    )
    params = rep.get("parameters")
    return params if isinstance(params, Mapping) else {}


def _as_number(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    try:
        text = str(value).strip()
        if not text:
            return None
        return float(text)
    except Exception:
        return None


def _as_int(value: Any) -> int | None:
    number = _as_number(value)
    if number is None or not math.isfinite(number):
        return None
    rounded = round(number)
    if abs(number - rounded) > 1e-9:
        return None
    return int(rounded)


def _close(a: float, b: float, *, tol: float = 1e-6) -> bool:
    return abs(float(a) - float(b)) <= tol * max(1.0, abs(float(a)), abs(float(b)))


def _non_background_rects(root):
    result = []
    vb = _viewbox(root)
    for el in root.iter():
        if _local(el.tag) != "rect":
            continue
        x = _float_attr(el, "x", 0.0) or 0.0
        y = _float_attr(el, "y", 0.0) or 0.0
        w = _float_attr(el, "width")
        h = _float_attr(el, "height")
        if w is None or h is None or w <= 0 or h <= 0:
            continue
        if vb:
            minx, miny, vbw, vbh = vb
            if _close(x, minx) and _close(y, miny) and _close(w, vbw) and _close(h, vbh):
                continue
        result.append({
            "element": el,
            "x": x,
            "y": y,
            "width": w,
            "height": h,
            "fill": str(el.attrib.get("fill") or "").strip().casefold(),
            "stroke": str(el.attrib.get("stroke") or "").strip().casefold(),
        })
    return result


def _group_rects_by_y(rects, *, tolerance: float = 1.0):
    groups: list[list[dict[str, Any]]] = []
    for rect in sorted(rects, key=lambda r: (r["y"], r["x"])):
        placed = False
        for group in groups:
            if abs(group[0]["y"] - rect["y"]) <= tolerance:
                group.append(rect)
                placed = True
                break
        if not placed:
            groups.append([rect])
    for group in groups:
        group.sort(key=lambda r: r["x"])
    return groups


def _normalize_fraction_bars(params: Mapping[str, Any]) -> list[dict[str, Any]]:
    result: list[dict[str, Any]] = []
    raw = params.get("bars")
    items = raw if isinstance(raw, list) else [params]

    for item in items:
        if not isinstance(item, Mapping):
            continue
        numerator = _as_int(item.get("numerator"))
        denominator = _as_int(item.get("denominator"))
        if numerator is None or denominator is None:
            continue
        result.append({
            "numerator": numerator,
            "denominator": denominator,
            "label": str(item.get("label") or f"{numerator}/{denominator}").strip(),
        })
    return result


def _fraction_bar_checks(root, contract, violations, metrics):
    params = _representation_params(contract)
    bars = _normalize_fraction_bars(params)
    metrics["fraction_bar_count"] = len(bars)

    if not bars:
        violations.append("fraction_bar_missing_fraction_parameters")
        return

    for index, bar in enumerate(bars, start=1):
        num = bar["numerator"]
        den = bar["denominator"]
        if den <= 0:
            violations.append(f"fraction_bar_invalid_denominator:bar{index}:{den}")
        if num < 0:
            violations.append(f"fraction_bar_invalid_numerator:bar{index}:{num}")
        if den > 0 and num > den:
            violations.append(f"fraction_bar_numerator_exceeds_denominator:bar{index}:{num}>{den}")

    # Deterministic renderer geometry verification.
    rect_rows = _group_rects_by_y(_non_background_rects(root))
    # Keep rows that look like partition rows: 2+ equal-height adjacent rects.
    partition_rows = [row for row in rect_rows if len(row) >= 2]
    metrics["fraction_partition_rows"] = len(partition_rows)

    if len(partition_rows) < len(bars):
        violations.append(
            f"fraction_bar_partition_rows_missing:{len(partition_rows)}<{len(bars)}"
        )
        return

    whole_widths = []
    text_values = {str(node["text"] or "").replace(" ", "") for node in _text_nodes(root)}

    for index, (bar, row) in enumerate(zip(bars, partition_rows), start=1):
        den = bar["denominator"]
        num = bar["numerator"]

        if den > 0 and len(row) != den:
            violations.append(
                f"fraction_bar_partition_count_mismatch:bar{index}:{len(row)}!={den}"
            )

        widths = [float(rect["width"]) for rect in row]
        if widths and any(not _close(widths[0], width) for width in widths[1:]):
            violations.append(f"fraction_bar_unequal_partition_widths:bar{index}")

        whole_width = sum(widths)
        whole_widths.append(whole_width)

        # Renderer shades selected pieces and leaves the rest white/transparent.
        shaded = 0
        for rect in row:
            fill = rect["fill"]
            if fill not in {"", "none", "transparent", "#fff", "#ffffff", "white"}:
                shaded += 1
        if shaded != num:
            violations.append(
                f"fraction_bar_shaded_count_mismatch:bar{index}:{shaded}!={num}"
            )

        displayed_label = str(bar["label"] or f"{num}/{den}").replace(" ", "")
        mathematical_label = f"{num}/{den}"

        # The rendered label must be present.  If the supplied label itself is
        # a numeric fraction, it must describe the same numerator/denominator.
        if displayed_label and displayed_label not in text_values:
            violations.append(
                f"fraction_bar_missing_label:bar{index}:{displayed_label}"
            )

        fraction_match = re.fullmatch(r"([-+]?\d+)\s*/\s*([-+]?\d+)", displayed_label)
        if fraction_match:
            label_num = int(fraction_match.group(1))
            label_den = int(fraction_match.group(2))
            if label_num != num or label_den != den:
                violations.append(
                    f"fraction_bar_label_mismatch:bar{index}:{displayed_label}!={mathematical_label}"
                )

    if len(whole_widths) >= 2:
        first = whole_widths[0]
        if any(not _close(first, width) for width in whole_widths[1:]):
            violations.append("fraction_bar_inconsistent_whole_widths")


def _fraction_comparison_scaffold_checks(root, contract, violations, metrics):
    params = _representation_params(contract)
    raw = params.get("expressions")
    if not isinstance(raw, list):
        raw = params.get("fractions")
    expressions = []
    if isinstance(raw, list):
        for item in raw[:2]:
            if isinstance(item, Mapping):
                label = str(
                    item.get("label")
                    or f"{item.get('numerator')}/{item.get('denominator')}"
                )
            else:
                label = str(item or "")
            match = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", label)
            if not match or int(match.group(2)) <= 0:
                violations.append("fraction_comparison_scaffold_invalid_expression")
                return
            expressions.append(f"{int(match.group(1))}/{int(match.group(2))}")

    metrics["fraction_comparison_expression_count"] = len(expressions)
    if len(expressions) != 2:
        violations.append("fraction_comparison_scaffold_requires_two_expressions")
        return

    a, b = map(int, expressions[0].split("/"))
    c, d = map(int, expressions[1].split("/"))

    nodes = list(root.iter())
    scaffold = next(
        (
            node for node in nodes
            if _local(node.tag) == "g"
            and node.attrib.get("data-representation") == "fraction_comparison_scaffold"
        ),
        None,
    )
    if scaffold is None:
        violations.append("fraction_comparison_scaffold_group_missing")
        return

    if (
        scaffold.attrib.get("data-expression-a") != expressions[0]
        or scaffold.attrib.get("data-expression-b") != expressions[1]
    ):
        violations.append("fraction_comparison_scaffold_expression_metadata_mismatch")

    rows = {
        node.attrib.get("data-comparison-row", ""): node
        for node in nodes
        if _local(node.tag) == "g"
        and node.attrib.get("data-comparison-row") in {"left", "right"}
    }
    metrics["fraction_comparison_row_count"] = len(rows)
    if len(rows) != 2:
        violations.append("fraction_comparison_scaffold_requires_two_rows")

    expected_row_data = {
        "left": (expressions[0], f"{a} × {d} ="),
        "right": (expressions[1], f"{c} × {b} ="),
    }
    row_backgrounds = [
        node for node in nodes
        if _local(node.tag) == "rect"
        and node.attrib.get("data-row-background") == "true"
    ]
    metrics["fraction_comparison_colored_rows"] = len(row_backgrounds)
    if len(row_backgrounds) != 2:
        violations.append("fraction_comparison_scaffold_requires_two_row_backgrounds")
    else:
        try:
            row_y = [float(node.attrib.get("y", "nan")) for node in row_backgrounds]
        except (TypeError, ValueError):
            row_y = []
        if len(row_y) != 2 or abs(row_y[0] - row_y[1]) < 32:
            violations.append("fraction_comparison_scaffold_rows_not_separate")
        fills = [str(node.attrib.get("fill") or "").casefold() for node in row_backgrounds]
        strokes = [str(node.attrib.get("stroke") or "").casefold() for node in row_backgrounds]
        if (
            len(set(fills)) != 2
            or len(set(strokes)) != 2
            or any(fill in {"", "#fff", "#ffffff", "white"} for fill in fills)
        ):
            violations.append("fraction_comparison_scaffold_rows_not_color_coded")

    text_values = {"".join(node.itertext()).strip() for node in nodes if _local(node.tag) == "text"}
    for expression in expressions:
        if expression not in text_values:
            violations.append(f"fraction_comparison_scaffold_label_missing:{expression}")

    expected_products = {f"{a} × {d} =", f"{c} × {b} ="}
    if not expected_products.issubset(text_values):
        violations.append("fraction_comparison_scaffold_cross_products_mismatch")

    for row_id, (expected_expression, expected_product) in expected_row_data.items():
        row = rows.get(row_id)
        if row is None:
            continue
        row_text = {
            "".join(node.itertext()).strip()
            for node in row.iter()
            if _local(node.tag) == "text"
        }
        if expected_expression not in row_text or expected_product not in row_text:
            violations.append(f"fraction_comparison_scaffold_row_mapping_mismatch:{row_id}")

    slots = [node for node in nodes if node.attrib.get("data-answer-slot") in {"left", "right"}]
    metrics["fraction_comparison_blank_answer_slots"] = len(slots)
    if len(slots) != 2 or any("".join(node.itertext()).strip() for node in slots):
        violations.append("fraction_comparison_scaffold_answer_slots_not_blank")

    # The SVG must not contain computed products or the final ordering. Check
    # text nodes semantically rather than relying on the renderer's metadata.
    left_result, right_result = a * d, c * b
    normalized_texts = [" ".join(value.split()).casefold() for value in text_values]
    computed_values = {str(left_result), str(right_result)}
    if any(value in computed_values for value in normalized_texts):
        violations.append("fraction_comparison_scaffold_answer_product_visible")

    relation_words = r"(?:>|<|=|greater\s+than|less\s+than|larger\s+than|smaller\s+than)"
    fraction_relation = re.compile(
        rf"(?<![\w/]){re.escape(expressions[0])}\s*{relation_words}\s*{re.escape(expressions[1])}(?![\w/])",
        re.IGNORECASE,
    )
    product_relation = re.compile(
        rf"(?<!\d){left_result}\s*{relation_words}\s*{right_result}(?!\d)",
        re.IGNORECASE,
    )
    if any(
        fraction_relation.search(value) or product_relation.search(value)
        for value in normalized_texts
    ):
        violations.append("fraction_comparison_scaffold_answer_order_visible")


def _paired_numeric_values(params: Mapping[str, Any]):
    top = params.get("top_values")
    bottom = params.get("bottom_values")
    if not isinstance(top, list) or not isinstance(bottom, list):
        return [], []
    return list(top), list(bottom)


def _proportional_pairs_consistent(top, bottom) -> bool | None:
    pairs = []
    for a, b in zip(top, bottom):
        x = _as_number(a)
        y = _as_number(b)
        if x is None or y is None:
            continue
        pairs.append((x, y))

    if len(pairs) < 2:
        return None

    reference = None
    for x, y in pairs:
        if _close(x, 0.0) and _close(y, 0.0):
            continue
        if _close(x, 0.0) or _close(y, 0.0):
            return False
        reference = (x, y)
        break

    if reference is None:
        return True

    rx, ry = reference
    return all(_close(x * ry, y * rx) for x, y in pairs if not (_close(x, 0.0) and _close(y, 0.0)))


def _ratio_table_checks(root, contract, violations, metrics):
    params = _representation_params(contract)
    top, bottom = _paired_numeric_values(params)

    if not top and not bottom:
        violations.append("ratio_table_missing_paired_values")
        return

    if len(top) != len(bottom):
        violations.append(f"ratio_table_pair_length_mismatch:{len(top)}!={len(bottom)}")

    pair_count = min(len(top), len(bottom))
    metrics["ratio_table_pair_count"] = pair_count

    consistency = _proportional_pairs_consistent(top, bottom)
    qg = contract.get("quality_gate") if isinstance(contract.get("quality_gate"), Mapping) else {}
    if consistency is False and not bool(qg.get("allow_nonproportional_pairs", False)):
        violations.append("ratio_table_nonproportional_complete_pairs")
    metrics["ratio_table_proportional_consistency_checked"] = consistency is not None

    # Current deterministic renderer emits 2 cells per pair.
    rects = [
        rect for rect in _non_background_rects(root)
        if rect["stroke"] not in {"", "none", "transparent"}
    ]
    if pair_count and len(rects) < pair_count * 2:
        violations.append(
            f"ratio_table_cell_count_too_small:{len(rects)}<{pair_count * 2}"
        )

    texts = {str(node["text"] or "").strip() for node in _text_nodes(root)}
    for label_key in ("top_label", "bottom_label"):
        label = str(params.get(label_key) or "").strip()
        if label and label not in texts:
            violations.append(f"ratio_table_missing_label:{label_key}:{label}")


def _validate_double_number_line_block(params, violations, metrics, prefix="double_number_line"):
    top, bottom = _paired_numeric_values(params)
    if not top and not bottom:
        violations.append(f"{prefix}_missing_paired_values")
        return
    if len(top) != len(bottom):
        violations.append(f"{prefix}_pair_length_mismatch:{len(top)}!={len(bottom)}")
    metrics[f"{prefix}_pair_count"] = min(len(top), len(bottom))

    consistency = _proportional_pairs_consistent(top, bottom)
    if consistency is False:
        violations.append(f"{prefix}_nonproportional_complete_pairs")

    # Values on each line should progress monotonically if numeric.
    for name, values in (("top", top), ("bottom", bottom)):
        nums = [_as_number(value) for value in values]
        nums = [value for value in nums if value is not None]
        if len(nums) >= 2:
            increasing = all(b >= a for a, b in zip(nums, nums[1:]))
            decreasing = all(b <= a for a, b in zip(nums, nums[1:]))
            if not (increasing or decreasing):
                violations.append(f"{prefix}_{name}_values_not_monotonic")


def _double_number_line_checks(root, contract, violations, metrics):
    params = _representation_params(contract)
    series = params.get("series")
    if isinstance(series, list) and series:
        usable = [item for item in series if isinstance(item, Mapping)]
        if len(usable) < 1:
            violations.append("double_number_line_invalid_series")
            return
        for index, item in enumerate(usable, start=1):
            _validate_double_number_line_block(
                item,
                violations,
                metrics,
                prefix=f"double_number_line_series{index}",
            )
    else:
        _validate_double_number_line_block(params, violations, metrics)

    # Deterministic renderer should contain at least two long horizontal lines.
    lines = []
    for el in root.iter():
        if _local(el.tag) != "line":
            continue
        x1 = _float_attr(el, "x1")
        x2 = _float_attr(el, "x2")
        y1 = _float_attr(el, "y1")
        y2 = _float_attr(el, "y2")
        if None in {x1, x2, y1, y2}:
            continue
        if abs(y1 - y2) <= 1.0 and abs(x2 - x1) >= 100:
            lines.append(el)
    if len(lines) < 2:
        violations.append(f"double_number_line_missing_parallel_scales:{len(lines)}<2")


def _normalize_count_groups(params: Mapping[str, Any]) -> list[dict[str, Any]]:
    groups: list[dict[str, Any]] = []

    def add(label: Any, count: Any):
        n = _as_int(count)
        if n is None:
            return
        groups.append({"label": str(label or "Quantity").strip(), "count": n})

    for key in ("groups", "items", "quantities", "categories", "series"):
        value = params.get(key)
        if not isinstance(value, list):
            continue
        for index, item in enumerate(value):
            if not isinstance(item, Mapping):
                continue
            label = item.get("label") or item.get("name") or item.get("title") or item.get("category") or f"Quantity {index + 1}"
            count = item.get("count")
            if count is None:
                count = item.get("value")
            if count is None:
                count = item.get("quantity")
            if count is None:
                count = item.get("parts")
            add(label, count)
        if groups:
            return groups

    labels = params.get("labels") or params.get("names")
    values = params.get("values") or params.get("counts")
    if isinstance(labels, list) and isinstance(values, list):
        for label, count in zip(labels, values):
            add(label, count)
        if groups:
            return groups

    for lk, vk in (
        ("left_label", "left_value"),
        ("right_label", "right_value"),
        ("first_label", "first_value"),
        ("second_label", "second_value"),
        ("top_label", "top_value"),
        ("bottom_label", "bottom_value"),
    ):
        if lk in params and vk in params:
            add(params.get(lk), params.get(vk))

    return groups


def _counted_objects_checks(root, contract, violations, metrics):
    params = _representation_params(contract)
    groups = _normalize_count_groups(params)
    metrics["counted_object_groups"] = len(groups)

    if not groups:
        violations.append("counted_objects_missing_groups")
        return

    for index, group in enumerate(groups, start=1):
        if group["count"] < 0:
            violations.append(f"counted_objects_negative_count:group{index}:{group['count']}")

    expected_total = sum(max(group["count"], 0) for group in groups)
    polygons = sum(1 for el in root.iter() if _local(el.tag) == "polygon")
    circles = sum(1 for el in root.iter() if _local(el.tag) == "circle")
    ellipses = sum(1 for el in root.iter() if _local(el.tag) == "ellipse")
    rendered_objects = polygons + circles + ellipses
    metrics["counted_objects_expected_total"] = expected_total
    metrics["counted_objects_rendered_total"] = rendered_objects

    if rendered_objects != expected_total:
        violations.append(
            f"counted_objects_count_mismatch:{rendered_objects}!={expected_total}"
        )

    texts = {str(node["text"] or "").strip() for node in _text_nodes(root)}
    for group in groups:
        label = group["label"]
        if label and label not in texts:
            violations.append(f"counted_objects_missing_group_label:{label}")


def _tape_bars(params: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    bars = params.get("bars")
    if isinstance(bars, list):
        return [bar for bar in bars if isinstance(bar, Mapping)]
    quantities = params.get("quantities")
    if isinstance(quantities, list):
        return [bar for bar in quantities if isinstance(bar, Mapping)]
    return []


def _tape_diagram_checks(root, contract, violations, metrics):
    """Generic capability skeleton for the future deterministic tape renderer.

    It validates structured segment semantics without knowing any curriculum
    item, skill, grade, color, or object name.
    """
    params = _representation_params(contract)
    bars = _tape_bars(params)
    metrics["tape_diagram_bar_count"] = len(bars)

    if not bars:
        violations.append("tape_diagram_missing_bars")
        return

    expected_segments = 0
    for bar_index, bar in enumerate(bars, start=1):
        segments = bar.get("segments")
        if not isinstance(segments, list) or not segments:
            # A scalar quantity is acceptable as one segment.
            value = _as_number(bar.get("value"))
            if value is None:
                violations.append(f"tape_diagram_missing_segments:bar{bar_index}")
                continue
            if value < 0:
                violations.append(f"tape_diagram_negative_value:bar{bar_index}:{value}")
            expected_segments += 1
            continue

        expected_segments += len(segments)
        for segment_index, segment in enumerate(segments, start=1):
            if isinstance(segment, Mapping):
                value = segment.get("value")
                if value is not None:
                    number = _as_number(value)
                    if number is None or number < 0:
                        violations.append(
                            f"tape_diagram_invalid_segment_value:bar{bar_index}:segment{segment_index}:{value}"
                        )
            elif _as_number(segment) is None:
                violations.append(
                    f"tape_diagram_invalid_segment:bar{bar_index}:segment{segment_index}"
                )

    metrics["tape_diagram_expected_segments"] = expected_segments

    # Once a deterministic renderer exists, its visible segments will normally
    # be rectangles.  If rectangles are present now, ensure there are enough.
    rects = _non_background_rects(root)
    if rects and expected_segments and len(rects) < expected_segments:
        violations.append(
            f"tape_diagram_segment_count_too_small:{len(rects)}<{expected_segments}"
        )


def _fraction_number_line_checks(root, contract, violations, metrics):
    params = _representation_params(contract)

    start = _as_number(params.get("start", 0))
    end = _as_number(params.get("end", 1))
    partition_count = _as_int(params.get("partition_count"))

    if start is None or end is None or end <= start:
        violations.append("fraction_number_line_invalid_interval")
        return

    if partition_count is None or partition_count <= 0:
        violations.append("fraction_number_line_invalid_partition_count")
        return

    metrics["fraction_number_line_partition_count"] = partition_count

    # Main number line = longest horizontal line.
    horizontal = []
    vertical = []
    for el in root.iter():
        if _local(el.tag) != "line":
            continue
        x1 = _float_attr(el, "x1")
        y1 = _float_attr(el, "y1")
        x2 = _float_attr(el, "x2")
        y2 = _float_attr(el, "y2")
        if None in {x1, y1, x2, y2}:
            continue

        if abs(y1 - y2) <= 1.0:
            horizontal.append((abs(x2 - x1), min(x1, x2), max(x1, x2), y1))

        if abs(x1 - x2) <= 1.0:
            vertical.append((x1, min(y1, y2), max(y1, y2)))

    if not horizontal:
        violations.append("fraction_number_line_missing_main_line")
        return

    _, left, right, line_y = max(horizontal, key=lambda item: item[0])
    line_width = right - left
    metrics["fraction_number_line_line_width"] = line_width

    # Short vertical lines that cross the main line are ticks.
    ticks = []
    for x, y0, y1 in vertical:
        if y0 <= line_y <= y1 and (y1 - y0) <= 40:
            if left - 1.0 <= x <= right + 1.0:
                ticks.append(x)

    ticks = sorted(set(round(x, 4) for x in ticks))

    expected_tick_count = partition_count + 1
    metrics["fraction_number_line_tick_count"] = len(ticks)

    if len(ticks) != expected_tick_count:
        violations.append(
            f"fraction_number_line_tick_count_mismatch:{len(ticks)}!={expected_tick_count}"
        )

    if len(ticks) >= 2:
        spacings = [b - a for a, b in zip(ticks, ticks[1:])]
        metrics["fraction_number_line_tick_spacings"] = spacings

        if spacings and any(
            not _close(spacings[0], spacing, tol=0.75)
            for spacing in spacings[1:]
        ):
            violations.append("fraction_number_line_nonuniform_tick_spacing")

        expected_spacing = line_width / partition_count
        if spacings and any(
            not _close(expected_spacing, spacing, tol=0.75)
            for spacing in spacings
        ):
            violations.append("fraction_number_line_tick_scale_mismatch")

    raw_targets = params.get("targets")
    targets = (
        [item for item in raw_targets if isinstance(item, Mapping)]
        if isinstance(raw_targets, list)
        else []
    )
    metrics["fraction_number_line_target_count"] = len(targets)

    circles = []
    for el in root.iter():
        if _local(el.tag) != "circle":
            continue
        cx = _float_attr(el, "cx")
        cy = _float_attr(el, "cy")
        r = _float_attr(el, "r")
        if None in {cx, cy, r}:
            continue
        if abs(cy - line_y) <= 3.0 and left - 1.0 <= cx <= right + 1.0:
            circles.append((cx, cy, r))

    if len(circles) < len(targets):
        violations.append(
            f"fraction_number_line_target_marker_count_too_small:{len(circles)}<{len(targets)}"
        )

    text_values = {
        str(node["text"] or "").replace(" ", "")
        for node in _text_nodes(root)
    }
    circle_xs = [cx for cx, _, _ in circles]

    for index, target in enumerate(targets, start=1):
        value = _as_number(target.get("value"))

        if value is None:
            violations.append(
                f"fraction_number_line_invalid_target_value:target{index}"
            )
            continue

        if value < start or value > end:
            violations.append(
                f"fraction_number_line_target_out_of_range:target{index}:{value}"
            )
            continue

        expected_x = left + ((value - start) / (end - start)) * line_width

        if circle_xs and not any(
            _close(expected_x, x, tol=1.0)
            for x in circle_xs
        ):
            violations.append(
                f"fraction_number_line_target_position_mismatch:target{index}"
            )

        label = str(target.get("label") or "").strip()
        if label:
            normalized = label.replace(" ", "")

            if normalized not in text_values:
                violations.append(
                    f"fraction_number_line_missing_target_label:target{index}:{normalized}"
                )

            fraction_match = re.fullmatch(
                r"([-+]?\d+)\s*/\s*([-+]?\d+)",
                normalized,
            )
            if fraction_match:
                label_num = int(fraction_match.group(1))
                label_den = int(fraction_match.group(2))

                if label_den == 0:
                    violations.append(
                        f"fraction_number_line_zero_denominator_label:target{index}"
                    )
                else:
                    label_value = label_num / label_den
                    if not _close(label_value, value):
                        violations.append(
                            f"fraction_number_line_label_value_mismatch:target{index}:{label}!={value}"
                        )

    # Equivalent numeric target values must resolve to the same coordinate.
    grouped: list[tuple[float, list[float]]] = []

    for target in targets:
        value = _as_number(target.get("value"))
        if value is None:
            continue

        expected_x = left + ((value - start) / (end - start)) * line_width
        placed = False

        for existing_value, xs in grouped:
            if _close(existing_value, value):
                xs.append(expected_x)
                placed = True
                break

        if not placed:
            grouped.append((value, [expected_x]))

    for value, xs in grouped:
        if len(xs) >= 2 and any(
            not _close(xs[0], x, tol=1.0)
            for x in xs[1:]
        ):
            violations.append(
                f"fraction_number_line_equivalent_targets_misaligned:{value}"
            )


def _run_representation_semantics(root, contract, violations, metrics):
    renderer = _representation_name(contract)
    if renderer == "fraction_comparison_scaffold":
        _fraction_comparison_scaffold_checks(root, contract, violations, metrics)
    elif renderer == "fraction_bar":
        _fraction_bar_checks(root, contract, violations, metrics)
    elif renderer == "ratio_table":
        _ratio_table_checks(root, contract, violations, metrics)
    elif renderer == "double_number_line":
        _double_number_line_checks(root, contract, violations, metrics)
    elif renderer in {"named_count_model", "counted_objects"}:
        _counted_objects_checks(root, contract, violations, metrics)
    elif renderer == "tape_diagram":
        _tape_diagram_checks(root, contract, violations, metrics)
    elif renderer == "fraction_number_line":
        _fraction_number_line_checks(root, contract, violations, metrics)


# ---------------------------------------------------------------------------
# Public quality evaluation
# ---------------------------------------------------------------------------

def evaluate_visual_quality(
    svg: str,
    contract: Mapping[str, Any],
) -> QualityResult:
    qg = (
        contract.get("quality_gate")
        if isinstance(contract.get("quality_gate"), Mapping)
        else {}
    )

    if not bool(qg.get("enabled", True)):
        return QualityResult(
            passed=True,
            violations=[],
            checks_run=[],
            metrics={},
        )

    configured_checks = set(qg.get("checks") or [])

    # Universal cleanliness baseline.  A contract may tune thresholds, but
    # structured visuals should never bypass these basic presentation checks.
    disabled_checks = set(qg.get("disabled_checks") or [])
    checks = (
        configured_checks
        | (_BASELINE_LAYOUT_CHECKS - disabled_checks)
    )

    renderer_name = _representation_name(contract)
    if (
        renderer_name in _REPRESENTATION_SEMANTIC_RENDERERS
        and not bool(qg.get("disable_representation_semantics", False))
    ):
        checks.add("representation_semantics")

    violations: list[str] = []
    metrics: dict[str, Any] = {}

    root = _parse(str(svg or ""))

    if root is None:
        return QualityResult(
            passed=False,
            violations=["invalid_svg_xml"],
            checks_run=sorted(checks),
            metrics={},
        )

    tags = {_local(el.tag) for el in root.iter()}
    texts = _text_nodes(root)
    geometries = _geometry_nodes(root)

    metrics["text_nodes"] = len(texts)
    metrics["geometry_nodes"] = len(geometries)

    # -----------------------------
    # SVG safety
    # -----------------------------
    if "safe_svg" in checks:
        if tags & _FORBIDDEN_TAGS:
            violations.append("unsafe_svg_element")

        for el in root.iter():
            for key, value in el.attrib.items():
                if key.lower().startswith("on"):
                    violations.append("unsafe_event_attribute")

                if "javascript:" in str(value).lower():
                    violations.append("unsafe_javascript_reference")

    # -----------------------------
    # ViewBox
    # -----------------------------
    vb = _viewbox(root)

    if "valid_viewbox" in checks and vb is None:
        violations.append("missing_or_invalid_viewbox")

    # -----------------------------
    # Label count / length
    # -----------------------------
    if "label_length" in checks:
        max_nodes = int(qg.get("max_text_nodes") or 28)
        max_chars = int(qg.get("max_label_chars") or 64)

        if len(texts) > max_nodes:
            violations.append(
                f"too_many_text_nodes:{len(texts)}>{max_nodes}"
            )

        for node in texts:
            if len(str(node["text"] or "")) > max_chars:
                violations.append(
                    f"label_too_long:{str(node['text'])[:24]}"
                )

    # -----------------------------
    # Text bounds
    # -----------------------------
    if "text_bounds" in checks and vb:
        minx, miny, w, h = vb
        maxx, maxy = minx + w, miny + h

        for node in texts:
            box = _text_bbox(node)

            if not box:
                continue

            if (
                box[0] < minx
                or box[1] < miny
                or box[2] > maxx
                or box[3] > maxy
            ):
                violations.append(
                    f"text_out_of_bounds:{str(node['text'])[:24]}"
                )

    # -----------------------------
    # Safe canvas margin
    # -----------------------------
    if "safe_canvas_margin" in checks and vb:
        safe_margin = float(qg.get("safe_margin") or 10.0)

        minx, miny, w, h = vb
        safe_box = (
            minx + safe_margin,
            miny + safe_margin,
            minx + w - safe_margin,
            miny + h - safe_margin,
        )

        for node in texts:
            box = _text_bbox(node)

            if not box:
                continue

            if not _contains(safe_box, box):
                violations.append(
                    f"text_inside_unsafe_margin:{str(node['text'])[:24]}"
                )

    # -----------------------------
    # Geometry bounds
    # -----------------------------
    if "geometry_bounds" in checks and vb:
        minx, miny, w, h = vb
        canvas_box = (minx, miny, minx + w, miny + h)
        tolerance = float(qg.get("geometry_bounds_tolerance") or 1.0)

        for geometry in geometries:
            gbox = geometry.get("bbox")
            if not _bbox_inside(canvas_box, gbox, tolerance=tolerance):
                violations.append(
                    f"geometry_out_of_bounds:{geometry.get('tag', 'shape')}"
                )

    # -----------------------------
    # Minimum font size
    # -----------------------------
    if "minimum_font_size" in checks:
        min_font_size = float(qg.get("min_font_size") or 13.0)

        for node in texts:
            fs = float(node.get("font_size") or 16.0)
            if fs < min_font_size:
                violations.append(
                    f"font_too_small:{str(node.get('text') or '')[:24]}:{fs:.1f}px"
                )

    # -----------------------------
    # Minimum text ↔ text spacing
    # -----------------------------
    if "minimum_text_text_gap" in checks:
        min_text_gap = float(qg.get("min_text_text_gap") or 6.0)

        boxes = [
            (_text_bbox(node), str(node.get("text") or ""))
            for node in texts
            if str(node.get("text") or "").strip()
        ]

        crowded = 0
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                a, ta = boxes[i]
                b, tb = boxes[j]
                if not a or not b:
                    continue

                # Actual overlap is handled separately by text_overlap.
                if _bbox_intersection(a, b):
                    continue

                hgap, vgap = _orthogonal_gap(a, b)

                # Vertically stacked labels with overlapping x-ranges.
                vertical_crowding = (
                    _x_overlap(a, b)
                    and 0.0 < vgap < min_text_gap
                )

                # Horizontally adjacent labels with overlapping y-ranges.
                y_overlap = min(a[3], b[3]) > max(a[1], b[1])
                horizontal_crowding = (
                    y_overlap
                    and 0.0 < hgap < min_text_gap
                )

                if vertical_crowding or horizontal_crowding:
                    violations.append(
                        f"text_too_crowded:{ta[:18]}|{tb[:18]}"
                    )
                    crowded += 1

                    if crowded >= 8:
                        break
            if crowded >= 8:
                break

    # -----------------------------
    # Text inside rectangle padding
    # -----------------------------
    if "text_inside_shape_padding" in checks:
        min_inner_padding = float(
            qg.get("min_inner_text_padding") or 8.0
        )
        max_inner_text_chars = int(
            qg.get("max_inner_text_chars") or 24
        )

        rects = [
            item for item in geometries
            if item.get("tag") == "rect"
            # A full-canvas background is not a labeled mathematical shape.
            # Keep the same background distinction used by _non_background_rects.
            and not (
                vb
                and all(_close(a, b) for a, b in zip(
                    item.get("bbox") or (),
                    (vb[0], vb[1], vb[0] + vb[2], vb[1] + vb[3]),
                ))
            )
        ]

        for node in texts:
            text_value = str(node.get("text") or "").strip()
            tbox = _text_bbox(node)
            if not text_value or not tbox:
                continue

            for rect in rects:
                rbox = rect.get("bbox")
                if not _contains(rbox, tbox, inset=0.0):
                    continue

                if len(text_value) > max_inner_text_chars:
                    violations.append(
                        f"text_inside_shape_too_long:{text_value[:24]}"
                    )

                if not _contains(
                    rbox,
                    tbox,
                    inset=min_inner_padding,
                ):
                    violations.append(
                        f"text_inside_shape_too_tight:{text_value[:24]}"
                    )
                break

    # -----------------------------
    # Text ↔ text overlap
    # -----------------------------
    if "text_overlap" in checks:
        threshold = float(
            qg.get("text_overlap_ratio_threshold")
            or 0.28
        )

        boxes = [
            (_text_bbox(node), str(node["text"] or ""))
            for node in texts
            if str(node["text"] or "")
        ]

        overlap_count = 0

        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                if _overlap_ratio(
                    boxes[i][0],
                    boxes[j][0],
                ) >= threshold:
                    violations.append(
                        "text_overlap:"
                        f"{boxes[i][1][:18]}|"
                        f"{boxes[j][1][:18]}"
                    )
                    overlap_count += 1

                    if overlap_count >= 6:
                        break

            if overlap_count >= 6:
                break

    # -----------------------------
    # Text ↔ geometry collision
    # -----------------------------
    if "text_geometry_overlap" in checks:
        rect_inner_padding = float(
            qg.get("rect_inner_text_padding")
            or 3.0
        )

        for node in texts:
            text = str(node["text"] or "")
            tbox = _text_bbox(node)

            if not tbox or not text:
                continue

            for geometry in geometries:
                gbox = geometry["bbox"]
                tag = geometry["tag"]

                if not _bbox_intersection(tbox, gbox):
                    continue

                if tag == "rect":
                    # Text completely inside a filled/table rectangle is a normal
                    # design pattern.  Only crossing the rectangle boundary is dirty.
                    if _contains(
                        gbox,
                        tbox,
                        inset=rect_inner_padding,
                    ):
                        continue

                    # A rectangle fully inside a large text bbox is unusual but
                    # not necessarily a label collision; only reject meaningful
                    # intersection.
                    if _overlap_ratio(tbox, gbox) >= 0.10:
                        violations.append(
                            f"text_crosses_rect_border:{text[:24]}"
                        )

                else:
                    # Lines, paths and arrows should not run through labels.
                    if _overlap_ratio(tbox, gbox) >= 0.05:
                        violations.append(
                            f"text_over_geometry:{tag}:{text[:24]}"
                        )

    # -----------------------------
    # Minimum text ↔ shape gap
    # -----------------------------
    if "minimum_text_shape_gap" in checks:
        min_gap = float(
            qg.get("min_text_shape_gap")
            or 7.0
        )

        for node in texts:
            text = str(node["text"] or "")
            tbox = _text_bbox(node)

            if not tbox or not text:
                continue

            for geometry in geometries:
                gbox = geometry["bbox"]
                tag = geometry["tag"]

                # Text intentionally inside a rectangle is allowed.
                if (
                    tag == "rect"
                    and _contains(
                        gbox,
                        tbox,
                        inset=2.0,
                    )
                ):
                    continue

                distance = _bbox_distance(tbox, gbox)

                if (
                    0.0 < distance < min_gap
                    and _x_overlap(tbox, gbox)
                ):
                    violations.append(
                        f"text_too_close_to_{tag}:"
                        f"{text[:24]}:{distance:.1f}px"
                    )

    # -----------------------------
    # Visual density / clutter
    # -----------------------------
    if "visual_density" in checks:
        max_geometry_nodes = int(
            qg.get("max_geometry_nodes")
            or 42
        )
        max_density_score = float(
            qg.get("max_density_score")
            or 64.0
        )

        if len(geometries) > max_geometry_nodes:
            violations.append(
                "too_many_geometry_nodes:"
                f"{len(geometries)}>{max_geometry_nodes}"
            )

        # Geometry counts less than text because educational diagrams naturally
        # contain many cells/ticks.  The score catches generally overcrowded SVGs.
        density_score = (
            len(texts) * 1.7
            + len(geometries) * 0.65
        )

        metrics["density_score"] = round(
            density_score,
            2,
        )

        if density_score > max_density_score:
            violations.append(
                "visual_density_too_high:"
                f"{density_score:.1f}>{max_density_score:.1f}"
            )

    # -----------------------------
    # Numeric consistency
    # -----------------------------
    if (
        "numeric_text_consistency" in checks
        and not bool(
            qg.get(
                "allow_extra_numeric_text",
                False,
            )
        )
    ):
        allowed = _allowed_numbers(contract)

        for number in _numeric_texts(texts):
            if number not in allowed:
                violations.append(
                    f"unexpected_numeric_label:{number}"
                )

    # -----------------------------
    # Required text
    # -----------------------------
    if (
        "required_text" in checks
        or qg.get("required_text")
    ):
        all_text = " ".join(
            str(node["text"] or "")
            for node in texts
        ).casefold()

        for required in qg.get("required_text") or []:
            if str(required).casefold() not in all_text:
                violations.append(
                    f"missing_required_text:{required}"
                )

    # -----------------------------
    # Representation-specific mathematical semantics
    # -----------------------------
    if "representation_semantics" in checks:
        _run_representation_semantics(
            root,
            contract,
            violations,
            metrics,
        )

    # Deduplicate while preserving order.
    seen = set()
    deduped = []

    for violation in violations:
        if violation in seen:
            continue

        seen.add(violation)
        deduped.append(violation)

    return QualityResult(
        passed=not deduped,
        violations=deduped,
        checks_run=sorted(checks),
        metrics=metrics,
    )


__all__ = [
    "QualityResult",
    "evaluate_visual_quality",
    "sanitize_svg",
]
