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
- numeric text consistency
- required text presence

Important behavior:
- Text that is intentionally INSIDE a rectangle is allowed.
- Text that crosses a rectangle border is rejected.
- Text that collides with a line/path/polyline/polygon is rejected.
- Text outside a shape but too close to that shape can be rejected.
"""

import math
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
