from __future__ import annotations

"""Generic SVG quality gate: safety, consistency, clipping and clutter checks."""

import re
import xml.etree.ElementTree as ET
from dataclasses import dataclass, asdict
from typing import Any, Mapping


_NUM = re.compile(r"[-+]?\d+(?:\.\d+)?")
_FORBIDDEN_TAGS = {"script", "foreignObject", "iframe"}


@dataclass
class QualityResult:
    passed: bool
    violations: list[str]
    checks_run: list[str]
    metrics: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _local(tag: str) -> str:
    return str(tag).split("}")[-1]


def _parse(svg: str):
    try:
        return ET.fromstring(svg)
    except Exception:
        return None


def sanitize_svg(svg: str) -> str:
    text = str(svg or "").strip()
    text = re.sub(r"<script\b[^>]*>.*?</script>", "", text, flags=re.I | re.S)
    text = re.sub(r"<foreignObject\b[^>]*>.*?</foreignObject>", "", text, flags=re.I | re.S)
    text = re.sub(r"<iframe\b[^>]*>.*?</iframe>", "", text, flags=re.I | re.S)
    text = re.sub(r"\son\w+\s*=\s*(['\"]).*?\1", "", text, flags=re.I | re.S)
    text = re.sub(r"\s(?:href|xlink:href)\s*=\s*(['\"])\s*javascript:.*?\1", "", text, flags=re.I | re.S)
    return text


def _viewbox(root) -> tuple[float, float, float, float] | None:
    raw = str(root.attrib.get("viewBox") or "").strip()
    vals = [float(x) for x in _NUM.findall(raw)]
    if len(vals) != 4 or vals[2] <= 0 or vals[3] <= 0:
        return None
    return tuple(vals)  # type: ignore


def _text_nodes(root):
    result = []
    for el in root.iter():
        if _local(el.tag) != "text":
            continue
        text = "".join(el.itertext()).strip()
        def f(name, default=None):
            try:
                return float(el.attrib.get(name))
            except Exception:
                return default
        result.append({
            "text": text,
            "x": f("x"),
            "y": f("y"),
            "font_size": f("font-size", 16.0) or 16.0,
        })
    return result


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
    for n in text_nodes:
        nums += _NUM.findall(n["text"])
    return nums


def _allowed_numbers(contract: Mapping[str, Any]) -> set[str]:
    rep = contract.get("representation") if isinstance(contract.get("representation"), Mapping) else {}
    params = rep.get("parameters") if isinstance(rep.get("parameters"), Mapping) else {}
    allowed = set()
    for scalar in _flatten_scalars(params):
        for n in _NUM.findall(str(scalar)):
            allowed.add(n)
    qg = contract.get("quality_gate") if isinstance(contract.get("quality_gate"), Mapping) else {}
    for scalar in qg.get("allowed_extra_numeric_text") or []:
        for n in _NUM.findall(str(scalar)):
            allowed.add(n)
    return allowed


def _bbox(node):
    if node["x"] is None or node["y"] is None:
        return None
    fs = max(float(node["font_size"] or 16), 8)
    width = max(len(node["text"]), 1) * fs * 0.56
    height = fs * 1.15
    # Approximate center anchor; conservative enough to catch severe overlap.
    return (
        node["x"] - width/2,
        node["y"] - height,
        node["x"] + width/2,
        node["y"] + height*0.2,
    )


def _overlap(a, b) -> bool:
    if not a or not b:
        return False
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return False
    inter = (x1-x0)*(y1-y0)
    area_a = max((a[2]-a[0])*(a[3]-a[1]), 1)
    area_b = max((b[2]-b[0])*(b[3]-b[1]), 1)
    return inter / min(area_a, area_b) > 0.35


def evaluate_visual_quality(svg: str, contract: Mapping[str, Any]) -> QualityResult:
    qg = contract.get("quality_gate") if isinstance(contract.get("quality_gate"), Mapping) else {}
    if not bool(qg.get("enabled", True)):
        return QualityResult(True, [], [], {})

    checks = list(qg.get("checks") or [])
    violations: list[str] = []
    metrics: dict[str, Any] = {}

    root = _parse(str(svg or ""))
    if root is None:
        return QualityResult(False, ["invalid_svg_xml"], checks, {})

    tags = {_local(el.tag) for el in root.iter()}
    texts = _text_nodes(root)
    metrics["text_nodes"] = len(texts)

    if "safe_svg" in checks:
        if tags & _FORBIDDEN_TAGS:
            violations.append("unsafe_svg_element")
        for el in root.iter():
            for k, v in el.attrib.items():
                if k.lower().startswith("on"):
                    violations.append("unsafe_event_attribute")
                if "javascript:" in str(v).lower():
                    violations.append("unsafe_javascript_reference")

    vb = _viewbox(root)
    if "valid_viewbox" in checks and vb is None:
        violations.append("missing_or_invalid_viewbox")

    if "label_length" in checks:
        max_nodes = int(qg.get("max_text_nodes") or 28)
        max_chars = int(qg.get("max_label_chars") or 64)
        if len(texts) > max_nodes:
            violations.append(f"too_many_text_nodes:{len(texts)}>{max_nodes}")
        for node in texts:
            if len(node["text"]) > max_chars:
                violations.append(f"label_too_long:{node['text'][:24]}")

    if "text_bounds" in checks and vb:
        minx, miny, w, h = vb
        maxx, maxy = minx+w, miny+h
        for node in texts:
            if node["x"] is None or node["y"] is None:
                continue
            if not (minx <= node["x"] <= maxx and miny <= node["y"] <= maxy):
                violations.append(f"text_out_of_bounds:{node['text'][:24]}")

    if "text_overlap" in checks:
        boxes = [(_bbox(n), n["text"]) for n in texts if n["text"]]
        for i in range(len(boxes)):
            for j in range(i+1, len(boxes)):
                if _overlap(boxes[i][0], boxes[j][0]):
                    violations.append(f"text_overlap:{boxes[i][1][:18]}|{boxes[j][1][:18]}")
                    if sum(v.startswith("text_overlap:") for v in violations) >= 5:
                        break
            if sum(v.startswith("text_overlap:") for v in violations) >= 5:
                break

    if "numeric_text_consistency" in checks and not bool(qg.get("allow_extra_numeric_text", False)):
        allowed = _allowed_numbers(contract)
        for n in _numeric_texts(texts):
            if n not in allowed:
                violations.append(f"unexpected_numeric_label:{n}")

    if "required_text" in checks or qg.get("required_text"):
        all_text = " ".join(n["text"] for n in texts).casefold()
        for required in qg.get("required_text") or []:
            if str(required).casefold() not in all_text:
                violations.append(f"missing_required_text:{required}")

    # Deduplicate while preserving order.
    seen = set()
    violations = [v for v in violations if not (v in seen or seen.add(v))]
    return QualityResult(not violations, violations, checks, metrics)


__all__ = ["QualityResult", "evaluate_visual_quality", "sanitize_svg"]
