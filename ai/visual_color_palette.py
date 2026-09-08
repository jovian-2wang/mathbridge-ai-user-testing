from __future__ import annotations

import re
from typing import Any


# Shared semantic palette for student-facing math visuals.
#
# Design goals:
# - labels such as "blue balls", "yellow paint", or "green cups" render with
#   the color named by the mathematics/story context;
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
