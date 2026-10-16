import html
import os
import re
from typing import Any

from ai.visual_color_palette import (
    infer_semantic_color_name,
    resolve_visual_color,
)
from ai.visual_renderer_registry_v1_1 import render_registered

SVG_WIDTH = 720
SVG_HEIGHT = 360


def plan_deterministic_visual(
    problem_text: str = "",
    concept: str = "",
    hint_level: int = 0,
    contextualization_context: str = "",
    representation_hint: str = "",
    tutor_reply: str = "",
    visual_semantics: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """
    Reliable visual templates for high-confidence Grade 6 problem types.

    These templates intentionally avoid publishing the final answer. They may
    restate quantities already given in the problem, but the requested result
    stays unknown so the tutor can remain Socratic while the demo stays
    visually stable and low-latency.
    """
    if os.getenv("MATHBRIDGE_USE_DETERMINISTIC_VISUALS", "1") != "1":
        return _none("Deterministic visuals disabled by environment.")

    problem = str(problem_text or "").strip()
    concept_text = str(concept or "").strip()
    tutor_text = str(tutor_reply or "").strip()
    contextual_text = str(contextualization_context or "").strip()
    combined = " ".join(
        part
        for part in (problem, concept_text, tutor_text, contextual_text)
        if part
    ).lower()
    representation_hint = str(representation_hint or "").strip().casefold()

    if not problem:
        return _none("No problem text available for deterministic visual.")

    # Fraction comparison must win before a broad Tutor/context hint such as
    # "division" can route a comparison problem to the one-bar division model.
    if _looks_like_fraction_comparison(combined):
        visual = _fraction_comparison_visual(problem)
        if visual:
            return visual

    hinted_planners = {
        "division_reasoning": _division_reasoning_visual,
        "ratio_structure": _ratio_visual,
        "equivalent_ratio_scale": _equivalent_ratio_visual,
        "unit_rate": _unit_rate_visual,
        "coordinate_plane": _coordinate_visual,
        "geometry_schematic": _triangle_area_visual,
        "fraction_comparison": _fraction_comparison_visual,
        "fraction_operation": _fraction_division_visual,
    }
    hinted = hinted_planners.get(representation_hint)
    # Context and Tutor hints cannot establish a ratio for an unrelated problem.
    ratio_evidence = _looks_like_ratio(problem)
    if representation_hint in {"ratio_structure", "equivalent_ratio_scale"} and not ratio_evidence:
        hinted = None
    if hinted is not None:
        if representation_hint == "equivalent_ratio_scale":
            visual = _equivalent_ratio_visual(
                problem,
                semantic_context=tutor_text,
                visual_semantics=visual_semantics,
            )
        elif representation_hint == "ratio_structure":
            visual = _ratio_visual(
                problem,
                semantic_context=tutor_text,
                visual_semantics=visual_semantics,
            )
        else:
            visual = hinted(problem)
        if visual:
            visual["representation_hint_used"] = representation_hint
            return visual

    if _looks_like_fraction_addition(combined):
        visual = _fraction_addition_visual(problem)
        if visual:
            return visual

    if _looks_like_fraction_division(combined):
        visual = _fraction_division_visual(problem)
        if visual:
            return visual

    if _looks_like_unit_rate(combined):
        visual = _unit_rate_visual(problem)
        if visual:
            return visual

    if ratio_evidence and _looks_like_equivalent_ratio(combined):
        visual = _equivalent_ratio_visual(
            problem,
            semantic_context=" ".join(
                part for part in (tutor_text, concept_text) if part
            ),
        )
        if visual:
            return visual

    if ratio_evidence:
        visual = _ratio_visual(
            problem,
            semantic_context=tutor_text,
            visual_semantics=visual_semantics,
        )
        if visual:
            return visual

    if _looks_like_triangle_area(combined):
        visual = _triangle_area_visual(problem)
        if visual:
            return visual

    if _looks_like_coordinate_problem(combined):
        visual = _coordinate_visual(problem)
        if visual:
            return visual

    if _looks_like_division_reasoning(combined):
        visual = _division_reasoning_visual(problem)
        if visual:
            return visual

    return _none("No high-confidence deterministic template matched.")



def _ordered_semantic_colors(
    visual_semantics: dict[str, Any] | None,
) -> tuple[str, str] | None:
    """Read the Tutor's single semantic handoff without re-interpreting text."""
    if not isinstance(visual_semantics, dict):
        return None
    values = visual_semantics.get("ordered_colors")
    if not isinstance(values, list) or len(values) < 2:
        return None
    first = str(values[0] or "").strip()
    second = str(values[1] or "").strip()
    if not first or not second:
        return None
    return first, second



def _none(reason: str) -> dict[str, Any]:
    return {
        "needs_visual": False,
        "visual_type": "none",
        "visual_data": {},
        "reason": reason,
        "reveals_answer": False,
        "generated_by": "Deterministic Visual Templates",
    }


def _visual(svg: str, caption: str, reason: str, template: str) -> dict[str, Any]:
    return {
        "needs_visual": True,
        "visual_type": "llm_svg",
        "visual_data": {
            "svg": svg,
            "caption": caption,
        },
        "reason": reason,
        "reveals_answer": False,
        "generated_by": "Deterministic Visual Template",
        "template": template,
    }


def _escape(value: object) -> str:
    return html.escape(str(value or ""), quote=True)


def _num_text(value: str) -> str:
    text = str(value or "").strip()
    if re.fullmatch(r"\d+\.0", text):
        text = text[:-2]
    return text


def _numbers(text: str) -> list[str]:
    return re.findall(r"\d+\s*/\s*\d+|\d+(?:\.\d+)?", str(text or ""))


def _first_noun_after_number(text: str, number: str, fallback: str = "items") -> str:
    pattern = re.escape(str(number).strip()) + r"\s+([A-Za-z][A-Za-z-]{1,24})"
    match = re.search(pattern, text)
    if not match:
        return fallback
    word = match.group(1).strip().lower()
    if word in {"and", "or", "of", "per", "for", "cost", "costs", "total", "divided"}:
        return fallback
    return word



def _clean_label(label: str, fallback: str = "Quantity") -> str:
    text = str(label or "").strip()
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"^(the|a|an)\s+", "", text, flags=re.IGNORECASE)
    text = re.split(
        r"\b(?:is|are|was|were|equals?|compares?|compare|with|for every|to find|what|how|mean|means|meaning)\b",
        text,
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0].strip(" ,.;:?")
    text = re.sub(r"\b\d+(?:\.\d+)?\b", "", text).strip(" ,.;:?")

    if not text:
        text = fallback

    words = text.split()
    if len(words) > 4:
        text = " ".join(words[:4])

    if len(text) > 30:
        text = text[:27].rstrip() + "..."

    return text[:1].upper() + text[1:]



def _pluralize_simple_noun(noun: str, count: int) -> str:
    noun = str(noun or "").strip()
    if not noun:
        return noun
    if count == 1:
        return noun
    if noun.lower().endswith("s"):
        return noun
    return noun + "s"


def _ordered_colored_quantity_labels(
    text: str,
) -> tuple[str, str] | None:
    """Extract two color-named quantities in the order the learner states them.

    Handles compact child input such as:
      "5 blue, 3 red ball"
      "5 blue balls and 3 red balls"
      "2 yellow cups to 7 green cups"

    This is semantic parsing, not a fixed blue/red special case.
    """
    raw = str(text or "")

    # Keep labels short and stop each one at punctuation / conjunction / next count.
    pattern = re.compile(
        r"(?P<count>\d+)\s+"
        r"(?P<label>[A-Za-z][A-Za-z-]*(?:\s+[A-Za-z][A-Za-z-]*){0,3}?)"
        r"(?=\s*(?:,|;|/|\band\b|\bto\b|\bversus\b|\bvs\.?\b|\d+|$|\?))",
        flags=re.IGNORECASE,
    )

    found: list[tuple[int, str, str]] = []
    for match in pattern.finditer(raw):
        count = int(match.group("count"))
        label = " ".join(match.group("label").split()).strip(" ,.;:?")
        color_name = infer_semantic_color_name(label)
        if not color_name:
            continue
        found.append((count, label, color_name))
        if len(found) == 2:
            break

    if len(found) < 2:
        return None

    (count_a, label_a, color_a), (count_b, label_b, color_b) = found[:2]

    words_a = label_a.split()
    words_b = label_b.split()

    # If one child phrase names only the color ("5 blue") and the other gives
    # the object ("3 red ball"), carry the object noun across both rows.
    noun = ""
    if len(words_a) >= 2:
        noun = words_a[-1]
    elif len(words_b) >= 2:
        noun = words_b[-1]

    if len(words_a) == 1 and noun:
        label_a = f"{color_a} {_pluralize_simple_noun(noun, count_a)}"
    if len(words_b) == 1 and noun:
        label_b = f"{color_b} {_pluralize_simple_noun(noun, count_b)}"

    # Normalize capitalization while preserving the learner's semantic colors.
    return (
        _clean_label(label_a, f"{color_a} quantity"),
        _clean_label(label_b, f"{color_b} quantity"),
    )



def _extract_ratio_labels(text: str) -> tuple[str, str]:
    """Extract the two compared quantities without knowing their domain nouns."""
    raw = str(text or "")

    colored = _ordered_colored_quantity_labels(raw)
    if colored is not None:
        return colored

    patterns = [
        # "ratio of <quantity A> to <quantity B> ..."
        # Stop B at normal sentence/question words instead of memorizing nouns.
        r"\bratio\s+of\s+(?P<a>[A-Za-z][A-Za-z\s-]{0,40}?)\s+to\s+"
        r"(?P<b>[A-Za-z][A-Za-z\s-]{0,40}?)(?=\s*(?:mean|means|meaning|is|are|"
        r"=|equals?|compares?|compare|\?|\.|,|;|$))",

        # "<count> <quantity A> to/and <count> <quantity B>"
        r"(?P<a_count>\d+(?:\.\d+)?)\s+"
        r"(?P<a>[A-Za-z][A-Za-z\s-]{1,40}?)\s+(?:to|and|versus|vs\.?)\s+"
        r"(?P<b_count>\d+(?:\.\d+)?)\s+"
        r"(?P<b>[A-Za-z][A-Za-z\s-]{1,40}?)(?=\s*(?:\?|\.|,|;|$))",

        # "<count> <quantity A> for every <count> <quantity B>"
        r"(?P<a_count>\d+(?:\.\d+)?)\s+"
        r"(?P<a>[A-Za-z][A-Za-z\s-]{1,40}?)\s+for\s+every\s+"
        r"(?P<b_count>\d+(?:\.\d+)?)\s+"
        r"(?P<b>[A-Za-z][A-Za-z\s-]{1,40}?)(?=\s*(?:\?|\.|,|;|$))",
    ]

    for pattern in patterns:
        match = re.search(pattern, raw, flags=re.IGNORECASE)
        if not match:
            continue

        first = _clean_label(match.group("a"), "First quantity")
        second = _clean_label(match.group("b"), "Second quantity")
        if first.casefold() != second.casefold():
            return first, second

    if _ratio_request_mentions_total(raw):
        return "Selected part", "Total"

    return "First quantity", "Second quantity"


def _extract_problem_item_label(text: str, fallback: str = "items") -> str:
    """Find a likely quantity noun after a number without using a noun whitelist."""
    raw = str(text or "")
    stop_words = {
        "and", "or", "of", "per", "for", "to", "in", "on", "at",
        "cost", "costs", "total", "divided", "divide", "groups", "group",
    }

    for match in re.finditer(
        r"\b\d+(?:\.\d+)?\s+([A-Za-z][A-Za-z-]{1,30})\b",
        raw,
        flags=re.IGNORECASE,
    ):
        noun = match.group(1).strip()
        if noun.casefold() not in stop_words:
            return noun.casefold()

    return fallback

def _extract_direct_per_relationship(text: str) -> dict[str, Any] | None:
    """Parse an already-stated unit rate from its grammatical 'A per B' form.

    The left side is preserved as display text; the right side is normalized
    to one denominator unit. This does not assume money, distance, time, or
    any particular object name.
    """
    raw = str(text or "")

    match = re.search(
        r"(?<![A-Za-z0-9])"
        r"(?P<numerator>"
        r"(?:[$€£¥]\s*)?"
        r"\d+(?:\.\d+)?"
        r"(?:\s+[A-Za-z][A-Za-z-]{1,30})?"
        r")"
        r"\s+per\s+"
        r"(?:one\s+|1\s+)?"
        r"(?P<denominator>[A-Za-z][A-Za-z-]{1,30})\b",
        raw,
        flags=re.IGNORECASE,
    )
    if not match:
        return None

    numerator = re.sub(r"\s+", " ", match.group("numerator")).strip()
    denominator = _singular(match.group("denominator"))

    if not numerator or not denominator:
        return None

    return {
        "kind": "direct_per",
        "count": 1,
        "total": numerator,
        "item": denominator,
        "total_label": numerator,
        "parts_label": f"1 {denominator}",
        "box_unknown": numerator,
        "part_label": f"1 {denominator}",
        "question_label": f"{numerator} per {denominator}",
        "caption_unit": denominator,
        "numerator_display": numerator,
        "denominator_display": f"1 {denominator}",
    }


def _extract_unit_rate_parts(text: str) -> dict[str, Any] | None:
    clean = str(text or "")
    lowered = clean.lower()

    direct = _extract_direct_per_relationship(clean)
    if direct is not None:
        return direct

    # Cost-per-item: "5 notebooks cost $15" or "$15 for 5 notebooks".
    cost_patterns = [
        r"(?P<count>\d+(?:\.\d+)?)\s+(?P<item>[A-Za-z][A-Za-z-]{1,24})[^\n?.]{0,90}?\b(?:cost|costs|are|is|total(?:\s+cost)?(?:\s+is)?)\s*\$?(?P<total>\d+(?:\.\d+)?)",
        r"\$?(?P<total>\d+(?:\.\d+)?)\s+(?:for|on)\s+(?P<count>\d+(?:\.\d+)?)\s+(?P<item>[A-Za-z][A-Za-z-]{1,24})",
    ]

    for pattern in cost_patterns:
        match = re.search(pattern, clean, flags=re.IGNORECASE)
        if match:
            count = float(match.group("count"))
            total = _num_text(match.group("total"))
            item = (match.groupdict().get("item") or "items").lower()
            if count > 1:
                return {
                    "kind": "cost",
                    "count": int(count) if count.is_integer() else count,
                    "total": total,
                    "item": item,
                    "total_label": f"Total cost = ${total}",
                    "parts_label": f"Items = {_num_text(str(count))} {item}",
                    "box_unknown": "$ ?",
                    "part_label": f"1 {_singular(item)}",
                    "question_label": f"Cost per {_singular(item)} = ?",
                    "caption_unit": f"{item}",
                }

    # Distance/time or rate-per-time: "240 miles in 4 hours",
    # "96 points in 48 minutes", "120 kilometers for 2 hours".
    rate_patterns = [
        r"(?P<total>\d+(?:\.\d+)?)\s+(?P<total_unit>miles?|kilometers?|km|meters?|yards?|laps?|points?|pages?|words?)\b[^\n?.]{0,90}?\b(?:in|for|over|during)\s+(?P<count>\d+(?:\.\d+)?)\s+(?P<part_unit>hours?|hrs?|minutes?|mins?|seconds?|days?|games?|quarters?|weeks?)\b",
        r"(?:travels?|drives?|walks?|runs?|scores?|earns?|reads?)\s+(?P<total>\d+(?:\.\d+)?)\s+(?P<total_unit>miles?|kilometers?|km|meters?|yards?|laps?|points?|pages?|words?)\b[^\n?.]{0,90}?\b(?:in|for|over|during)\s+(?P<count>\d+(?:\.\d+)?)\s+(?P<part_unit>hours?|hrs?|minutes?|mins?|seconds?|days?|games?|quarters?|weeks?)\b",
    ]

    for pattern in rate_patterns:
        match = re.search(pattern, clean, flags=re.IGNORECASE)
        if match:
            count = float(match.group("count"))
            total = _num_text(match.group("total"))
            total_unit = _normalize_unit(match.group("total_unit"))
            part_unit = _normalize_unit(match.group("part_unit"))
            if count > 1:
                return {
                    "kind": "per_time",
                    "count": int(count) if count.is_integer() else count,
                    "total": total,
                    "item": part_unit,
                    "total_label": f"Total {total_unit} = {total} {total_unit}",
                    "parts_label": f"Total time/parts = {_num_text(str(count))} {part_unit}",
                    "box_unknown": f"? {total_unit}",
                    "part_label": f"1 {_singular(part_unit)}",
                    "question_label": f"{_capitalize_unit(total_unit)} per {_singular(part_unit)} = ?",
                    "caption_unit": total_unit,
                }


    # Duration first, outcome later: "game lasts 48 minutes and the team scores 96 points".
    reverse_rate_patterns = [
        r"(?P<count>\d+(?:\.\d+)?)\s+(?P<part_unit>hours?|hrs?|minutes?|mins?|seconds?|days?|games?|quarters?|weeks?)\b[^\n?.]{0,110}?\b(?:scores?|earns?|gets?|reads?|travels?|drives?|walks?|runs?)\s+(?P<total>\d+(?:\.\d+)?)\s+(?P<total_unit>miles?|kilometers?|km|meters?|yards?|laps?|points?|pages?|words?)\b",
    ]

    for pattern in reverse_rate_patterns:
        match = re.search(pattern, clean, flags=re.IGNORECASE)
        if match:
            count = float(match.group("count"))
            total = _num_text(match.group("total"))
            total_unit = _normalize_unit(match.group("total_unit"))
            part_unit = _normalize_unit(match.group("part_unit"))
            if count > 1:
                return {
                    "kind": "per_time",
                    "count": int(count) if count.is_integer() else count,
                    "total": total,
                    "item": part_unit,
                    "total_label": f"Total {total_unit} = {total} {total_unit}",
                    "parts_label": f"Total time/parts = {_num_text(str(count))} {part_unit}",
                    "box_unknown": f"? {total_unit}",
                    "part_label": f"1 {_singular(part_unit)}",
                    "question_label": f"{_capitalize_unit(total_unit)} per {_singular(part_unit)} = ?",
                    "caption_unit": total_unit,
                }

    # Conservative fallback for prompts that explicitly ask for unit rate but
    # use simple "A in B" phrasing not covered above.
    nums = _numbers(clean)
    if "unit rate" in lowered and len(nums) >= 2 and all("/" not in n for n in nums[:2]):
        total = _num_text(nums[0])
        count_value = float(nums[1])
        if count_value > 1:
            noun_total = _first_noun_after_number(clean, nums[0], "units")
            noun_part = _first_noun_after_number(clean, nums[1], "parts")
            return {
                "kind": "generic",
                "count": int(count_value) if count_value.is_integer() else count_value,
                "total": total,
                "item": noun_part,
                "total_label": f"Total = {total} {noun_total}",
                "parts_label": f"Equal parts = {_num_text(str(count_value))} {noun_part}",
                "box_unknown": "?",
                "part_label": f"1 {_singular(noun_part)}",
                "question_label": f"One-part value = ?",
                "caption_unit": noun_total,
            }

    return None


def _normalize_unit(unit: str) -> str:
    text = str(unit or "").strip().lower()
    aliases = {
        "hrs": "hours",
        "hr": "hour",
        "mins": "minutes",
        "min": "minute",
        "km": "kilometers",
    }
    return aliases.get(text, text)


def _capitalize_unit(unit: str) -> str:
    text = str(unit or "units").strip()
    return text[:1].upper() + text[1:]



def _looks_like_unit_rate(text: str) -> bool:
    return bool(
        _extract_direct_per_relationship(text) is not None
        or "unit rate" in text
        or "per item" in text
        or "per one" in text
        or "per hour" in text
        or "per minute" in text
        or "miles per" in text
        or "points per" in text
        or "cost per" in text
        or "price per" in text
        or "for each" in text
        or re.search(r"\b\d+\s+[a-z]+s?\s+cost", text)
        or re.search(r"\$\d+(?:\.\d+)?\s+for\s+\d+", text)
        or re.search(r"\b\d+(?:\.\d+)?\s+(?:miles?|kilometers?|km|meters?|points?|pages?)\b[^.?!]{0,90}\b(?:in|for|over)\s+\d+(?:\.\d+)?\s+(?:hours?|minutes?|games?|days?)\b", text)
        or re.search(r"\b\d+(?:\.\d+)?\s+(?:hours?|minutes?|games?|days?)\b[^.?!]{0,110}\b(?:scores?|earns?|gets?|reads?|travels?|drives?|walks?|runs?)\s+\d+(?:\.\d+)?\s+(?:miles?|kilometers?|km|meters?|points?|pages?)\b", text)
    )


def _unit_rate_visual(problem: str) -> dict[str, Any] | None:
    parts = _extract_unit_rate_parts(problem)
    if not parts:
        return None

    count = parts["count"]
    total = parts["total"]
    item = str(parts.get("item") or "parts")

    try:
        count_float = float(count)
    except (TypeError, ValueError):
        return None

    if parts.get("kind") == "direct_per" and count_float == 1:
        numerator_display = str(parts["numerator_display"])
        denominator_display = str(parts["denominator_display"])
        rate_display = str(parts["question_label"])

        svg = f"""<svg xmlns="http://www.w3.org/2000/svg"
  viewBox="0 0 {SVG_WIDTH} {SVG_HEIGHT}" width="{SVG_WIDTH}" height="{SVG_HEIGHT}"
  role="img" aria-label="Unit rate relationship">
  <rect width="720" height="360" fill="#ffffff" />

  <text x="360" y="48" text-anchor="middle"
        font-size="26" font-weight="700" fill="#1a202c">Unit Rate Meaning</text>
  <text x="360" y="82" text-anchor="middle"
        font-size="16" fill="#4a5568">“Per” connects an amount to one unit.</text>

  <rect x="110" y="124" width="205" height="108" rx="16"
        fill="#fffaf0" stroke="#dd6b20" stroke-width="2" />
  <text x="212" y="165" text-anchor="middle"
        font-size="17" font-weight="700" fill="#7b341e">Amount</text>
  <text x="212" y="205" text-anchor="middle"
        font-size="28" font-weight="800" fill="#c05621">{_escape(numerator_display)}</text>

  <text x="360" y="184" text-anchor="middle"
        font-size="32" font-weight="800" fill="#4a5568">↔</text>

  <rect x="405" y="124" width="205" height="108" rx="16"
        fill="#f0fff4" stroke="#2f855a" stroke-width="2" />
  <text x="508" y="165" text-anchor="middle"
        font-size="17" font-weight="700" fill="#22543d">One unit</text>
  <text x="508" y="205" text-anchor="middle"
        font-size="26" font-weight="800" fill="#276749">{_escape(denominator_display)}</text>

  <text x="360" y="282" text-anchor="middle"
        font-size="22" font-weight="800" fill="#2d3748">{_escape(rate_display)}</text>
  <text x="360" y="318" text-anchor="middle"
        font-size="15" fill="#4a5568">Read the relationship as “amount for one unit.”</text>
</svg>"""

        return _visual(
            svg=svg,
            caption=f"A unit-rate relationship showing {rate_display}.",
            reason=(
                "Deterministic unit-rate visual uses the parsed A-per-B relationship "
                "without assuming a particular object, unit, or context."
            ),
            template="direct_per_relationship",
        )

    if count_float <= 1:
        return None

    # Only draw individual boxes when the part count is reasonable. For large
    # denominators like 48 minutes, show a compact sample of equal parts.
    display_count = int(min(max(round(count_float), 2), 6))
    count_text = _num_text(str(count))

    diagram_w = 560
    gap = 10
    box_w = min(96, max(68, (diagram_w - (display_count - 1) * gap) / display_count))
    box_h = 66
    total_w = display_count * box_w + (display_count - 1) * gap
    start_x = (SVG_WIDTH - total_w) / 2
    y = 154

    boxes = []
    for index in range(display_count):
        x = start_x + index * (box_w + gap)
        boxes.append(
            f'<rect x="{x:.1f}" y="{y}" width="{box_w:.1f}" height="{box_h}" rx="10" fill="#e6fffa" stroke="#2c7a7b" stroke-width="2" />'
        )
        boxes.append(
            f'<text x="{x + box_w / 2:.1f}" y="{y + 28}" text-anchor="middle" font-size="17" font-weight="700" fill="#234e52">{_escape(parts["box_unknown"])}</text>'
        )
        boxes.append(
            f'<text x="{x + box_w / 2:.1f}" y="{y + 52}" text-anchor="middle" font-size="13" fill="#2c7a7b">{_escape(parts["part_label"])}</text>'
        )

    if count_float > display_count:
        boxes.append(
            f'<text x="{start_x + total_w + 25:.1f}" y="{y + 42}" text-anchor="middle" font-size="24" font-weight="700" fill="#2c7a7b">...</text>'
        )
        count_note = f"showing {display_count} of {count_text} equal parts"
    else:
        count_note = f"{count_text} equal parts"

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {SVG_WIDTH} {SVG_HEIGHT}" width="{SVG_WIDTH}" height="{SVG_HEIGHT}" role="img" aria-label="Unit rate tape diagram">
  <rect width="720" height="360" fill="#ffffff" />
  <text x="360" y="40" text-anchor="middle" font-size="24" font-weight="700" fill="#1a202c">Unit Rate Structure</text>
  <text x="360" y="72" text-anchor="middle" font-size="16" fill="#4a5568">Split the total into equal parts, then reason about one part.</text>

  <rect x="96" y="94" width="250" height="38" rx="10" fill="#f7fafc" stroke="#cbd5e0" />
  <rect x="374" y="94" width="250" height="38" rx="10" fill="#f7fafc" stroke="#cbd5e0" />
  <text x="221" y="119" text-anchor="middle" font-size="15" font-weight="700" fill="#2d3748">{_escape(parts["total_label"])}</text>
  <text x="499" y="119" text-anchor="middle" font-size="15" font-weight="700" fill="#2d3748">{_escape(parts["parts_label"])}</text>

  {''.join(boxes)}

  <line x1="{start_x:.1f}" y1="{y + box_h + 26}" x2="{start_x + total_w:.1f}" y2="{y + box_h + 26}" stroke="#2c7a7b" stroke-width="3" />
  <text x="{start_x + total_w / 2:.1f}" y="{y + box_h + 58}" text-anchor="middle" font-size="21" font-weight="700" fill="#dd6b20">{_escape(parts["question_label"])}</text>
  <text x="360" y="332" text-anchor="middle" font-size="13" fill="#718096">Template: {_escape(count_note)}. The visual shows structure without calculating the final answer.</text>
</svg>'''

    visual = _visual(
        svg=svg,
        caption=(
            f"A unit-rate tape diagram showing {count_text} equal parts and a total of {total}, prompting the student to reason about one part."
        ),
        reason="Deterministic unit-rate visual selected for a rate-per-one problem with non-overlapping labels.",
        template="unit_rate_tape_polished",
    )



def _singular(word: str) -> str:
    word = str(word or "item").strip().lower()
    if len(word) > 3 and word.endswith("ies"):
        return word[:-3] + "y"
    if len(word) > 3 and word.endswith("s"):
        return word[:-1]
    return word or "item"



def _looks_like_equivalent_ratio(text: str) -> bool:
    lowered = str(text or "").lower()
    if "equivalent ratio" in lowered or "scale factor" in lowered:
        return True
    if "same relationship" in lowered and _looks_like_ratio(lowered):
        return True
    if re.search(r"\bmultiply\s+both\b", lowered) and _looks_like_ratio(lowered):
        return True
    if re.search(r"\bdouble\b|\btriple\b", lowered) and _looks_like_ratio(lowered):
        return True
    return False


def _extract_scale_factor(text: str) -> int | None:
    lowered = str(text or "").lower()

    patterns = [
        r"scale factor\s*(?:is|=|of)?\s*(\d+)",
        r"multiply\s+both(?:\s+corresponding\s+quantities)?\s+by\s+(\d+)",
        r"times\s+(\d+)",
    ]
    for pattern in patterns:
        match = re.search(pattern, lowered, flags=re.IGNORECASE)
        if match:
            try:
                value = int(float(match.group(1)))
            except (TypeError, ValueError):
                continue
            if value > 1:
                return value

    word_map = {"double": 2, "triple": 3, "quadruple": 4}
    for word, value in word_map.items():
        if re.search(rf"\b{word}\b", lowered):
            return value
    return None



def _ratio_pairs(text: str) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    for a, b in re.findall(r"\b(\d+)\s*:\s*(\d+)\b", str(text or "")):
        pair = (int(a), int(b))
        if pair[0] > 0 and pair[1] > 0 and pair not in pairs:
            pairs.append(pair)
    return pairs


def _find_scaled_pair(
    pairs: list[tuple[int, int]],
    scale_factor: int,
) -> tuple[tuple[int, int], tuple[int, int]] | None:
    if scale_factor <= 1:
        return None
    pair_set = set(pairs)
    for base in pairs:
        target = (
            base[0] * scale_factor,
            base[1] * scale_factor,
        )
        if target in pair_set:
            return base, target
    return None


def _extract_equivalent_ratio_data(
    problem_text: str,
    *,
    semantic_context: str = "",
) -> dict[str, Any] | None:
    '''
    Prefer a coherent base/target pair from Tutor context over an isolated
    learner answer. This prevents a wrong answer such as 4:4 from becoming
    the diagram's source of truth.
    '''
    problem = str(problem_text or "").strip()
    semantic = str(semantic_context or "").strip()
    evidence = " ".join(part for part in (semantic, problem) if part)

    if not _looks_like_equivalent_ratio(evidence):
        return None

    scale_factor = _extract_scale_factor(evidence)
    if not scale_factor:
        return None

    semantic_pairs = _ratio_pairs(semantic)
    scaled_pair = _find_scaled_pair(semantic_pairs, scale_factor)

    target_is_explicit = False
    if scaled_pair:
        base_pair, target_pair = scaled_pair
        target_is_explicit = True
    else:
        base_pair = _extract_ratio(problem)
        if not base_pair:
            base_pair = _extract_ratio(semantic)
        if not base_pair:
            return None
        target_pair = (
            base_pair[0] * scale_factor,
            base_pair[1] * scale_factor,
        )

    label_source = " ".join(part for part in (semantic, problem) if part)
    label_a, label_b = _extract_ratio_labels(label_source)

    return {
        "label_a": _clean_label(label_a, "First quantity"),
        "label_b": _clean_label(label_b, "Second quantity"),
        "base_a": int(base_pair[0]),
        "base_b": int(base_pair[1]),
        "scale_factor": int(scale_factor),
        "target_a": int(target_pair[0]),
        "target_b": int(target_pair[1]),
        "target_is_explicit": bool(target_is_explicit),
    }


def _equivalent_ratio_visual(
    problem: str,
    *,
    semantic_context: str = "",
    visual_semantics: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    data = _extract_equivalent_ratio_data(
        problem,
        semantic_context=semantic_context,
    )
    if not data:
        return None

    label_a = data["label_a"]
    label_b = data["label_b"]
    base_a = data["base_a"]
    base_b = data["base_b"]
    scale_factor = data["scale_factor"]
    target_a = data["target_a"]
    target_b = data["target_b"]
    target_is_explicit = data["target_is_explicit"]

    semantic_colors = _ordered_semantic_colors(visual_semantics)
    if semantic_colors is not None:
        color_a = resolve_visual_color(semantic_colors[0], fallback_index=0)
        color_b = resolve_visual_color(semantic_colors[1], fallback_index=1)
    else:
        # No second semantic pass here. If the Tutor did not provide explicit
        # color semantics, use the stable palette fallback only.
        color_a = resolve_visual_color("", fallback_index=0)
        color_b = resolve_visual_color("", fallback_index=1)

    def dots(
        start_x: int,
        y: int,
        count: int,
        color: dict[str, str],
    ) -> str:
        shown = min(int(count), 10)
        parts = []
        for idx in range(shown):
            cx = start_x + idx * 24
            parts.append(
                f'<circle cx="{cx}" cy="{y}" r="8" '
                f'fill="{color["fill"]}" stroke="{color["stroke"]}" '
                f'stroke-width="1.5" />'
            )
        if count > shown:
            parts.append(
                f'<text x="{start_x + shown * 24 + 6}" y="{y + 5}" '
                f'font-size="17" fill="#2d3748">…</text>'
            )
        return "".join(parts)

    if target_is_explicit:
        right_ratio = f"{target_a} : {target_b}"
        right_a = dots(548, 148, target_a, color_a)
        right_b = dots(548, 207, target_b, color_b)
        right_note = "Both quantities use the same scale factor."
    else:
        # Do not reveal a newly computed ratio unless the Tutor already made
        # that target pair explicit in its student-facing response.
        right_ratio = "? : ?"
        right_a = (
            '<text x="595" y="154" text-anchor="middle" '
            'font-size="22" font-weight="700" fill="#718096">?</text>'
        )
        right_b = (
            '<text x="595" y="213" text-anchor="middle" '
            'font-size="22" font-weight="700" fill="#718096">?</text>'
        )
        right_note = "Apply the same factor to both quantities."

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg"
 viewBox="0 0 {SVG_WIDTH} {SVG_HEIGHT}"
 width="{SVG_WIDTH}" height="{SVG_HEIGHT}"
 role="img" aria-label="Equivalent ratio scale diagram">
  <rect width="{SVG_WIDTH}" height="{SVG_HEIGHT}" fill="#ffffff" />
  <text x="360" y="34" text-anchor="middle"
        font-size="25" font-weight="700" fill="#1a202c">
    Equivalent Ratio
  </text>
  <text x="360" y="62" text-anchor="middle"
        font-size="15" fill="#4a5568">
    Use the same scale factor for both quantities.
  </text>

  <rect x="30" y="86" width="275" height="205" rx="14"
        fill="#f7fafc" stroke="#cbd5e0" />
  <text x="168" y="116" text-anchor="middle"
        font-size="19" font-weight="700" fill="#2d3748">Starting ratio</text>
  <text x="62" y="153" font-size="14" font-weight="700"
        fill="#2d3748">{_escape(label_a)}</text>
  <text x="62" y="212" font-size="14" font-weight="700"
        fill="#2d3748">{_escape(label_b)}</text>
  {dots(168, 148, base_a, color_a)}
  {dots(168, 207, base_b, color_b)}
  <text x="168" y="263" text-anchor="middle"
        font-size="21" font-weight="700" fill="#2b6cb0">
    {base_a} : {base_b}
  </text>

  <circle cx="360" cy="188" r="43"
          fill="#ebf8ff" stroke="#90cdf4" stroke-width="2" />
  <text x="360" y="181" text-anchor="middle"
        font-size="16" font-weight="700" fill="#2c5282">same factor</text>
  <text x="360" y="207" text-anchor="middle"
        font-size="26" font-weight="700" fill="#2c5282">× {scale_factor}</text>

  <rect x="415" y="86" width="275" height="205" rx="14"
        fill="#f7fafc" stroke="#cbd5e0" />
  <text x="552" y="116" text-anchor="middle"
        font-size="19" font-weight="700" fill="#2d3748">Equivalent ratio</text>
  <text x="447" y="153" font-size="14" font-weight="700"
        fill="#2d3748">{_escape(label_a)}</text>
  <text x="447" y="212" font-size="14" font-weight="700"
        fill="#2d3748">{_escape(label_b)}</text>
  {right_a}
  {right_b}
  <text x="552" y="263" text-anchor="middle"
        font-size="21" font-weight="700" fill="#2b6cb0">
    {right_ratio}
  </text>

  <text x="360" y="326" text-anchor="middle"
        font-size="14" fill="#4a5568">{_escape(right_note)}</text>
</svg>'''

    return _visual(
        svg=svg,
        caption=(
            f"An equivalent-ratio model for {label_a.lower()} and "
            f"{label_b.lower()}, using the same scale factor on both quantities."
        ),
        reason=(
            "Deterministic equivalent-ratio visual selected from the Tutor's "
            "current instructional step and coherent scale evidence."
        ),
        template="equivalent_ratio_scale",
    )



def _looks_like_ratio(text: str) -> bool:
    """Require a mathematical relationship in the current problem itself."""
    lowered = str(text or "").lower()
    return bool(
        re.search(r"\b(?:ratios?|rates?)\b", lowered)
        or re.search(r"\b\d+(?:\.\d+)?\s*(?::|to)\s*\d+(?:\.\d+)?\b", lowered)
        or re.search(r"\bfor every\b", lowered)
        or _extract_direct_per_relationship(lowered) is not None
        or _extract_unit_rate_parts(lowered) is not None
        or re.search(
            r"\b\d+(?:\.\d+)?\s+[a-z][a-z-]*\s+for\s+[$€£¥]\s*\d+(?:\.\d+)?\b",
            lowered,
        )
    )



def _ratio_request_mentions_total(text: str) -> bool:
    lowered = str(text or "").lower()
    return bool(
        re.search(r"\bto\s+(?:the\s+)?total\b", lowered)
        or re.search(r"\bout\s+of\s+(?:the\s+)?(?:total|all)\b", lowered)
        or re.search(r"\bcompared\s+(?:with|to)\s+(?:the\s+)?total\b", lowered)
        or re.search(r"\bof\s+(?:the\s+)?total\b", lowered)
    )


def _extract_ratio_to_total(text: str) -> tuple[int, int] | None:
    """Return part:total for generic part-to-total ratio questions."""
    if not _ratio_request_mentions_total(text):
        return None

    nums = [n for n in _numbers(text) if "/" not in n]
    values = []
    for value in nums:
        try:
            number = int(float(value))
        except ValueError:
            continue
        if number > 0:
            values.append(number)

    if len(values) < 2:
        return None

    part = values[0]
    total = sum(values[:2])
    if total <= part:
        return None
    return part, total

def _extract_ratio(text: str) -> tuple[int, int] | None:
    if not _looks_like_ratio(text):
        return None

    match = re.search(r"\b(\d+)\s*:\s*(\d+)\b", text)
    if match:
        return int(match.group(1)), int(match.group(2))

    ratio_to_total = _extract_ratio_to_total(text)
    if ratio_to_total is not None:
        return ratio_to_total

    match = re.search(r"\b(\d+)\s+[A-Za-z]+s?\s+for every\s+(\d+)", text, flags=re.IGNORECASE)
    if match:
        return int(match.group(1)), int(match.group(2))

    if _extract_direct_per_relationship(text) is not None:
        return None

    nums = [n for n in _numbers(text) if "/" not in n]
    if len(nums) >= 2:
        a, b = int(float(nums[0])), int(float(nums[1]))
        if 0 < a <= 20 and 0 < b <= 20:
            return a, b

    return None


def _ratio_visual(
    problem: str,
    semantic_context: str = "",
    *,
    visual_semantics: dict[str, Any] | None = None,
) -> dict[str, Any] | None:
    ratio = _extract_ratio(problem)
    if not ratio:
        return None
    a, b = ratio

    label_source = " ".join(
        part
        for part in (problem, str(semantic_context or "").strip())
        if part
    )
    label_a, label_b = _extract_ratio_labels(label_source)

    max_dots = 10
    a_dots = min(a, max_dots)
    b_dots = min(b, max_dots)

    semantic_colors = _ordered_semantic_colors(visual_semantics)
    if semantic_colors is not None:
        color_a = resolve_visual_color(semantic_colors[0], fallback_index=0)
        color_b = resolve_visual_color(semantic_colors[1], fallback_index=1)
    else:
        # No second semantic pass here. If the Tutor did not provide explicit
        # color semantics, use the stable palette fallback only.
        color_a = resolve_visual_color("", fallback_index=0)
        color_b = resolve_visual_color("", fallback_index=1)

    def dots(row_y: int, count: int, color: dict[str, str]) -> str:
        parts = []
        for index in range(count):
            x = 300 + index * 28
            parts.append(
                f'<circle cx="{x}" cy="{row_y}" r="10" '
                f'fill="{color["fill"]}" stroke="{color["stroke"]}" '
                f'stroke-width="2" />'
            )
        if count >= max_dots:
            parts.append(
                f'<text x="{300 + count * 28 + 8}" y="{row_y + 6}" '
                f'font-size="20" fill="#2d3748">...</text>'
            )
        return "".join(parts)

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {SVG_WIDTH} {SVG_HEIGHT}" width="{SVG_WIDTH}" height="{SVG_HEIGHT}" role="img" aria-label="Ratio comparison diagram">
  <rect width="720" height="360" fill="#ffffff" />
  <text x="360" y="44" text-anchor="middle" font-size="24" font-weight="700" fill="#1a202c">Ratio Structure</text>
  <text x="360" y="78" text-anchor="middle" font-size="16" fill="#4a5568">Compare two quantities without changing their relationship.</text>
  <rect x="70" y="112" width="580" height="78" rx="12" fill="#f7fafc" stroke="#cbd5e0" />
  <rect x="70" y="204" width="580" height="78" rx="12" fill="#f7fafc" stroke="#cbd5e0" />
  <text x="175" y="158" text-anchor="middle" font-size="15" font-weight="700" fill="#2d3748">{_escape(label_a)}</text>
  <text x="175" y="250" text-anchor="middle" font-size="15" font-weight="700" fill="#2d3748">{_escape(label_b)}</text>
  {dots(150, a_dots, color_a)}
  {dots(242, b_dots, color_b)}
  <text x="360" y="315" text-anchor="middle" font-size="19" font-weight="700" fill="#2d3748">Write the ratio in the requested order: ___ : ___</text>
  <text x="360" y="340" text-anchor="middle" font-size="13" fill="#718096">Count each row, name the first quantity, then the second quantity.</text>
</svg>'''

    return _visual(
        svg=svg,
        caption=(
            f"A ratio diagram comparing {label_a.lower()} and {label_b.lower()}. "
            "Count the two rows and write the counts in the order the question asks."
        ),
        reason="Deterministic ratio visual selected and labeled from the problem context.",
        template="ratio_dots_context_labeled",
    )


def _looks_like_fraction_addition(text: str) -> bool:
    lowered = str(text or "").lower()
    fractions = re.findall(r"\d+\s*/\s*\d+", lowered)

    if len(fractions) < 2:
        return False

    if any(word in lowered for word in ["divide", "divided", "division", "÷", "groups of", "fit in"]):
        return False

    return bool(
        "+" in lowered
        or "add" in lowered
        or "sum" in lowered
        or "plus" in lowered
    )


def _fraction_addition_visual(problem: str) -> dict[str, Any] | None:
    fractions = _extract_fractions(problem)
    if len(fractions) < 2:
        return None

    first = fractions[0]
    second = fractions[1]
    n1, d1 = _parse_fraction(first)
    n2, d2 = _parse_fraction(second)

    if not d1 or not d2:
        return None

    d1 = max(2, min(int(d1), 12))
    d2 = max(2, min(int(d2), 12))
    n1 = max(0, min(int(n1 or 0), d1))
    n2 = max(0, min(int(n2 or 0), d2))

    start_x = 120
    bar_w = 480
    cell_h = 42
    y1 = 128
    y2 = 208

    def bar(y: int, numerator: int, denominator: int, label: str, fill: str) -> str:
        cell_w = bar_w / denominator
        cells = []
        for index in range(denominator):
            x = start_x + index * cell_w
            cell_fill = fill if index < numerator else "#ffffff"
            cells.append(
                f'<rect x="{x:.2f}" y="{y}" width="{cell_w:.2f}" height="{cell_h}" fill="{cell_fill}" stroke="#2b6cb0" stroke-width="2" />'
            )
        return (
            f'<text x="{start_x - 22}" y="{y + 27}" text-anchor="end" font-size="18" font-weight="700" fill="#2d3748">{_escape(label)}</text>'
            + "".join(cells)
        )

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {SVG_WIDTH} {SVG_HEIGHT}" width="{SVG_WIDTH}" height="{SVG_HEIGHT}" role="img" aria-label="Fraction addition strip diagram">
  <rect width="720" height="360" fill="#ffffff" />
  <text x="360" y="44" text-anchor="middle" font-size="24" font-weight="700" fill="#1a202c">Fraction Addition Structure</text>
  <text x="360" y="78" text-anchor="middle" font-size="16" fill="#4a5568">Use equal-size parts before adding fractions.</text>
  {bar(y1, n1, d1, first, "#bee3f8")}
  {bar(y2, n2, d2, second, "#c6f6d5")}
  <text x="360" y="292" text-anchor="middle" font-size="22" font-weight="700" fill="#dd6b20">Rewrite with a common denominator, then add.</text>
  <text x="360" y="328" text-anchor="middle" font-size="13" fill="#718096">The visual shows the two addends and the need for equal-sized parts without calculating the final sum.</text>
</svg>"""

    return _visual(
        svg=svg,
        caption=f"A fraction-strip diagram showing {first} and {second}; the student should rewrite them with equal-size parts before adding.",
        reason="Deterministic fraction-addition visual selected for adding fractions.",
        template="fraction_addition_strips",
    )

def _looks_like_division_reasoning(text: str) -> bool:
    lowered = str(text or "").lower()

    # Do not treat ordinary fractions like 2/3 + 1/6 as whole-number
    # division. Slash notation can mean a fraction, not a division prompt.
    has_fraction = bool(re.search(r"\d+\s*/\s*\d+", lowered))
    has_explicit_division_language = bool(
        "division reasoning" in lowered
        or "divided by" in lowered
        or "divide" in lowered
        or "shared equally" in lowered
        or "split equally" in lowered
        or "equal groups" in lowered
        or "how many groups" in lowered
        or "groups of" in lowered
        or "÷" in lowered
    )

    if has_fraction and not has_explicit_division_language:
        return False

    return bool(has_explicit_division_language) and not _looks_like_fraction_division(lowered)


def _extract_division_parts(text: str) -> tuple[str, str] | None:
    match = re.search(r"(\d+(?:\.\d+)?)\s*(?:/|÷)\s*(\d+(?:\.\d+)?)", text)
    if match:
        return _num_text(match.group(1)), _num_text(match.group(2))

    match = re.search(r"(\d+(?:\.\d+)?)\s+divided\s+by\s+(\d+(?:\.\d+)?)", text, flags=re.IGNORECASE)
    if match:
        return _num_text(match.group(1)), _num_text(match.group(2))

    nums = [n for n in _numbers(text) if "/" not in n]
    if len(nums) >= 2:
        return _num_text(nums[0]), _num_text(nums[1])

    return None


def _division_benchmark_groups(total: int, divisor: int) -> list[int]:
    """Choose useful benchmark group counts without revealing the quotient.

    These are *not* repeated jumps. Each benchmark is an independently useful
    multiple of the divisor that helps the learner reason in chunks. The exact
    quotient is deliberately excluded, even when it is a familiar benchmark.
    """
    if total <= 0 or divisor <= 0:
        return []

    quotient_floor = total // divisor
    if quotient_floor <= 1:
        return []

    candidates = [1, 2, 5, 10, 20, 25, 50, 100, 200, 500, 1000]
    usable = [
        groups
        for groups in candidates
        if groups < quotient_floor and groups * divisor < total
    ]

    # Prefer the largest useful benchmarks so the picture scales to large
    # division problems while staying compact. Keep at most three markers.
    return usable[-3:]


def _division_chunk_visual(
    *,
    total: int,
    divisor: int,
    item_label: str = "items",
) -> dict[str, Any] | None:
    """Create a scalable deterministic division visual using benchmark chunks.

    This replaces the old "first three jumps + ... + endpoint" diagram. It
    never compresses an unknown number of equal jumps behind an ellipsis and
    never publishes the final quotient. Instead, it shows a few meaningful
    benchmark multiples of the divisor and asks the learner to continue the
    reasoning.
    """
    if total <= 0 or divisor <= 0:
        return None

    benchmark_groups = _division_benchmark_groups(total, divisor)
    benchmarks = [
        {
            "groups": groups,
            "value": groups * divisor,
        }
        for groups in benchmark_groups
    ]

    params = {
        "total": total,
        "divisor": divisor,
        "benchmarks": benchmarks,
        "item_label": item_label,
        "prompt": (
            f"Use useful multiples of {divisor} to reason toward {total}. "
            "How many equal groups are there altogether?"
        ),
        "show_final_quotient": False,
    }

    svg = render_registered(
        "partial_quotients_number_line",
        params,
    )
    if not svg:
        return None

    return _visual(
        svg=svg,
        caption=(
            f"A benchmark-multiples division model for {total} ÷ {divisor}. "
            "Use the marked multiples to reason in larger chunks instead of "
            "listing repeated jumps one by one."
        ),
        reason=(
            "Deterministic whole-number division visual uses benchmark "
            "multiples/partial-quotient chunks; it does not use a truncated "
            "repeated-jumps number line."
        ),
        template="partial_quotients_number_line",
    )


def _division_reasoning_visual(problem: str) -> dict[str, Any] | None:
    parts = _extract_division_parts(problem)
    if not parts:
        return None

    total, divisor = parts
    item_label = _extract_problem_item_label(problem, "items")
    lowered = str(problem or "").casefold()

    try:
        total_value = float(total)
        divisor_value = float(divisor)
    except (TypeError, ValueError):
        return None

    if divisor_value <= 0 or total_value <= 0:
        return None

    # Keep an equal-sharing picture only when the language explicitly says
    # that a known number of equal groups/recipients is the instructional
    # structure. A bare expression such as 513 ÷ 3 must not be interpreted as
    # "draw three equal boxes" merely because the divisor is 3.
    sharing_language = bool(
        re.search(
            r"(?:split|share|divide|separate|put)\s+.*?\s+(?:into|among)\s+"
            r"(?:exactly\s+)?\d+\s+(?:equal\s+)?(?:groups|teams|people|boxes|rows|plates)",
            lowered,
        )
        or ("equal groups" in lowered and "into" in lowered)
    )

    if sharing_language and divisor_value.is_integer() and 2 <= divisor_value <= 8:
        group_count = int(divisor_value)
        start_x = 110
        y = 145
        box_w = 64
        box_h = 56
        gap = 10
        total_w = group_count * box_w + (group_count - 1) * gap

        boxes = []
        for index in range(group_count):
            x = start_x + index * (box_w + gap)
            boxes.append(
                f'<rect x="{x}" y="{y}" width="{box_w}" height="{box_h}" rx="8" fill="#e6fffa" stroke="#2c7a7b" stroke-width="2" />'
            )
            boxes.append(
                f'<text x="{x + box_w / 2}" y="{y + 35}" text-anchor="middle" font-size="20" font-weight="700" fill="#2c7a7b">?</text>'
            )

        svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {SVG_WIDTH} {SVG_HEIGHT}" width="{SVG_WIDTH}" height="{SVG_HEIGHT}" role="img" aria-label="Division reasoning equal groups diagram">
  <rect width="720" height="360" fill="#ffffff" />
  <text x="360" y="44" text-anchor="middle" font-size="24" font-weight="700" fill="#1a202c">Division Reasoning</text>
  <text x="360" y="78" text-anchor="middle" font-size="16" fill="#4a5568">Share the total into equal groups.</text>
  {''.join(boxes)}
  <line x1="{start_x}" y1="{y + box_h + 36}" x2="{start_x + total_w}" y2="{y + box_h + 36}" stroke="#2c7a7b" stroke-width="3" />
  <text x="{start_x + total_w / 2}" y="{y + box_h + 68}" text-anchor="middle" font-size="20" font-weight="700" fill="#2d3748">Total = {_escape(total)}</text>
  <text x="{start_x + total_w / 2}" y="{y + box_h + 100}" text-anchor="middle" font-size="22" font-weight="700" fill="#dd6b20">Each group = ?</text>
</svg>"""
        return _visual(
            svg=svg,
            caption=(
                f"A total of {total} {item_label} is shared into {group_count} "
                "equal groups; the amount in each group stays unknown."
            ),
            reason="Deterministic equal-sharing division visual.",
            template="division_equal_groups",
        )

    # Whole-number measurement/quotient reasoning uses a scalable chunk model.
    # The old implementation drew only the first three equal jumps and then an
    # ellipsis; that compressed away the mathematical relationship and is no
    # longer allowed.
    if divisor_value.is_integer() and total_value.is_integer():
        return _division_chunk_visual(
            total=int(total_value),
            divisor=int(divisor_value),
            item_label=item_label,
        )

    return None

def _looks_like_fraction_division(text: str) -> bool:
    has_fraction = bool(re.search(r"\d+\s*/\s*\d+", text))
    if not has_fraction:
        return False

    return bool(
        "fraction division" in text
        or "divide" in text
        or "divided" in text
        or "division" in text
        or "÷" in text
        or "fit in" in text
        or "fit inside" in text
        or "pieces fit" in text
        or "groups of" in text
        or re.search(r"\d+\s*/\s*\d+\s*/\s*\d+", text)
    )


def _extract_fractions(text: str) -> list[str]:
    return [re.sub(r"\s+", "", item) for item in re.findall(r"\d+\s*/\s*\d+", text)]


def _looks_like_fraction_comparison(text: str) -> bool:
    if len(_extract_fractions(text)) < 2:
        return False
    comparison_terms = (
        "compare fractions", "comparing fractions", "compare the fractions",
        "which fraction is greater", "which fraction is larger",
        "which is greater", "which is larger", "greater than", "less than",
        "compare the products", "which product is greater", "which product is larger",
        "comparar fracciones", "comparar las fracciones", "qué fracción es mayor",
        "que fraccion es mayor", "cuál es mayor", "cual es mayor",
        "¿qué producto es mayor", "que producto es mayor",
    )
    return any(term in text for term in comparison_terms)


def _fraction_comparison_visual(problem: str) -> dict[str, Any] | None:
    expressions = [
        re.sub(r"\s+", "", match.group(0))
        for match in re.finditer(
            r"(?<!\d)\d+(?:\.\d+)?\s*/\s*(?:\d+(?:\.\d+)?|\.\d+)",
            problem,
        )
    ]
    if len(expressions) < 2:
        return None

    fractions = [_parse_fraction(value) for value in expressions[:2]]
    if any(numerator is None or denominator is None for numerator, denominator in fractions):
        return _fraction_comparison_number_line(expressions[:2])
    if any(denominator <= 0 or numerator > denominator or denominator > 20 for numerator, denominator in fractions):
        return _fraction_comparison_number_line(expressions[:2])

    rows: list[str] = []
    bar_x, bar_width, cell_h = 178, 420, 42
    for index, (fraction, (_, denominator)) in enumerate(zip(expressions[:2], fractions)):
        y = 132 + index * 88
        cell_w = bar_width / denominator
        rows.append(
            f'<text x="154" y="{y + 28}" text-anchor="end" font-size="21" '
            f'font-weight="700" fill="#2d3748">{_escape(fraction)}</text>'
        )
        for cell_index in range(denominator):
            rows.append(
                f'<rect x="{bar_x + cell_index * cell_w:.2f}" y="{y}" '
                f'width="{cell_w:.2f}" height="{cell_h}" fill="#ffffff" '
                'stroke="#2b6cb0" stroke-width="2" />'
            )

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {SVG_WIDTH} {SVG_HEIGHT}" width="{SVG_WIDTH}" height="{SVG_HEIGHT}" role="img" aria-label="Two fraction bars for comparison">
  <rect width="720" height="360" fill="#ffffff" />
  <text x="360" y="48" text-anchor="middle" font-size="24" font-weight="700" fill="#1a202c">Compare the Fractions</text>
  <text x="360" y="82" text-anchor="middle" font-size="16" fill="#4a5568">Compare the two models and explain in your response.</text>
  {''.join(rows)}
  <text x="360" y="326" text-anchor="middle" font-size="14" fill="#718096">Each bar represents one whole; the comparison is left for you.</text>
</svg>'''
    visual = _visual(
        svg=svg,
        caption="Two equal-length fraction bars show the fractions to compare.",
        reason="Fraction comparison takes precedence over broad division wording.",
        template="fraction_comparison_bars",
    )
    visual["visual_data"]["parameters"] = {
        "expressions": expressions[:2],
    }
    visual["representation_type"] = "fraction_comparison_scaffold"
    return visual
    visual["representation_type"] = "fraction_comparison_scaffold"
    return visual


def _fraction_comparison_number_line(expressions: list[str]) -> dict[str, Any]:
    """Show a blank comparison workspace without placing either expression."""
    tokens = []
    for index, expression in enumerate(expressions[:2]):
        x = 174 + index * 230
        tokens.append(
            f'<rect x="{x}" y="252" width="190" height="48" rx="8" '
            'fill="#ffffff" stroke="#718096" stroke-width="2" />'
        )
        tokens.append(
            f'<text x="{x + 95}" y="282" text-anchor="middle" '
            f'font-size="20" font-weight="700" fill="#2d3748">{_escape(expression)}</text>'
        )
    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {SVG_WIDTH} {SVG_HEIGHT}" width="{SVG_WIDTH}" height="{SVG_HEIGHT}" role="img" aria-label="Blank number line for comparing expressions">
  <rect width="720" height="360" fill="#ffffff" />
  <text x="360" y="48" text-anchor="middle" font-size="24" font-weight="700" fill="#1a202c">Compare the Expressions</text>
  <text x="360" y="82" text-anchor="middle" font-size="16" fill="#4a5568">Decide where each expression belongs relative to 1.</text>
  <line x1="120" y1="178" x2="600" y2="178" stroke="#2d3748" stroke-width="3" />
  <line x1="120" y1="168" x2="120" y2="188" stroke="#2d3748" stroke-width="3" />
  <line x1="360" y1="164" x2="360" y2="192" stroke="#2d3748" stroke-width="3" />
  <line x1="600" y1="168" x2="600" y2="188" stroke="#2d3748" stroke-width="3" />
  <text x="120" y="218" text-anchor="middle" font-size="18" fill="#2d3748">0</text>
  <text x="360" y="218" text-anchor="middle" font-size="18" font-weight="700" fill="#2d3748">1</text>
  <text x="600" y="218" text-anchor="middle" font-size="18" fill="#2d3748">2</text>
  {''.join(tokens)}
  <text x="360" y="332" text-anchor="middle" font-size="14" fill="#718096">Place the expressions yourself; no positions are marked.</text>
</svg>'''
    visual = _visual(
        svg=svg,
        caption="An unmarked number line and expression cards for student placement.",
        reason="The comparison structure is shown while the target positions remain unmarked.",
        template="fraction_comparison_number_line_scaffold",
    )
    visual["representation_type"] = "fraction_comparison_scaffold"
    return visual


def _fraction_division_visual(problem: str) -> dict[str, Any] | None:
    fractions = _extract_fractions(problem)
    if not fractions:
        return None

    whole_fraction = fractions[0]
    group_fraction = fractions[1] if len(fractions) > 1 else "unit fraction"

    numerator, denominator = _parse_fraction(whole_fraction)
    if denominator is None:
        denominator = 8
        numerator = 4
    denominator = max(2, min(denominator, 12))
    numerator = max(0, min(numerator or 0, denominator))

    start_x = 120
    y = 150
    cell_w = 42
    cell_h = 54
    cells = []
    for index in range(denominator):
        x = start_x + index * cell_w
        fill = "#bee3f8" if index < numerator else "#ffffff"
        cells.append(
            f'<rect x="{x}" y="{y}" width="{cell_w}" height="{cell_h}" fill="{fill}" stroke="#2b6cb0" stroke-width="2" />'
        )

    svg = f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {SVG_WIDTH} {SVG_HEIGHT}" width="{SVG_WIDTH}" height="{SVG_HEIGHT}" role="img" aria-label="Fraction division bar diagram">
  <rect width="720" height="360" fill="#ffffff" />
  <text x="360" y="44" text-anchor="middle" font-size="24" font-weight="700" fill="#1a202c">Fraction Division Model</text>
  <text x="360" y="78" text-anchor="middle" font-size="16" fill="#4a5568">Think about how many equal-size pieces fit inside the shaded amount.</text>
  {''.join(cells)}
  <text x="{start_x + denominator * cell_w / 2}" y="{y + cell_h + 42}" text-anchor="middle" font-size="20" font-weight="700" fill="#2d3748">Shaded amount: {_escape(whole_fraction)}</text>
  <text x="{start_x + denominator * cell_w / 2}" y="{y + cell_h + 76}" text-anchor="middle" font-size="22" font-weight="700" fill="#dd6b20">Groups of {_escape(group_fraction)} = ?</text>
  <text x="360" y="332" text-anchor="middle" font-size="13" fill="#718096">The bar shows the dividend and asks how many divisor-sized groups fit.</text>
</svg>'''

    return _visual(
        svg=svg,
        caption=f"A fraction bar showing {whole_fraction} as the amount being divided into groups of {group_fraction}.",
        reason="Deterministic fraction-division visual selected for a fraction division problem.",
        template="fraction_division_bar",
    )


def _parse_fraction(text: str) -> tuple[int | None, int | None]:
    match = re.fullmatch(r"\s*(\d+)\s*/\s*(\d+)\s*", str(text or ""))
    if not match:
        return None, None
    numerator = int(match.group(1))
    denominator = int(match.group(2))
    if denominator == 0:
        return None, None
    return numerator, denominator



def _looks_like_triangle_area(text: str) -> bool:
    value = str(text or "").casefold()
    return (
        "triangle" in value
        and any(
            phrase in value
            for phrase in (
                "area",
                "base",
                "height",
                "perpendicular height",
            )
        )
    )


def _triangle_area_visual(problem: str) -> dict[str, Any] | None:
    """Generic instructional triangle schematic.

    This deliberately does NOT assume the learner's exact vertices,
    measurements, orientation, or scale.  It teaches the structure needed for
    triangle area while leaving the learner's own values unknown.
    """
    text = str(problem or "").strip()
    if not _looks_like_triangle_area(text):
        return None

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg"
 viewBox="0 0 {SVG_WIDTH} {SVG_HEIGHT}"
 width="{SVG_WIDTH}" height="{SVG_HEIGHT}"
 role="img" aria-label="Triangle area schematic showing base and perpendicular height">
  <rect width="720" height="360" fill="#ffffff" />

  <text x="360" y="42" text-anchor="middle"
        font-size="24" font-weight="700" fill="#1a202c">
    Triangle Area
  </text>
  <text x="360" y="72" text-anchor="middle"
        font-size="15" fill="#4a5568">
    Use the base and its perpendicular height.
  </text>

  <!-- triangle -->
  <polygon points="150,255 570,255 390,105"
           fill="#ebf8ff" stroke="#2b6cb0" stroke-width="4" />

  <!-- base highlight -->
  <line x1="150" y1="255" x2="570" y2="255"
        stroke="#dd6b20" stroke-width="6" />
  <text x="360" y="292" text-anchor="middle"
        font-size="19" font-weight="700" fill="#dd6b20">
    base = b
  </text>

  <!-- perpendicular height -->
  <line x1="390" y1="105" x2="390" y2="255"
        stroke="#2f855a" stroke-width="3" stroke-dasharray="8 6" />
  <text x="420" y="180"
        font-size="18" font-weight="700" fill="#2f855a">
    height = h
  </text>

  <!-- right-angle marker -->
  <path d="M 390 235 L 410 235 L 410 255"
        fill="none" stroke="#2f855a" stroke-width="3" />

  <!-- formula -->
  <text x="360" y="330" text-anchor="middle"
        font-size="21" font-weight="700" fill="#2d3748">
    A = 1/2 × base × height
  </text>
</svg>"""

    return _visual(
        svg=svg,
        caption=(
            "A generic triangle model showing the base and its perpendicular "
            "height. Use your triangle's own measurements in the formula."
        ),
        reason=(
            "Deterministic triangle-area schematic used because the learner "
            "needs a concept visual but exact vertices are not required."
        ),
        template="triangle_area_schematic",
    )


def _looks_like_coordinate_problem(text: str) -> bool:
    return bool(
        "coordinate" in text
        or "coordinate plane" in text
        or re.search(r"\((-?\d+)\s*,\s*(-?\d+)\)", text)
    )


def _coordinate_visual(problem: str) -> dict[str, Any] | None:
    points = re.findall(r"\((-?\d+)\s*,\s*(-?\d+)\)", problem)
    if not points and "coordinate" not in problem.lower():
        return None

    # Keep the coordinate plane inside the 720 x 360 SVG.
    # The previous version changed the axis range to -20..20 while keeping
    # spacing at 22 px, so many grid lines and points were drawn outside the
    # SVG viewBox. This version expands the coordinate range while shrinking
    # spacing dynamically so values greater than 6 still stay visible.
    parsed_points: list[tuple[int, int]] = []
    for px, py in points[:3]:
        try:
            parsed_points.append((int(px), int(py)))
        except ValueError:
            continue

    max_abs_coordinate = max(
        [abs(value) for point in parsed_points for value in point],
        default=6,
    )

    axis_limit = max(6, min(12, max_abs_coordinate))

    origin_x = 360
    origin_y = 190
    plot_left = 214
    plot_right = 506
    plot_top = 54
    plot_bottom = 326

    max_x_spacing = (plot_right - origin_x) / axis_limit
    max_y_spacing = min(origin_y - plot_top, plot_bottom - origin_y) / axis_limit
    spacing = max(10, min(22, int(min(max_x_spacing, max_y_spacing))))

    x_min = origin_x - axis_limit * spacing
    x_max = origin_x + axis_limit * spacing
    y_min = origin_y - axis_limit * spacing
    y_max = origin_y + axis_limit * spacing

    grid = []
    for i in range(-axis_limit, axis_limit + 1):
        x = origin_x + i * spacing
        y = origin_y - i * spacing

        stroke = "#dbe4ef" if i == 0 else "#edf2f7"
        stroke_width = "2" if i == 0 else "1"

        grid.append(
            f'<line x1="{x}" y1="{y_min}" x2="{x}" y2="{y_max}" '
            f'stroke="{stroke}" stroke-width="{stroke_width}" />'
        )
        grid.append(
            f'<line x1="{x_min}" y1="{y}" x2="{x_max}" y2="{y}" '
            f'stroke="{stroke}" stroke-width="{stroke_width}" />'
        )

    plotted = []
    for idx, (x_val, y_val) in enumerate(parsed_points, start=1):
        if -axis_limit <= x_val <= axis_limit and -axis_limit <= y_val <= axis_limit:
            x = origin_x + x_val * spacing
            y = origin_y - y_val * spacing

            # Keep the point label inside the plotted grid area.
            label_x = min(max(x + 12, x_min + 8), x_max - 92)
            label_y = y - 10
            if label_y < y_min + 18:
                label_y = y + 24
            if label_y > y_max - 8:
                label_y = y - 14

            plotted.append(
                f'<circle cx="{x}" cy="{y}" r="7" fill="#dd6b20" '
                f'stroke="#7c2d12" stroke-width="1.5" />'
            )
            plotted.append(
                f'<text x="{label_x}" y="{label_y}" font-size="14" '
                f'font-weight="700" fill="#dd6b20">P{idx} ({_escape(x_val)}, {_escape(y_val)})</text>'
            )

    axis_note = f"Grid shown from -{axis_limit} to {axis_limit}."

    svg = f"""<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {SVG_WIDTH} {SVG_HEIGHT}" width="{SVG_WIDTH}" height="{SVG_HEIGHT}" role="img" aria-label="Coordinate plane diagram">
  <rect width="720" height="360" fill="#ffffff" />
  <text x="360" y="34" text-anchor="middle" font-size="24" font-weight="700" fill="#1a202c">Coordinate Plane</text>
  {''.join(grid)}
  <line x1="{x_min}" y1="{origin_y}" x2="{x_max}" y2="{origin_y}" stroke="#2d3748" stroke-width="2.2" />
  <line x1="{origin_x}" y1="{y_min}" x2="{origin_x}" y2="{y_max}" stroke="#2d3748" stroke-width="2.2" />
  <text x="{x_max + 8}" y="{origin_y + 5}" font-size="15" fill="#2d3748">x</text>
  <text x="{origin_x + 7}" y="{y_min - 6}" font-size="15" fill="#2d3748">y</text>
  {''.join(plotted)}
  <text x="360" y="342" text-anchor="middle" font-size="13" fill="#718096">Use the first number for x and the second number for y. {_escape(axis_note)}</text>
</svg>"""

    return _visual(
        svg=svg,
        caption="A coordinate-plane template for identifying x- and y-values in an ordered pair.",
        reason="Deterministic coordinate-plane visual selected with a dynamically scaled grid so values greater than 6 stay visible.",
        template="coordinate_plane_scaled",
    )
