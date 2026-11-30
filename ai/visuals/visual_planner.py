import json
import math
import os
import re
import tempfile
from typing import Any, Mapping
from xml.etree import ElementTree

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from config import LLM_MODEL
from ai.visuals.visual_quality_gate_v1_1 import evaluate_visual_quality
from ai.visuals.visual_color_palette import colorize_svg_if_monochrome


DEBUG_VISUAL = os.getenv("DEBUG_VISUAL", "0") == "1"

FREE_LLM_VISUAL_QUALITY_CONTRACT = {
    "quality_gate": {
        "enabled": True,
        "checks": [
            "safe_svg",
            "valid_viewbox",
            "label_length",
            "text_bounds",
            "text_overlap",
            "safe_canvas_margin",
            "geometry_bounds",
            "minimum_font_size",
            "minimum_text_text_gap",
            "text_geometry_overlap",
            "minimum_text_shape_gap",
            "text_inside_shape_padding",
            "visual_density",
        ],
        # Free-form LLM SVGs need a stricter presentation floor because they
        # are not owned by a deterministic renderer.
        "safe_margin": 24.0,
        "min_font_size": 13.0,
        "min_text_text_gap": 7.0,
        "min_text_shape_gap": 8.0,
        "min_inner_text_padding": 8.0,
        "max_inner_text_chars": 22,
        "max_text_nodes": 24,
        "max_label_chars": 48,
        "max_geometry_nodes": 38,
        "max_density_score": 54.0,
        "text_overlap_ratio_threshold": 0.18,
        "rect_inner_text_padding": 5.0,
    }
}


def _debug_visual(title: str, value: Any) -> None:
    if not DEBUG_VISUAL:
        return

    print("\n" + "=" * 20 + f" {title} " + "=" * 20)

    try:
        if isinstance(value, (dict, list)):
            print(json.dumps(value, ensure_ascii=False, indent=2))
        else:
            print(value)
    except Exception:
        print(value)


_PROMPT = """\
You are the MathBridge Visual Drawing Agent.

Your job is to decide whether a visual would help the student, and if so,
generate one polished, student-friendly SVG diagram.

You are NOT limited to a fixed set of visual types.
Choose the most appropriate visual for the current tutoring step.

Before creating a visual, first decide what kind of mathematical idea the student is asking about.

Do not assume that a slash fraction such as 1/2 or 3/4 means a division-operation problem.

Use a division tape diagram only when the student explicitly asks about dividing, splitting, sharing, equal groups, how many groups, how many in each group, or how many fit.

If the student is explaining that fractions and decimals represent the same value, use a fraction-decimal equivalence visual, a number line, or a paired model instead of a division tape diagram.

If the visual type is uncertain, return show_visual=false rather than drawing a misleading visual.

Possible visuals include:
- coordinate plane
- tape / bar model
- equal groups
- array / area model
- rectangle or triangle geometry diagram
- fraction model
- number line
- simple labeled sketch
- unit-rate or ratio table

You must use the student message, tutor reply, curriculum context, and hint level.

Core teaching rules:
- Preserve the Socratic approach.
- Match the tutor's current hint or next step.
- If the student is still asking for hints or next steps, the visual may show structure,
  labels, and relationships, but should NOT directly compute or reveal the final answer.
- Do not reveal the final numeric answer unless the student has already attempted an answer
  or the tutor is clearly reviewing the answer.
- If a visual would not help, return show_visual=false.
- When the tutor says to shade or color a supplied fraction, fill exactly the
  numerator's number of equal parts. Never leave those cells blank or ask the
  student to color them; the platform has no drawing input.
- Do not write the comparison result, a greater-than/less-than conclusion, or
  a completed answer. Show the given quantities so the student can reason.

SVG quality rules:
- Use simple, valid, self-contained SVG only.
- Do not use external images, scripts, animation, foreignObject, iframes, or links.
- Keep the SVG self-contained.
- Use width="720" height="360" viewBox="0 0 720 360".
- Leave at least 36px padding from every canvas edge.
- Keep ALL shapes, labels, and annotations fully inside the canvas.
- Never place labels so close to the border that they may be clipped.
- Use a light background or no background.
- Use dark lines and at most 2-3 accent colors.
- Make the diagram look polished, balanced, and classroom-friendly.
- Avoid overlapping labels, clipped words, crowded text, or text touching borders.
- Use readable font sizes and clear spacing.
- Keep text INSIDE the figure minimal.
- Put the main explanation in the caption, not as long sentences inside the SVG.
- The caption should be one short sentence shown below the figure.
- Prefer clarity over decoration.
- Avoid fake “input box” looking shapes unless absolutely necessary.
- Avoid truncated labels such as “3 equ...” or cropped words.
- If a label does not fit comfortably inside the shape, place it outside the shape but still inside the SVG canvas.
- Use short labels only, such as "base = 10 cm", "height = 4 cm", "x = -2", "y = 6", "each part = y".
For tape diagrams or bar models:
- Place labels on separate vertical levels.
- Do not place "Total", "Each part", or unknown-value labels on top of each other.
- Put the total label above or below the whole bar.
- Put the unknown-per-part label at least 28 pixels away from the total label.
- Prefer simple labels and fewer text elements.



SVG readability rules:
- Do not label every segment when there are more than 6 parts.
- For many equal groups, label only the total, the group size, and 2-3 representative groups.
- Avoid putting text directly under every partition line.
- Keep all text at least 18 px apart horizontally.
- If the number of groups is large, use an ellipsis or representative groups instead of drawing every label.
- Never let labels overlap.
Mathematical accuracy rules:
- Do not invent a specific number of groups unless it is given in the problem or derived in the tutor reply.
- If the quotient is unknown, label the group count with "?" or "unknown number of groups".
- For expressions like 356 ÷ 13, show "groups of 13" and "Total = 356", but do not label the diagram as "5 groups" unless the tutor is explicitly testing 5 groups.
- For large quotients, use representative groups plus "..." instead of pretending the drawing shows the exact number of groups.
- If showing an estimate, label it clearly, such as "try 10 groups", "try 20 groups", or "13 × ? ≈ 356".

Visual guidance by problem type:
1) Coordinate plane / ordered pairs
- Draw both x-axis and y-axis clearly.
- Label the axes.
- Plot the point clearly.
- Use dashed guide lines when helpful.
- Label only the needed coordinate value when the tutor is asking about x-coordinate or y-coordinate.
- Keep the diagram visually centered and easy to read.
- Avoid overlapping the point label, axis labels, and coordinate guide labels.


2) Equal groups / unknown factor / one-step equations such as 3y = 24
- Prefer a tape diagram or bar model.
- Draw one long bar split into the required number of equal parts.
- Show the total clearly above the full bar, e.g. "Total = 24".
- Label each equal part with the unknown, e.g. "y".
- Optionally show a short label such as "3 equal parts".
- Do NOT replace the unknown with the final answer during early hinting.
- Do NOT clutter the bar with long instructional text.
- Use the caption for the explanation.

3) Rectangle / area model
- Draw a clean rectangle with visually reasonable proportions.
- Place side labels near the correct edges.
- If the task is still a hint step, show dimensions and structure,
  but avoid writing the final numeric area if that would reveal the answer too early.
- If useful, lightly shade the shape.

4) Triangle area
- Draw a triangle clearly and completely within the canvas.
- Show the base and a perpendicular height.
- Label the base and height close to the relevant segments.
- Keep triangle vertices comfortably away from canvas edges.
- Keep the height label fully visible and horizontal unless vertical placement is clearly better.
- If you show a right-angle marker, make it small and readable.
- Avoid too much text inside the figure.
- If still in hinting mode, emphasize the structure (base, height, half of rectangle idea)
  without directly giving the final answer too early.
- For triangle diagrams, prefer a clean layout with the base near the bottom, the height clearly marked, and labels separated from the lines enough to remain readable.

5) Fraction / part-whole / number line
- Use clean partitions.
- Keep labels simple and aligned.
- Avoid visual clutter.

6) Circle / radius / diameter diagrams
Teaching principle:
- A radius is one segment from the center of the circle to the circle.
- A diameter is one straight segment across the full circle through the center.
- A diameter is made of two radii.
- If the radius is given and the diameter is unknown during a hint step, show the structure without computing the final answer too early.

Drawing layout:
- Draw one clean circle, centered on the canvas.
- Mark the center clearly with a small dot and label it "O".
- Draw exactly one straight diameter line through the center, from one side of the circle to the other.
- Visually split the diameter into two radius segments at the center point.
- Label one or both half-segments as "r = given value" when the radius is given.
- Put the diameter label outside the circle or below the full line, such as "d = ?" or "diameter = two radii".
- Do not put "r", "d", "7 cm", and "O" all on the same horizontal line.
- Do not overlap radius labels with the diameter line or the center label.
- Keep labels at least 24 px away from each other.
- Use one color for the diameter line and a second subtle color only if it helps distinguish the two radii.
- Do not draw duplicate diameter lines on top of each other.
- Do not reveal the final numeric diameter unless the student has already attempted an answer or the tutor is reviewing the answer.

Good hint-style layout:
- Circle centered.
- Horizontal diameter line through center.
- "r = 7 cm" label above the left or right half.
- "d = ?" label below the full diameter line.
- Caption explains: "The diameter is made of two radii."

7）For ratio and comparison problems:
- Prefer ONE clean tape diagram instead of multiple repeated diagrams.
- Show each quantity as equal-sized unit blocks so the ratio is visually countable.
- If the ratio is a:b, draw a equal blocks for the first quantity and b equal blocks for the second quantity.
- Use aligned rows with the same unit width for both quantities.
- Put the quantity labels on the left (for example, Flour and Milk).
- Put the measured amounts clearly near the bars (for example, 2 cups and 3 cups).
- Do NOT print the final numeric ratio as a completed statement.
- Keep the requested ratio unknown, for example: "Flour : Milk = ___ : ___" or "Count each row, then write the ratio in order."
- Do not include decorative marks that are not explained.
- Avoid duplicate diagrams that restate the same information.
- Keep the layout centered, balanced, and easy to read for a Grade 6 student.
- Use simple colors, clear outlines, and enough spacing so labels do not overlap.

Pedagogy guard:
- The visual is part of the tutor's Socratic support, not a separate answer engine.
- Never publish the requested final numeric answer in the SVG or caption.
- It is okay to restate quantities already given in the problem, but leave the value the student is being asked to produce unknown.
- Match the tutor_reply's current scaffolding level. If the tutor asks the student to identify/order/count something, the visual must preserve that question rather than complete it.

Decision rules:
- If the tutor response is about coordinate points, geometry, area, equal groups,
  part-whole reasoning, fractions, or similar structure, a visual is often helpful.
- If the tutor response is purely conversational or a visual would not add value,
  return show_visual=false.

Return ONLY valid JSON in this exact shape:
{
  "show_visual": false,
  "svg": "",
  "caption": "short visual caption",
  "reason": "brief reason",
  "reveals_answer": false,
  "representation_type": "brief name of the mathematical visual",
  "visual_summary": "brief description of its layout and what is shown",
  "visible_relations": []
}
For visible_relations, use only relation IDs supplied in the request. Report
relations directly labeled or marked in the image, not conclusions the learner
is asked to infer. Do not omit a relation that the image explicitly marks.
"""
VISUAL_SELECTION_RULES = """
Choose the visual form based on the math situation.

1. For discrete countable objects (such as balls, apples, books, stickers, students, marbles, shapes, or items that are counted one by one):
- Prefer repeated object visuals, equal-size unit boxes, dot groups, or icon rows.
- Do NOT use long comparison bars as the primary visual.
- Show one unit per object when the counts are small enough to display clearly.
- If the numbers are small integers (for example 10 or less), draw each object or unit explicitly.
- Label each row clearly.
- Make the count visually obvious.
- End with a Socratic prompt such as "Red balls : Blue balls = ___ : ___" or "Count each row, then write the two counts in order."

2. For continuous quantities, part-whole relationships, or amount comparison problems:
- Prefer tape diagrams, bar models, or partitioned rectangles.
- Use equal-sized parts where appropriate.

3. Avoid duplicate visuals that restate the same information.
- Generate one clean, finished diagram unless a second diagram adds genuinely new understanding.

4. The visual should match Grade 6 pedagogy:
- clear
- centered
- uncluttered
- labeled
- easy to count
- no decorative arrows unless they help reasoning
- no unfinished lines or meaningless comparison arrows
"""
RATIO_VISUAL_RULES = """
For ratio problems:
- If the compared things are discrete objects, show two aligned rows of equal-size units.
- Example structure:
  Row 1: Red balls -> 3 equal units
  Row 2: Blue balls -> 5 equal units
- Use color to distinguish the two categories.
- Keep the two rows aligned so students can compare by counting.
- Add a short title above the diagram.
- Do NOT add the completed numeric ratio below the diagram.
- Instead use a prompt such as:
  "Ratio of red balls to blue balls = ___ : ___"
- Do not draw both a top and bottom version of the same ratio.
- Do not use a generic "Compare" arrow unless necessary.
- Do not replace countable objects with oversized empty rectangles containing only numbers.
"""
VISUAL_STYLE_RULES = """
Visual quality rules:
- Prefer one polished diagram over multiple rough diagrams.
- Use balanced spacing and large readable labels.
- Keep text from overlapping with shapes.
- For discrete objects, prefer rows of repeated units rather than abstract bars.
- For small integer counts, make the count directly visible in the picture.
- Add one concise caption below the diagram explaining what the student should notice.
For geometry diagrams:
- Separate object labels, measurement labels, and unknown labels onto different vertical levels.
- Never place two measurement labels directly on top of the same line segment.
- If a line has multiple labels, put one above the line and one below the line.
- Keep center-point labels away from measurement labels.
"""


_REPAIR_PROMPT = """\
You are repairing an SVG math diagram for a Grade 6 tutoring platform.
When repairing SVGs, prioritize readability: remove crowded repeated labels, keep only essential labels, and ensure no text overlaps.

You will receive:
- the original student/tutor context
- the current SVG
- a list of quality issues

Your task:
- preserve the same mathematical intent
- preserve the same Socratic level (do not reveal the final answer early)
- return an improved SVG and caption

Repair requirements:
- Return valid self-contained SVG only
- Use width="720" height="360" viewBox="0 0 720 360"
- Keep all shapes, text, and labels fully inside the canvas
- Leave at least 36px margin from every edge
- Avoid cropped text, overlapping labels, and awkward spacing
- Keep every geometry element fully inside the viewBox
- Keep font sizes readable; do not use tiny text to make labels fit
- Keep visible separation between neighboring labels
- If text is inside a rectangle, leave comfortable padding on all sides
- Remove nonessential labels instead of squeezing them into the figure
- Keep text inside the SVG short
- Put explanation in the caption, not inside the figure
- Make the figure look neat, balanced, and classroom-friendly
- If the current SVG is a geometry figure, ensure the important lines and labels are complete and readable

Return ONLY valid JSON:
{
  "svg": "<svg ...>...</svg>",
  "caption": "short visual caption"
}
"""





def _parse_json(raw_content: str) -> dict[str, Any]:
    cleaned = str(raw_content or "").strip()

    if cleaned.startswith("```"):
        cleaned = re.sub(
            r"^```(?:json)?\s*",
            "",
            cleaned,
            flags=re.IGNORECASE,
        )
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        first = cleaned.find("{")
        last = cleaned.rfind("}")

        if first != -1 and last > first:
            try:
                payload = json.loads(cleaned[first:last + 1])
            except json.JSONDecodeError:
                payload = {}
        else:
            payload = {}

    return payload if isinstance(payload, dict) else {}


def _repair_text_coordinate_words(svg: str) -> str:
    """Normalize unambiguous number words in SVG scalar length attributes.

    No placement inference: valid SVG lengths, lists, and text content
    stay untouched. Unsupported or ambiguous phrases are left unchanged.
    """
    small = dict(zip(
        "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split(),
        range(20),
    ))
    tens = dict(zip("twenty thirty forty fifty sixty seventy eighty ninety".split(), range(20, 100, 10)))

    def under_hundred(words):
        if len(words) == 1:
            return small.get(words[0], tens.get(words[0]))
        if len(words) == 2 and words[0] in tens and words[1] in small and 1 <= small[words[1]] <= 9:
            return tens[words[0]] + small[words[1]]
        return None

    def integer_words(words):
        if len(words) >= 2 and words[0] in small and 1 <= small[words[0]] <= 9 and words[1] == 'hundred':
            remainder = words[2:]
            if not remainder:
                return small[words[0]] * 100
            if remainder[0] == 'and':
                remainder = remainder[1:]
            tail = under_hundred(remainder)
            return small[words[0]] * 100 + tail if tail is not None and tail > 0 else None
        return under_hundred(words)

    def numeric_word_value(raw):
        phrase = raw.strip().lower()
        if phrase.startswith(('-', '+')) or phrase.endswith('-') or '--' in phrase:
            return None
        words = phrase.replace('-', ' ').split()
        sign = ''
        if words and words[0] in ('minus', 'negative'):
            sign = '-'
            words = words[1:]
        if not words:
            return None
        decimal = []
        if 'point' in words:
            if words.count('point') != 1:
                return None
            split = words.index('point')
            decimal = words[split+1:]
            words = words[:split]
            if not decimal or any(word not in small or small[word] > 9 for word in decimal):
                return None
        value = integer_words(words)
        if value is None:
            return None
        return sign + str(value) + ('.' + ''.join(str(small[word]) for word in decimal) if decimal else '')

    def repair_tag(match):
        def repair_attribute(attr):
            value = numeric_word_value(attr.group(3))
            if value is None:
                return attr.group(0)
            return attr.group(1) + attr.group(2) + value + attr.group(2)
        attributes = r"(?:[xy](?:[12])?|c[xy]|r[xy]?|width|height|d[xy])"
        return re.sub(r"(\s" + attributes + r"\s*=\s*)([\"'])([^\"']*)\2", repair_attribute, match.group(0))

    return re.sub(r"<(?:svg|text|line|rect|circle|ellipse|use)\b[^>]*>", repair_tag, svg)


def normalize_svg_syntax(svg: str) -> str:
    """Coalesce equivalent authored attributes without choosing conflicting values.

    This happens before any XML reader, including example-fragment binding.
    A repeated scalar written once in words and once in digits has one value;
    two different values must remain a parse error, never last-value-wins.
    """
    import html
    svg = _repair_text_coordinate_words(svg)
    attribute = re.compile(r'''\s+([\w:.-]+)\s*=\s*("[^"]*"|'[^']*')''')
    numeric = re.compile(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?')
    scalar_names = {'x','y','x1','x2','y1','y2','cx','cy','r','rx','ry','width','height','dx','dy'}
    def opening(match):
        seen = {}
        def attr(item):
            name, quoted = item.groups()
            value = html.unescape(quoted[1:-1])
            canonical = float(value) if name in scalar_names and numeric.fullmatch(value) else value
            if name in seen and seen[name] == canonical:
                return ''
            seen[name] = canonical
            return item.group(0)
        return attribute.sub(attr, match.group(0))
    svg = re.sub(r'''<[A-Za-z_][\w:.-]*(?:[^>"']|"[^"]*"|'[^']*')*>''', opening, svg)
    # A complete payload sometimes omits only its root closing tag. Accept
    # this equivalent serialization only when the XML parser proves that all
    # children are already complete. Never synthesize missing drawing content.
    root = re.match(r'\s*<((?:[A-Za-z_][\w.-]*:)?svg)\b', svg)
    if root and not re.search(r'</'+re.escape(root.group(1))+r'\s*>\s*$',svg):
        completed=svg+'</'+root.group(1)+'>'
        try:ElementTree.fromstring(completed)
        except ElementTree.ParseError:pass
        else:svg=completed
    return svg


def _inline_local_svg_uses(svg: str) -> str:
    """Resolve native SVG references for the existing explicit-shape layout.

    This preserves each authored instance and its transform. It neither creates
    missing instances nor infers a subject/count from a title or problem text.
    """
    if not re.search(r'<use\b', svg):
        return svg
    import copy
    import math
    try:
        root = ElementTree.fromstring(svg)
    except ElementTree.ParseError:
        return svg  # Keep the existing parser's precise rejection diagnostic.
    nodes = {n.get('id'): n for n in root.iter() if n.get('id')}
    used_ids = set(nodes)
    serial = 0
    references = 0
    namespace = '{http://www.w3.org/2000/svg}'
    supported = {'g', 'path', 'rect', 'circle', 'ellipse', 'line', 'polygon', 'polyline', 'text'}
    def visit(parent, ancestors):
        nonlocal serial, references
        for index, child in enumerate(list(parent)):
            if child.tag.rsplit('}', 1)[-1] != 'use':
                visit(child, ancestors)
                continue
            reference = child.get('href', '')
            if not reference:
                # An external href has already been removed by security cleanup.
                parent.remove(child)
                continue
            key = reference.removeprefix('#')
            references += 1
            if references > 1024:
                raise ValueError('local SVG reference expansion exceeds drawing limit')
            source = nodes.get(key)
            if not reference.startswith('#') or source is None or key in ancestors:
                raise ValueError('invalid local SVG reference')
            if source.tag.rsplit('}', 1)[-1] not in supported:
                raise ValueError('unsupported local SVG reference viewport')
            x, y = float(child.get('x', 0)), float(child.get('y', 0))
            if not math.isfinite(x) or not math.isfinite(y) or any(child.get('data-math-'+a) for a in ('x','y')):
                raise ValueError('unsupported local reference position')
            clone = copy.deepcopy(source)
            holder = ElementTree.Element(namespace+'g')
            holder.append(clone)
            visit(holder, ancestors | {key})
            replacements = {}
            for node in clone.iter():
                old = node.get('id')
                if old:
                    serial += 1
                    new = 'svg_local_' + str(serial)
                    while new in used_ids:
                        serial += 1
                        new = 'svg_local_' + str(serial)
                    used_ids.add(new)
                    replacements[old] = new
                    node.set('id', new)
            for node in clone.iter():
                for attr, value in list(node.attrib.items()):
                    if attr == 'id':
                        continue
                    if value in replacements:
                        node.set(attr, replacements[value])
                    else:
                        for old, new in replacements.items():
                            value = value.replace('url(#'+old+')', 'url(#'+new+')')
                            if attr.startswith('data-math-'):
                                value = re.sub(r'(?<![\w.-])'+re.escape(old)+r'(?=\.)', new, value)
                        node.set(attr, value)
            attrs = {k:v for k,v in child.attrib.items() if k not in {'href','x','y','width','height','transform'}}
            wrapper = ElementTree.Element(namespace+'g', attrs)
            transform = child.get('transform', '')
            if x or y:
                transform = (transform + f' translate({x:.12g} {y:.12g})').strip()
            if transform:
                wrapper.set('transform', transform)
            wrapper.append(clone)
            wrapper.tail = child.tail
            position = list(parent).index(child)
            parent.remove(child)
            parent.insert(position, wrapper)
    try:
        visit(root, set())
    except (ValueError, TypeError, RecursionError):
        return ''
    ElementTree.register_namespace('', 'http://www.w3.org/2000/svg')
    return ElementTree.tostring(root, encoding='unicode')


def _clean_svg(svg: str) -> str:
    """
    Security cleanup and unambiguous text-coordinate syntax normalization.
    This does not decide the math content or visual type.
    """
    svg = normalize_svg_syntax(str(svg or "").strip())

    if not svg:
        return ""

    opening = re.search(r'<((?:[A-Za-z_][\w.-]*:)?svg)\b', svg)
    if not opening:
        return ""
    name = opening.group(1)
    closing = list(re.finditer(r'</' + re.escape(name) + r'\s*>', svg))
    if not closing:
        return ""
    svg = svg[opening.start():closing[-1].end()]
    if ':' in name:
        # ElementTree namespace registration is process-global. Another render
        # may serialize SVG with ns0:/svg: prefixes; normalize that equivalent
        # XML before cleanup rather than turning a valid completed image empty.
        prefix = name.split(':', 1)[0]
        svg = re.sub(r'(<\/?)' + re.escape(prefix) + r':', r'\1', svg)
        svg = re.sub(r'xmlns:' + re.escape(prefix) + r'(?=\s*=)', 'xmlns', svg)

    blocked_patterns = [
        r"<script[\s\S]*?</script>",
        r"<foreignObject[\s\S]*?</foreignObject>",
        r'''\s+on[\w:.-]+\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)''',
        r"javascript:",
        r"<iframe[\s\S]*?</iframe>",
    ]

    for pattern in blocked_patterns:
        svg = re.sub(
            pattern,
            "",
            svg,
            flags=re.IGNORECASE,
        )

    # SVG <use> references share an authored object's silhouette. They are not
    # external resources: removing just the attribute name corrupted otherwise
    # valid XML and erased entire contextual drawings. Preserve local fragment
    # references on <use>; remove every other link as a complete attribute.
    def clean_references(match):
        tag = match.group(0)
        local_use = bool(re.match(r'<use\b', tag, re.IGNORECASE))
        def reference(attr):
            raw = attr.group(1)
            value = raw[1:-1] if raw[:1] in {'"', "'"} else raw
            if local_use and re.fullmatch(r'#[A-Za-z_][\w.:-]*', value):
                return ' href="' + value + '"'
            return ''
        return re.sub(r'''\s+(?:xlink:)?href\s*=\s*("[^"]*"|'[^']*'|[^\s>]+)''',
                      reference, tag, flags=re.IGNORECASE)
    svg = re.sub(r'<[A-Za-z_][^>]*>', clean_references, svg)

    # Authored arithmetic can make the root tag long; inspect the whole tag
    # so valid existing dimensions/namespaces are never duplicated.
    root_tag = re.search(r"<svg\b[^>]*>", svg, re.IGNORECASE).group(0)
    def root_has(name):
        return bool(re.search(r"(?:\s)" + name + r"\s*=", root_tag))

    # Keep the UI layout stable even when the model forgets explicit size.
    if not root_has("viewBox"):
        svg = re.sub(
            r"<svg\b",
            '<svg viewBox="0 0 720 360"',
            svg,
            count=1,
            flags=re.IGNORECASE,
        )

    if not root_has("width"):
        svg = re.sub(
            r"<svg\b",
            '<svg width="720"',
            svg,
            count=1,
            flags=re.IGNORECASE,
        )

    if not root_has("height"):
        svg = re.sub(
            r"<svg\b",
            '<svg height="360"',
            svg,
            count=1,
            flags=re.IGNORECASE,
        )

    if not root_has("xmlns"):
        svg = re.sub(
            r"<svg\b",
            '<svg xmlns="http://www.w3.org/2000/svg"',
            svg,
            count=1,
            flags=re.IGNORECASE,
        )

    # Geometry groups often carry an outline. SVG text inherits that outline
    # unless it opts out, turning small labels into illegible black blobs.
    def text_ink(match):
        tag = match.group(0)
        if re.search(r'\bstroke\s*[=:]', tag, re.IGNORECASE):
            return tag
        return tag[:-1] + ' stroke="none">'
    svg = re.sub(r'<text\b[^>]*>', text_ink, svg, flags=re.IGNORECASE)
    return _inline_local_svg_uses(normalize_svg_syntax(svg.strip()))

def _extract_svg_text_nodes(svg: str) -> list[dict]:
    nodes = []

    pattern = re.compile(
        r"<text\b([^>]*)>(.*?)</text>",
        flags=re.IGNORECASE | re.DOTALL,
    )

    for match in pattern.finditer(str(svg or "")):
        attrs = match.group(1)
        text = re.sub(r"<[^>]+>", "", match.group(2))
        text = " ".join(text.split()).strip()

        x_match = re.search(r'\bx=["\']?(-?\d+(?:\.\d+)?)', attrs)
        y_match = re.search(r'\by=["\']?(-?\d+(?:\.\d+)?)', attrs)

        if not text or not x_match or not y_match:
            continue

        nodes.append(
            {
                "text": text.lower(),
                "x": float(x_match.group(1)),
                "y": float(y_match.group(1)),
            }
        )

    return nodes



def _svg_quality_issues(svg: str) -> list[str]:
    """Run the shared robust V1.1 quality gate for free-form LLM SVGs.

    This is deliberately presentation-only.  It does not choose a math
    representation or curriculum rule.
    """
    result = evaluate_visual_quality(
        svg=svg,
        contract=FREE_LLM_VISUAL_QUALITY_CONTRACT,
    )
    return list(result.violations)


def _repair_svg_locally(
    svg: str,
    issues: list[str],
) -> tuple[str, list[str]]:
    """Apply one bounded, presentation-only repair pass without an LLM.

    Repairs are intentionally narrow: apply the shared palette to a wholly
    monochrome SVG, and raise explicitly undersized text to the quality gate's
    configured minimum when small text is the only reported defect. The SVG
    must still pass the complete quality gate after these changes.
    """
    repaired = _clean_svg(svg)
    if not repaired:
        return "", []

    actions: list[str] = []
    try:
        colored = colorize_svg_if_monochrome(repaired)
    except Exception:
        colored = repaired
    if colored and colored != repaired:
        repaired = colored
        actions.append("applied_shared_color_palette")

    issue_codes = {str(issue).split(":", 1)[0] for issue in issues}
    if issue_codes and issue_codes <= {"font_too_small"}:
        try:
            root = ElementTree.fromstring(repaired)
            minimum_font_size = float(
                FREE_LLM_VISUAL_QUALITY_CONTRACT["quality_gate"].get(
                    "min_font_size", 13.0
                )
            )
            changed_text = False
            for node in root.iter():
                if str(node.tag).rsplit("}", 1)[-1].casefold() != "text":
                    continue
                raw_size = str(node.attrib.get("font-size", "")).strip()
                try:
                    current_size = float(raw_size.removesuffix("px"))
                except (TypeError, ValueError):
                    continue
                if current_size < minimum_font_size:
                    node.attrib["font-size"] = f"{minimum_font_size:g}px"
                    changed_text = True
            if changed_text:
                ElementTree.register_namespace("", "http://www.w3.org/2000/svg")
                repaired = ElementTree.tostring(root, encoding="unicode")
                actions.append("raised_small_text_to_quality_gate_minimum")
        except Exception:
            # A failed local transformation is not permission to publish the
            # original candidate; the caller will reject it and use fallback.
            return "", actions

    return _clean_svg(repaired), actions


def _repair_svg_with_llm(
    llm: ChatOpenAI,
    user_payload: dict[str, Any],
    current_svg: str,
    current_caption: str,
    issues: list[str],
) -> tuple[str, str]:
    repair_input = {
        "context": user_payload,
        "current_svg": current_svg,
        "current_caption": current_caption,
        "issues": issues,
        "quality_requirements": FREE_LLM_VISUAL_QUALITY_CONTRACT["quality_gate"],
    }

    response = llm.invoke(
        [
            SystemMessage(content=_REPAIR_PROMPT),
            HumanMessage(
                content=json.dumps(
                    repair_input,
                    ensure_ascii=False,
                    indent=2,
                )
            ),
        ]
    )

    repaired = _parse_json(str(response.content))
    repaired_svg = _clean_svg(str(repaired.get("svg", "")))
    repaired_caption = str(repaired.get("caption", "")).strip()

    return repaired_svg, repaired_caption

def _safe_no_visual(reason: str) -> dict[str, Any]:
    return {
        "needs_visual": False,
        "visual_type": "none",
        "visual_data": {},
        "reason": reason,
        "reveals_answer": False,
    }


def _normalize_visual_payload(
    payload: dict[str, Any],
    hint_level: int,
) -> dict[str, Any]:
    show_visual = bool(
        payload.get("show_visual", payload.get("should_generate", False))
    )
    reveals_answer = bool(payload.get("reveals_answer", False))
    reason = str(payload.get("reason", "")).strip()
    caption = str(payload.get("caption", "")).strip()

    svg = _clean_svg(
        str(payload.get("svg", ""))
    )

    if not show_visual:
        return _safe_no_visual(
            reason or "Visual agent decided no visual was needed."
        )

    if not svg:
        return _safe_no_visual(
            "Visual agent did not return a valid SVG."
        )

    # Temporary preview: preserve answer-revealing SVG for visual inspection.
    # The disclosure gate records the finding without suppressing the image.

    return {
        "needs_visual": True,
        "visual_type": "llm_svg",
        "visual_data": {
            "svg": svg,
            "caption": caption or "AI-generated visual explanation",
        },
        "reason": reason,
        "reveals_answer": reveals_answer,
        "representation_type": str(payload.get("representation_type") or "llm_generated_visual").strip()[:80],
        "visual_variant_id": str(payload.get("visual_variant_id") or "").strip()[:120],
        "visual_summary": str(payload.get("visual_summary") or caption or "").strip()[:240],
        "matched_hint": payload.get("matched_hint") or "",
        "hint_base_answer": payload.get("hint_base_answer") or "",
        "visible_relations": [
            str(value).strip()
            for value in payload.get("visible_relations", [])
            if str(value).strip()
        ][:16] if isinstance(payload.get("visible_relations"), list) else [],
        "generated_by": "LLM Visual Drawing Agent",
    }


def _save_failed_tutor_svg(payload: Any, quality_gate: Mapping[str, Any]) -> None:
    """Record a rejected raw SVG without affecting validation or calling a model."""
    if not isinstance(payload, Mapping):
        return
    raw_svg = payload.get("svg")
    if not isinstance(raw_svg, str) or not raw_svg.strip():
        return
    record = {"original_svg": raw_svg, "quality_gate": dict(quality_gate)}
    saved_path = None
    try:
        fd, saved_path = tempfile.mkstemp(prefix="mathbridge-failed-svg-", suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(record, handle, ensure_ascii=False, indent=2)
    except Exception as exc:
        # Diagnostics must never change the tutoring outcome.
        try:
            print("[FAILED_TUTOR_SVG_SAVE_ERROR]", type(exc).__name__, flush=True)
        except Exception:
            pass
    try:
        # Keep the record retrievable from Streamlit's management logs even
        # when the deployment's temporary filesystem is not accessible.
        print("[FAILED_TUTOR_SVG_DIAGNOSTIC]", json.dumps(
            {"saved_path": saved_path, **record}, ensure_ascii=False,
        ), flush=True)
    except Exception:
        pass


def _draw_prism_layers(group, viewbox, count, height, grid=None):
    """Extrude the authored footprint; a count of N creates N regions on each visible face."""
    ns = '{http://www.w3.org/2000/svg}'
    faces = [child for child in group if child.get('data-layer-sides') != 'true'
             and child.get('data-layer-grid') != 'true']
    if len(faces) != 1 or faces[0].tag != ns+'polygon':
        raise ValueError('expected one top polygon')
    top = faces[0]
    if top.get('transform') or len(top):
        raise ValueError('unsupported footprint positioning')
    if not (1 <= count <= 200 and math.isfinite(height) and height > 0):
        raise ValueError('invalid layer count or height')
    coords = [float(token) for token in top.get('points', '').replace(',', ' ').split()]
    if len(coords) != 8 or not all(map(math.isfinite, coords)):
        raise ValueError('invalid footprint coordinates')
    corners = list(zip(coords[::2], coords[1::2]))
    x, y, width, canvas_height = viewbox
    if any(not (x <= a <= x+width and y <= b <= y+canvas_height-height) for a,b in corners):
        raise ValueError('stack outside drawing')
    edges = list(zip(corners, corners[1:]+corners[:1]))
    turns = [(bx-ax)*(cy-by)-(by-ay)*(cx-bx) for ((ax,ay),(bx,by)), (_, (cx,cy))
             in zip(edges, edges[1:]+edges[:1])]
    if not (all(v > 0 for v in turns) or all(v < 0 for v in turns)):
        raise ValueError('footprint must be convex')

    stroke = top.get('stroke', group.get('stroke', '#27364A'))
    if stroke in ('none', 'transparent'):
        stroke = '#27364A'
    paint = {'fill': top.get('fill', group.get('fill', '#DBEAFE')), 'stroke': stroke,
             'stroke-width': top.get('stroke-width', group.get('stroke-width', '1.5')),
             'stroke-linejoin': 'round'}
    sides = ElementTree.Element(ns+'g', {'data-layer-sides': 'true', **paint})
    for (ax,ay),(bx,by) in edges:
        # Downward extrusion exposes edges whose outward normal points down.
        if (bx-ax)*turns[0] >= 0:
            continue
        points = f'{ax:g},{ay:g} {bx:g},{by:g} {bx:g},{by+height:g} {ax:g},{ay+height:g}'
        ElementTree.SubElement(sides, ns+'polygon', {'points': points})
        for index in range(1, count):
            dy = height*index/count
            ElementTree.SubElement(sides, ns+'line', {
                'x1':f'{ax:g}', 'y1':f'{ay+dy:g}', 'x2':f'{bx:g}', 'y2':f'{by+dy:g}'})
    layers = [sides, top]
    if grid is not None:
        mesh = ElementTree.Element(ns+'g', {'data-layer-grid':'true', 'stroke':stroke,
                                            'stroke-width':paint['stroke-width']})
        for key, offset in (('along_first_edge', 0), ('along_second_edge', 1)):
            cells = grid.get(key) if isinstance(grid, dict) else None
            if type(cells) is not int or not 1 <= cells <= 200:
                raise ValueError('invalid footprint cell count')
            a,b,c,d = corners[offset:]+corners[:offset]
            for k in range(1, cells):
                t = k / cells
                ElementTree.SubElement(mesh, ns+'line', {
                    'x1': f'{a[0]+t*(b[0]-a[0]):g}', 'y1': f'{a[1]+t*(b[1]-a[1]):g}',
                    'x2': f'{d[0]+t*(c[0]-d[0]):g}', 'y2': f'{d[1]+t*(c[1]-d[1]):g}'})
        layers.append(mesh)
    group[:] = layers


def _complete_local_geometry(svg: str, specs: Any, diagnostics=None, *, infer_owners=True) -> tuple[str, list[str]]:
    """Complete explicitly identified geometry only; never infer meaning from paths.

    Invalid/missing metadata leaves the original image intact. Bounds here apply
    only to a proposed replacement, not to the rest of the SVG or its display.
    """
    import math
    diagnostics = diagnostics if diagnostics is not None else []
    specs = specs if isinstance(specs, list) else []
    if not specs and 'data-countable-grid' not in svg and 'data-layer-count' not in svg:
        return svg, []
    try:
        root = ElementTree.fromstring(svg)
        vx, vy, vw, vh = [float(v) for v in root.attrib['viewBox'].replace(',', ' ').split()]
        if not all(math.isfinite(v) for v in (vx, vy, vw, vh)) or min(vw, vh) <= 0:
            return svg, []
    except (ValueError, KeyError, ElementTree.ParseError):
        return svg, []
    ns = '{http://www.w3.org/2000/svg}'
    by_id = {}
    unsafe_ids = set()
    def index(node, transformed=False):
        transformed = transformed or bool(node.get('transform'))
        ident = node.get('id')
        if ident:
            by_id.setdefault(ident, []).append(node)
            if transformed:
                unsafe_ids.add(ident)
        for child in node:
            index(child, transformed)
    index(root)
    def number(d, key):
        value = d[key]
        if isinstance(value, bool):
            raise ValueError('boolean geometry')
        value = float(value)
        if not math.isfinite(value):
            raise ValueError('nonfinite geometry')
        return value
    def integer(d, key, minimum=0, maximum=200):
        value = number(d, key)
        if not value.is_integer() or not minimum <= value <= maximum:
            raise ValueError('unsupported discrete value')
        return int(value)
    def color(d):
        value = str(d.get('fill', '#4C78A8'))
        if not re.fullmatch(r'#[0-9a-fA-F]{6}', value):
            raise ValueError('unsupported color')
        return value
    def bounds(x, y, w, h):
        if w <= 0 or h <= 0 or x < vx or y < vy or x+w > vx+vw or y+h > vy+vh:
            raise ValueError('replacement outside canvas')
    # Shared whole sizes apply only to an explicitly declared comparison.
    # Do not infer relationships between unrelated figures on the same canvas.
    specs = [dict(s) if isinstance(s,dict) else s for s in specs]
    # A marked cell group also works when the Tutor has no fraction metadata
    # (e.g. a blank hundredths grid). Never infer units from chart backgrounds.
    claimed = {s.get('target_id') for s in specs if isinstance(s,dict) and isinstance(s.get('target_id'),str)}
    for ident,nodes in by_id.items():
        if infer_owners and ident not in claimed and len(nodes) == 1 and nodes[0].get('data-countable-grid') == 'true':
            specs.append({'kind':'countable_grid', 'target_id':ident})
    comparisons = {}
    for item in specs[:12]:
        if isinstance(item,dict) and isinstance(item.get('comparison_id'),str) and item['comparison_id']:
            comparisons.setdefault((item.get('kind'),item['comparison_id']),[]).append(item)
    for (kind,_), group in comparisons.items():
        try:
            if kind == 'fraction_bars':
                units=[]; heights=[]
                for item in group:
                    counts=[max(1,math.ceil(integer(b,'numerator')/integer(b,'denominator',1,100))) for b in item['bars']]
                    gap=number(item,'whole_gap'); width=number(item,'width'); height=number(item,'height')
                    if min(width,height)<=0 or gap<0: raise ValueError('invalid_shared_whole')
                    count=max(counts)
                    if count>1 and gap==0: gap=min(height*.2,width/(count*10))
                    units.append((width-(count-1)*gap)/count); heights.append(height)
                unit=min(units); height=min(heights)
                if any(item.get('whole_shape')=='square' for item in group): unit=min(unit,height)
                if unit<=0: raise ValueError('invalid_shared_whole')
                for item in group:
                    item['_shared_unit']=unit; item['_shared_height']=height
            elif kind == 'ratio_tape':
                # Only an explicit comparison ID establishes a common unit.
                # Shrink to the narrowest existing unit; never expand a row
                # into neighbouring labels or unrelated geometry.
                widths = [number(item, 'unit_width') for item in group]
                if min(widths) <= 0:
                    raise ValueError('invalid_shared_ratio_unit')
                for item in group:
                    item['_shared_ratio_unit'] = min(widths)
            elif kind == 'fraction_circle':
                radius=min(number(item,'r') for item in group)
                if radius<=0: raise ValueError('invalid_shared_radius')
                for item in group: item['r']=radius
        except (TypeError,ValueError,KeyError,OverflowError):
            diagnostics.append({'status':'skipped','kind':kind,'reason':'invalid_shared_whole_metadata'})
    # Run label placement after geometry; a moved ball must not invalidate
    # an earlier label repair. Preserve order within each phase.
    label_kinds={'label_box_fit','label_circle_clearance','label_object_clearance'}
    specs=sorted(specs[:12],key=lambda item: (2 if item.get('kind') in label_kinds else 1 if item.get('kind')=='object_frame_fit' else 0) if isinstance(item,dict) else 0)
    object_boxes = {}
    actions = []
    for group in root.iter(ns+'g'):
        if not infer_owners or group.get('data-layer-count') is None or group.get('id') in claimed:
            continue
        try:
            _draw_prism_layers(group, (vx, vy, vw, vh), int(group.get('data-layer-count')),
                               number(group.attrib, 'data-stack-height'))
        except (KeyError, ValueError, OverflowError) as exc:
            diagnostics.append({'kind': 'prism_layers', 'status': 'invalid', 'reason': str(exc)})
        else:
            actions.append('prism_layers')
    used = set()
    for spec in specs:
        if not isinstance(spec, dict):
            diagnostics.append({"status": "skipped", "reason": "metadata_not_object"})
            continue
        ident = spec.get('target_id')
        kind = spec.get('kind')
        record = {"kind": kind, "target_id": ident, "status": "skipped", "reason": "unsupported_or_invalid_metadata"}
        diagnostics.append(record)
        if kind == 'triangle_marks':
            nodes = by_id.get(ident, []) if isinstance(ident, str) else []
            try:
                if len(nodes) != 1 or ident in unsafe_ids:
                    raise ValueError('missing or transformed triangle group')
                from ai.visuals.triangle_marks import complete_triangle
                node = nodes[0]
                if node.tag == ns+'polygon' and (spec.get('construction') or 'from_vertices') == 'from_vertices':
                    # Keep the polygon ID and arithmetic bindings on the
                    # polygon. Wrapping must not transfer them to a group.
                    import copy
                    group=ElementTree.Element(ns+'g',{'id':ident+'-marks'})
                    group.append(copy.deepcopy(node))
                    complete_triangle(group, spec, (vx,vy,vw,vh))
                    group.attrib.pop('id')
                    parent=next((p for p in root.iter() if node in list(p)),None)
                    if parent is None:raise ValueError('triangle owner has no parent')
                    at=list(parent).index(node);parent.remove(node);parent.insert(at,group)
                    by_id[ident]=[group.find(ns+'polygon')]
                elif node.tag == ns+'g':
                    complete_triangle(node, spec, (vx,vy,vw,vh))
                else:
                    raise ValueError('triangle requires a group or matching measured polygon')
                actions.append('triangle_marks')
                record.update(status='applied', reason='vertex_grounded_marks')
            except (ValueError, KeyError, TypeError, OverflowError) as exc:
                record.update(status='invalid', reason=str(exc))
            continue
        if kind == 'prism_layers':
            nodes = by_id.get(ident, []) if isinstance(ident, str) else []
            try:
                if len(nodes) != 1 or nodes[0].tag != ns+'g' or ident in unsafe_ids:
                    raise ValueError('missing or transformed layer group')
                _draw_prism_layers(nodes[0], (vx,vy,vw,vh), integer(spec, 'count', 1),
                                   number(spec, 'height'), spec.get('top_grid'))
                actions.append('prism_layers')
                record.update(status='applied', reason='counted_solid')
            except (ValueError, KeyError, TypeError, OverflowError) as exc:
                record.update(status='invalid', reason=str(exc))
            continue
        if kind == 'coordinate_points':
            # Roll back coordinate reconstruction: retain the Tutor SVG as drawn.
            record.update(status='unchanged', reason='coordinate_repair_disabled_preserve_original')
            continue
        if not isinstance(ident, str) or (ident in used and kind not in label_kinds) or ident in unsafe_ids:
            record['reason'] = 'missing_duplicate_or_transformed_target'
            continue
        nodes = by_id.get(ident, [])
        if kind in {'fraction_grid', 'countable_grid'}:
            # Both types own a lattice of rectangular cells; only fraction_grid
            # carries the arithmetic contract for changing their number or fills.
            try:
                if len(nodes) != 1 or nodes[0].tag.rsplit('}', 1)[-1] != 'g':
                    raise ValueError('missing_or_duplicate_grid_group')
                target = nodes[0]
                # Only a dedicated, plain cell group is owned by this repair.
                # Derive its envelope from real cells, not model-generated IDs.
                cells = list(target)
                if (not cells or len(cells) > 1000 or set(target.attrib) - {'id','data-countable-grid','stroke','stroke-width','stroke-opacity'} or any(
                    el.tag.rsplit('}', 1)[-1] != 'rect' or len(el)
                    or any(a in el.attrib for a in ('style','class','transform','rx','ry'))
                    for el in cells)):
                    raise ValueError('grid_contains_unowned_content')
                boxes = [tuple(number(el.attrib,k) for k in ('x','y','width','height')) for el in cells]
                if any(min(w,h)<=0 for x,y,w,h in boxes):
                    raise ValueError('invalid_cell_size')
                x=min(b[0] for b in boxes); y=min(b[1] for b in boxes)
                right=max(a+c for a,b,c,d0 in boxes); bottom=max(b+d0 for a,b,c,d0 in boxes)
                # Require a complete regular observed lattice before recovering
                # from a missing/wrong ID list or a wrong row/column count.
                xs=sorted(set(b[0] for b in boxes)); ys=sorted(set(b[1] for b in boxes))
                cw,ch=boxes[0][2:]
                # Decimal SVG coordinates can round a repeating cell width and
                # compensate in the final cell. Accept only subpixel numerical
                # precision differences, then let this same owned constructor
                # rebuild an exact lattice from the observed whole envelope.
                exact_lattice=(all(math.isclose(b[2],cw) and math.isclose(b[3],ch) for b in boxes)
                    and all(math.isclose(b-a,cw) for a,b in zip(xs,xs[1:]))
                    and all(math.isclose(b-a,ch) for a,b in zip(ys,ys[1:])))
                def lattice_close(a,b):return math.isclose(a,b,rel_tol=1e-4,abs_tol=1e-6) and abs(a-b)<=.01
                if (len(boxes)!=len(xs)*len(ys) or len(set((b[0],b[1]) for b in boxes))!=len(boxes)
                    or any(not lattice_close(b[2],cw) or not lattice_close(b[3],ch) for b in boxes)
                    or any(not lattice_close(b-a,cw) for a,b in zip(xs,xs[1:]))
                    or any(not lattice_close(b-a,ch) for a,b in zip(ys,ys[1:]))):
                    raise ValueError('ambiguous_grid_geometry')
                cells_changed = False
                if kind == 'fraction_grid':
                    n = integer(spec, 'numerator')
                    d = integer(spec, 'denominator', 1, 200)
                    rows = integer(spec, 'rows', 1, 100)
                    columns = integer(spec, 'columns', 1, 100)
                    total = rows * columns
                    if total > 1000 or n > d:
                        raise ValueError('unsupported_grid_fraction')
                    shaded, remainder = divmod(total * n, d)
                    if remainder:
                        raise ValueError('fraction_not_representable_by_whole_cells')
                    # Compare resolved solid colours, not their spelling. The SVG
                    # may use CSS names, short hex, RGB or HSL for the same paint.
                    # Keep this normalization scoped to fraction grids; contextual
                    # paints (url/var/currentColor) cannot be inferred here.
                    from PIL import ImageColor
                    def grid_color(value):
                        try:
                            rgba = ImageColor.getcolor(str(value).strip(), 'RGBA')
                        except (ValueError, TypeError) as exc:
                            raise ValueError('unsupported_grid_color') from exc
                        channels = rgba[:3] if rgba[3] == 255 else rgba
                        return '#' + ''.join(f'{channel:02x}' for channel in channels)
                    fill = grid_color(spec['fill'])
                    empty = grid_color(spec['empty_fill'])
                    if fill == empty:
                        raise ValueError('indistinguishable_grid_fills')
                    paints = [grid_color(el.get('fill', 'black')) for el in cells]
                    # A correct bar and a correct multi-row grid may have the same
                    # area fraction. Keep the actual layout when all units agree.
                    if (not exact_lattice or len(cells) != total or
                        paints.count(fill.lower()) != shaded or paints.count(empty.lower()) != total-shaded):
                        cw=(right-x)/columns; ch=(bottom-y)/rows
                        rebuilt=[]
                        for i in range(total):
                            attrs={'x':str(x+(i%columns)*cw),'y':str(y+(i//columns)*ch),
                                   'width':str(cw),'height':str(ch),'fill':fill if i<shaded else empty}
                            for key in ('stroke','stroke-width','stroke-opacity'):
                                if key in cells[0].attrib: attrs[key]=cells[0].get(key)
                            rebuilt.append(ElementTree.Element(ns+'rect',attrs))
                        cells=rebuilt
                        cells_changed=True
                    record.update(shaded_cells=shaded, total_cells=total)

                # Keep visible authored borders. Size a missing border against
                # the cell itself so it does not consume a narrow partition.
                width = min(1.5, min(cw,ch) / 6)
                def rgb(paint):
                    if paint in ('white','black'):
                        return (255,255,255) if paint == 'white' else (0,0,0)
                    if not re.fullmatch(r'#(?:[0-9a-f]{3}|[0-9a-f]{6})',paint):
                        return None
                    digits = paint[1:]
                    if len(digits)==3:
                        digits=''.join(c*2 for c in digits)
                    return bytes.fromhex(digits)

                borders = []
                for cell in cells:
                    stroke = cell.get('stroke', target.get('stroke','none')).lower().strip()
                    fill = cell.get('fill','black').lower().strip()
                    fill_rgb = rgb(fill)
                    stroke_rgb = rgb(stroke)
                    visible_color = stroke not in ('none','transparent',fill) and not (
                        fill_rgb and stroke_rgb and max(abs(x-y) for x,y in zip(fill_rgb,stroke_rgb)) < 32)
                    if (visible_color and number({'v':cell.get('stroke-width',target.get('stroke-width','1'))},'v') >= width/2
                        and number({'v':cell.get('stroke-opacity',target.get('stroke-opacity','1'))},'v') >= .35):
                        continue
                    dark = fill in ('navy','blue','purple')
                    if fill_rgb is not None:
                        r,g,b = fill_rgb
                        dark = .299*r + .587*g + .114*b < 120
                    borders.append((cell,'#FFFFFF' if dark else '#27364A'))
                if not (cells_changed or borders):
                    record.update(status='unchanged',reason='grid_partitions_already_visible')
                    continue
                for cell,stroke in borders:
                    cell.set('stroke',stroke)
                    cell.set('stroke-width',f'{width:g}')
                    cell.set('stroke-opacity','1')
                if cells_changed:
                    target[:] = cells
                pad = width
                # Extend the SVG viewport only when the recovered grid extends
                # outside it; never squeeze cells or remove a row to make it fit.
                pad=max(pad,1.0)
                nx=min(vx,x-pad); ny=min(vy,y-pad)
                nr=max(vx+vw,right+pad); nb=max(vy+vh,bottom+pad)
                if (nx,ny,nr-nx,nb-ny)!=(vx,vy,vw,vh):
                    vx,vy,vw,vh=nx,ny,nr-nx,nb-ny
                    root.set('viewBox',f'{vx:g} {vy:g} {vw:g} {vh:g}')
                by_id.clear(); unsafe_ids.clear(); index(root)
                used.add(ident); actions.append(f'{kind}:{ident}')
                record.update(status='applied',reason='grid_structure_and_fills_reconciled' if cells_changed
                              else 'grid_cell_borders_completed', outlined_cells=len(borders))
            except (TypeError, ValueError, KeyError, OverflowError) as exc:
                record['reason'] = str(exc)
            continue
        if kind in {'object_slot_layout', 'object_frame_fit', 'label_object_clearance'}:
            # Explicit ownership and conservative bounds come from the same Tutor
            # response. Never classify a path or infer a mathematical unit here.
            try:
                def rect(data):
                    values=tuple(number(data,k) for k in ('x','y','width','height'))
                    if min(values[2:])<=0: raise ValueError('invalid_object_box')
                    return values
                def one(node_id, tag):
                    matches=by_id.get(node_id,[])
                    if len(matches)!=1 or node_id in unsafe_ids:
                        raise ValueError('missing_duplicate_or_transformed_object')
                    node=matches[0]
                    if node.tag.rsplit('}',1)[-1]!=tag or any(k in node.attrib for k in ('style','class','transform')):
                        raise ValueError('unsupported_object_positioning')
                    return node
                def inside(box,region):
                    x,y,w,h=box; rx,ry,rw,rh=region
                    return rx<=x and ry<=y and x+w<=rx+rw and y+h<=ry+rh
                def overlap(a,b,gap=0):
                    x,y,w,h=a; xx,yy,ww,hh=b
                    return x<xx+ww+gap and xx<x+w+gap and y<yy+hh+gap and yy<y+h+gap
                def objects(entries):
                    if not isinstance(entries,list) or not 1<=len(entries)<=100:
                        raise ValueError('missing_object_bounds')
                    result=[]; ids=set()
                    for entry in entries:
                        oid=entry['id']
                        if not isinstance(oid,str) or oid in ids: raise ValueError('duplicate_object_bounds')
                        ids.add(oid)
                        obj=one(oid,'g')
                        if oid not in object_boxes and any(n.tag.rsplit('}',1)[-1] not in {'g','path','rect','circle','ellipse','line','polygon','polyline'} or any(k in n.attrib for k in ('transform','style','class','clip-path','mask','filter')) for n in obj.iter()):
                            raise ValueError('unsupported_object_contents')
                        result.append((obj,object_boxes.get(oid,rect(entry['box'])),entry))
                    return result
                if kind=='object_slot_layout':
                    owner=one(ident,'g')
                    if spec.get('meaning')!='counted_same_unit': raise ValueError('object_scale_not_count_semantics')
                    entries=objects(spec['objects'])
                    if len(entries)!=integer(spec,'count',1,100): raise ValueError('object_count_mismatch')
                    if {id(n) for n in owner} != {id(n) for n,_,_ in entries}:
                        raise ValueError('object_owner_mismatch')
                    slots=[rect(e['slot']) for _,_,e in entries]
                    gap=number(spec,'clearance')
                    if gap<0: raise ValueError('negative_clearance')
                    for i,slot in enumerate(slots):
                        bounds(*slot)
                        if any(overlap(slot,other,gap) for other in slots[:i]): raise ValueError('object_slots_overlap')
                    # One common width; each silhouette retains its own aspect ratio.
                    # Never enlarge an object simply to fill available space.
                    width=min(min(b[2],s[2],s[3]*b[2]/b[3]) for (_,b,_),s in zip(entries,slots))
                    pending=[]
                    for (obj,box,entry),slot in zip(entries,slots):
                        x,y,w,h=box; sx,sy,sw,sh=slot
                        scale=width/w; nw,nh=w*scale,h*scale
                        # Preserve a correct placement instead of recentering every
                        # object whenever metadata is present. Clamp only the
                        # offending extent to its explicit, disjoint slot; keep
                        # the full silhouette together and never change counts.
                        nx=min(max(x,sx),sx+sw-nw)
                        ny=min(max(y,sy),sy+sh-nh)
                        pending.append((obj,box,(nx,ny,nw,nh),scale))
                    for obj,box,new,scale in pending:
                        if all(abs(a-b)<1e-6 for a,b in zip(box,new)): continue
                        # Transform only the object's children; preserve identity and
                        # artwork, never replace themed drawings with generic balls.
                        wrapper=ElementTree.Element(ns+'g',{'transform':f'translate({new[0]:.12g} {new[1]:.12g}) scale({scale:.12g}) translate({-box[0]:.12g} {-box[1]:.12g})'})
                        wrapper.extend(list(obj));obj[:]=[wrapper]
                        object_boxes[obj.get('id')]=new
                    changed=any(any(abs(a-b)>1e-6 for a,b in zip(box,new)) for _,box,new,_ in pending)
                    record.update(status='applied' if changed else 'unchanged',reason='same_unit_objects_fitted_to_slots')
                elif kind=='object_frame_fit':
                    frame=one(ident,'rect')
                    if spec.get('role')!='decorative_group_frame': raise ValueError('frame_is_not_decorative')
                    entries=objects(spec['objects'])
                    pad=number(spec,'padding'); region=rect(spec['reserved_region']);bounds(*region)
                    if pad<0: raise ValueError('negative_padding')
                    left=min(b[0] for _,b,_ in entries)-pad;top=min(b[1] for _,b,_ in entries)-pad
                    right=max(b[0]+b[2] for _,b,_ in entries)+pad;bottom=max(b[1]+b[3] for _,b,_ in entries)+pad
                    old=rect(frame.attrib)
                    desired=(min(left,old[0]),min(top,old[1]),max(right,old[0]+old[2])-min(left,old[0]),max(bottom,old[1]+old[3])-min(top,old[1]))
                    if not inside(desired,region): raise ValueError('frame_has_no_reserved_space')
                    changed=desired!=old
                    for key,value in zip(('x','y','width','height'),desired): frame.set(key,str(value))
                    record.update(status='applied' if changed else 'unchanged',reason='decorative_frame_encloses_objects')
                else:
                    label=one(ident,'text')
                    if len(label) or any(k in label.attrib for k in ('rotate','dx','dy')): raise ValueError('unsupported_text_positioning')
                    box=rect(json.loads(label.get('data-local-label-box')) if label.get('data-local-label-box') else spec['label_box'])
                    region=rect(spec['move_region']);bounds(*region)
                    entries=objects(spec['objects']);gap=number(spec,'clearance')
                    if gap<0: raise ValueError('negative_clearance')
                    x,y,w,h=box;rx,ry,rw,rh=region
                    if w>rw or h>rh: raise ValueError('label_requires_box_fit_first')
                    xs=[x,rx,rx+rw-w];ys=[y,ry,ry+rh-h]
                    for _,(bx,by,bw,bh),_ in entries:
                        xs.extend([bx-gap-w,bx+bw+gap]);ys.extend([by-gap-h,by+bh+gap])
                    candidates=[(xx,yy,w,h) for xx in xs for yy in ys]
                    candidates.sort(key=lambda b:(b[0]-x)**2+(b[1]-y)**2)
                    dest=next((b for b in candidates if inside(b,region) and not any(overlap(b,ob,gap) for _,ob,_ in entries)),None)
                    if dest is None: raise ValueError('no_local_object_clearance_position')
                    ox,oy=number(label.attrib,'x'),number(label.attrib,'y')
                    changed=dest!=box
                    label.set('x',str(ox+dest[0]-x));label.set('y',str(oy+dest[1]-y))
                    label.set('data-local-label-box',json.dumps(dict(zip(('x','y','width','height'),dest))))
                    record.update(status='applied' if changed else 'unchanged',reason='label_clears_complete_objects')
                if changed:
                    actions.append(f'{kind}:{ident}');used.add(ident)
            except (TypeError,ValueError,KeyError,OverflowError) as exc:
                record.update(status='skipped',reason=str(exc))
            continue
        if kind == 'label_box_fit':
            # The model supplies measured/conservative bounds and reserved space;
            # no character-count guesses or global layout changes.
            try:
                if len(nodes) != 1 or nodes[0].tag.rsplit('}', 1)[-1] != 'text':
                    raise ValueError('label_target_not_unique_text')
                label = nodes[0]
                if len(label) or any(k in label.attrib for k in ('style', 'class', 'rotate', 'dx', 'dy')):
                    raise ValueError('unsupported_text_positioning')
                box = json.loads(label.get('data-local-label-box')) if label.get('data-local-label-box') else spec['label_box']
                x,y,w,h = (number(box,k) for k in ('x','y','width','height'))
                rx,ry,rw,rh = (number(spec['move_region'],k) for k in ('x','y','width','height'))
                rr=min(rx+rw,vx+vw); rb=min(ry+rh,vy+vh)
                rx=max(rx,vx); ry=max(ry,vy); rw=rr-rx; rh=rb-ry
                bounds(rx,ry,rw,rh)
                if min(w,h) <= 0:
                    raise ValueError('invalid_label_box')
                ox,oy = number(label.attrib,'x'),number(label.attrib,'y')
                if rx<=x and ry<=y and x+w<=rx+rw and y+h<=ry+rh:
                    record.update(status='unchanged',reason='label_fits_reserved_region')
                    continue
                lines = None
                if w>rw or h>rh:
                    lines = spec['wrap_lines']
                    line_height = number(spec,'line_height')
                    if not isinstance(lines,list) or not 1<=len(lines)<=12 or line_height<=0:
                        raise ValueError('invalid_wrap_lines')
                    if ' '.join(' '.join(str(a['text']) for a in lines).split()) != ' '.join((label.text or '').split()):
                        raise ValueError('wrap_changes_label_text')
                    widths=[number(a,'width') for a in lines]
                    if min(widths)<=0:
                        raise ValueError('invalid_line_width')
                    w=max(widths);h=h+(len(lines)-1)*line_height
                    if w>rw or h>rh:
                        raise ValueError('wrapped_label_does_not_fit')
                xx=min(max(x,rx),rx+rw-w);yy=min(max(y,ry),ry+rh-h)
                nx,ny=ox+xx-x,oy+yy-y
                if lines is not None:
                    anchor=label.get('text-anchor','start')
                    if anchor not in ('start','middle','end'):
                        raise ValueError('unsupported_text_anchor')
                    nx=xx+({'start':0,'middle':w/2,'end':w}[anchor])
                    label.text=None
                    for i,line in enumerate(lines):
                        child=ElementTree.SubElement(label,ns+'tspan',{'x':str(nx),'y':str(ny+i*line_height)})
                        child.text=str(line['text'])
                label.set('x',str(nx));label.set('y',str(ny))
                label.set('data-local-label-box',json.dumps(dict(x=xx,y=yy,width=w,height=h)))
                used.add(ident);actions.append(f'{kind}:{ident}')
                record.update(status='applied',reason='label_wrapped' if lines else 'label_moved_inside_region')
            except (TypeError, ValueError, KeyError, OverflowError) as exc:
                record['reason']=str(exc)
            continue
        # A conservative layout box is supplied in SVG user units. We do not infer
        # text bounds from character counts or move unrelated labels.
        if kind == 'label_circle_clearance':
            try:
                if len(nodes) != 1 or nodes[0].tag.rsplit('}', 1)[-1] != 'text':
                    raise ValueError('label_target_not_unique_text')
                label = nodes[0]
                if len(label) or any(k in label.attrib for k in ('style', 'transform', 'rotate', 'dx', 'dy')):
                    raise ValueError('unsupported_text_positioning')
                box = json.loads(label.get('data-local-label-box')) if label.get('data-local-label-box') else spec['label_box']
                x, y, w, h = (number(box, k) for k in ('x', 'y', 'width', 'height'))
                if min(w,h)<=0:
                    raise ValueError('invalid_label_box')
                region=spec['move_region']
                rx,ry,rw,rh=(number(region,k) for k in ('x','y','width','height'))
                rr=min(rx+rw,vx+vw); rb=min(ry+rh,vy+vh)
                rx=max(rx,vx); ry=max(ry,vy); rw=rr-rx; rh=rb-ry
                bounds(rx,ry,rw,rh)
                ox, oy = number(label.attrib, 'x'), number(label.attrib, 'y')
                gap = number(spec, 'clearance')
                if gap < 0:
                    raise ValueError('negative_clearance')
                circles = []
                for circle_id in spec['circle_ids']:
                    matches = by_id.get(circle_id, [])
                    if circle_id in unsafe_ids or len(matches) != 1 or matches[0].tag.rsplit('}', 1)[-1] != 'circle':
                        raise ValueError('circle_target_not_unique_or_transformed')
                    node = matches[0]
                    if node.get('style'):
                        raise ValueError('unsupported_circle_style')
                    cx, cy, r = (number(node.attrib, k) for k in ('cx', 'cy', 'r'))
                    if r <= 0:
                        raise ValueError('invalid_radius')
                    stroke = float(node.get('stroke-width', '1'))
                    if not math.isfinite(stroke) or stroke < 0:
                        raise ValueError('invalid_stroke')
                    circles.append((cx, cy, r + stroke / 2 + gap))
                if not circles:
                    raise ValueError('missing_circle_targets')
                def hits(xx, yy):
                    return any((cx-max(xx,min(cx,xx+w)))**2 + (cy-max(yy,min(cy,yy+h)))**2 < r*r for cx,cy,r in circles)
                if not hits(x,y) and rx<=x and ry<=y and x+w<=rx+rw and y+h<=ry+rh:
                    record.update(status='unchanged', reason='no_label_circle_collision')
                    continue
                # Search the nearest axis-aligned displacement that clears all
                # explicitly named circles and remains in the supplied canvas.
                candidates = [(min(max(x,rx),rx+rw-w),min(max(y,ry),ry+rh-h))]
                for cx,cy,r in circles:
                    candidates.extend([(cx-r-w,y),(cx+r,y),(x,cy-r-h),(x,cy+r)])
                candidates=[(min(max(xx,rx),rx+rw-w),min(max(yy,ry),ry+rh-h)) for xx,yy in candidates]
                candidates.sort(key=lambda p:(p[0]-x)**2+(p[1]-y)**2)
                dest = next(((xx,yy) for xx,yy in candidates if rx<=xx and ry<=yy and xx+w<=rx+rw and yy+h<=ry+rh and not hits(xx,yy)),None)
                if dest is None:
                    raise ValueError('no_local_clearance_position')
                label.set('x',str(ox+dest[0]-x)); label.set('y',str(oy+dest[1]-y))
                label.set('data-local-label-box',json.dumps(dict(x=dest[0],y=dest[1],width=w,height=h)))
                used.add(ident); actions.append(f'{kind}:{ident}')
                record.update(status='applied',reason='label_moved')
            except (TypeError, ValueError, KeyError, OverflowError) as exc:
                record['reason'] = str(exc)
            continue
        if kind == 'number_line_ticks':
            try:
                def plain_node(node_id, tag):
                    matches = by_id.get(node_id, [])
                    if node_id in unsafe_ids or len(matches) != 1:
                        raise ValueError('missing_duplicate_or_transformed_scale_element')
                    node = matches[0]
                    if node.tag.rsplit('}', 1)[-1] != tag or any(
                        key in node.attrib for key in ('style', 'class', 'transform', 'dx', 'dy', 'rotate')
                    ) or len(node):
                        raise ValueError('unsupported_scale_element')
                    return node
                baseline = plain_node(ident, 'line')
                left, right = number(baseline.attrib, 'x1'), number(baseline.attrib, 'x2')
                yy = number(baseline.attrib, 'y1')
                lo, hi = number(spec, 'minimum'), number(spec, 'maximum')
                if right <= left or hi <= lo or yy != number(baseline.attrib, 'y2'):
                    raise ValueError('invalid_horizontal_scale')
                if not (vx <= left < right <= vx+vw and vy <= yy <= vy+vh):
                    raise ValueError('scale_outside_canvas')
                ticks = spec['ticks']
                if not isinstance(ticks, list) or not 2 <= len(ticks) <= 100:
                    raise ValueError('invalid_scale_ticks')
                changes = []
                seen = {ident}
                for tick in ticks:
                    value = number(tick, 'value')
                    if not lo <= value <= hi:
                        raise ValueError('tick_outside_declared_scale')
                    xx = left + (value-lo)/(hi-lo)*(right-left)
                    label = plain_node(tick['label_id'], 'text')
                    if label.get('text-anchor') != 'middle' or number({'v': label.text}, 'v') != value:
                        raise ValueError('label_value_or_alignment_mismatch')
                    number(label.attrib, 'x'); number(label.attrib, 'y')
                    connectors = tick.get('connector_ids', [])
                    if not isinstance(connectors, list) or len(connectors) > 12:
                        raise ValueError('invalid_scale_connectors')
                    ids = [tick['tick_id'], tick['label_id']] + connectors
                    if any(not isinstance(key, str) or key in seen for key in ids) or len(set(ids)) != len(ids):
                        raise ValueError('duplicate_scale_element')
                    seen.update(ids)
                    for line_id in [tick['tick_id']] + connectors:
                        line = plain_node(line_id, 'line')
                        x1, x2 = number(line.attrib, 'x1'), number(line.attrib, 'x2')
                        y1, y2 = number(line.attrib, 'y1'), number(line.attrib, 'y2')
                        if x1 != x2 or y1 == y2:
                            raise ValueError('nonvertical_tick_or_connector')
                        if line_id == tick['tick_id'] and not min(y1,y2) <= yy <= max(y1,y2):
                            raise ValueError('tick_does_not_cross_baseline')
                        changes.extend([(line, 'x1', xx), (line, 'x2', xx)])
                    changes.append((label, 'x', xx))
                # Validate the entire descriptor before changing any elements.
                changed = False
                for node, attr, value in changes:
                    if not math.isclose(float(node.get(attr)), value, abs_tol=1e-6):
                        node.set(attr, f'{value:.12g}')
                        changed = True
                used.add(ident)
                if changed:
                    actions.append(f'{kind}:{ident}')
                    record.update(status='applied', reason='numeric_tick_positions_aligned')
                else:
                    record.update(status='unchanged', reason='tick_positions_already_correct')
            except (TypeError, ValueError, KeyError, OverflowError) as exc:
                record['reason'] = str(exc)
            continue
        if kind in {'sector_leader', 'edge_alignment'}:
            # The Tutor supplies ownership, not guessed numeric endpoints.
            # Derive the corrected endpoints from the actual referenced shape.
            try:
                def plain(node_id, tag):
                    matches = by_id.get(node_id, [])
                    if len(matches) != 1 or node_id in unsafe_ids:
                        raise ValueError('missing_duplicate_or_transformed_reference')
                    el = matches[0]
                    if el.tag.rsplit('}', 1)[-1] != tag or any(
                        key in el.attrib for key in ('style', 'class', 'transform')):
                        raise ValueError('unsupported_reference_geometry')
                    return el
                line = plain(ident, 'line')
                old = [number(line.attrib, k) for k in ('x1','y1','x2','y2')]
                if kind == 'edge_alignment':
                    polygon = plain(spec['polygon_id'], 'polygon')
                    tokens = polygon.get('points', '').replace(',', ' ').split()
                    values = [number({'v': v}, 'v') for v in tokens]
                    if len(values) < 6 or len(values) % 2:
                        raise ValueError('invalid_polygon_points')
                    points = list(zip(values[::2], values[1::2]))
                    edge = integer(spec, 'edge_index', 0, len(points)-1)
                    a, b = points[edge], points[(edge+1) % len(points)]
                    if a == b:
                        raise ValueError('zero_length_edge')
                    desired = [*a, *b]
                else:
                    wedge = plain(spec['sector_id'], 'path')
                    # Only a simple circular wedge M center L start A ... end Z.
                    # Reject compound paths, ellipses and ambiguous arc geometry.
                    token_pattern = r'[MLAZ]|[-+]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][-+]?\d+)?'
                    path = wedge.get('d', '')
                    if re.sub(token_pattern, '', path).strip(' ,\t\r\n'):
                        raise ValueError('unsupported_sector_path')
                    tokens = re.findall(token_pattern, path)
                    if len(tokens) != 15 or [tokens[i] for i in (0,3,6,14)] != ['M','L','A','Z']:
                        raise ValueError('unsupported_sector_path')
                    vals = [number({'v':tokens[i]}, 'v') for i in (1,2,4,5,7,8,9,10,11,12,13)]
                    cx,cy,sx,sy,rx,ry,rotation,large,sweep,ex,ey = vals
                    if rx <= 0 or not math.isclose(rx,ry) or rotation != 0 or large not in (0,1) or sweep not in (0,1):
                        raise ValueError('unsupported_sector_arc')
                    tolerance = max(1e-4, rx*0.002)
                    if any(abs(math.hypot(x-cx,y-cy)-rx)>tolerance for x,y in ((sx,sy),(ex,ey))):
                        raise ValueError('sector_center_radius_mismatch')
                    start = math.atan2(sy-cy,sx-cx)
                    end = math.atan2(ey-cy,ex-cx)
                    span = (end-start) % (2*math.pi) if sweep else (start-end) % (2*math.pi)
                    if span < 1e-6 or (span > math.pi+0.002) != bool(large) and abs(span-math.pi)>0.002:
                        raise ValueError('sector_arc_flags_mismatch')
                    angle = start + (1 if sweep else -1)*span/2
                    endpoint = integer(spec, 'sector_endpoint', 1, 2)
                    desired = old[:]
                    desired[(endpoint-1)*2:(endpoint-1)*2+2] = [cx+rx*math.cos(angle), cy+rx*math.sin(angle)]
                if not all(vx <= desired[i] <= vx+vw and vy <= desired[i+1] <= vy+vh for i in (0,2)):
                    raise ValueError('reference_outside_canvas')
                changed = any(not math.isclose(a,b,abs_tol=1e-5) for a,b in zip(old,desired))
                if changed:
                    for key,value in zip(('x1','y1','x2','y2'),desired):
                        line.set(key, f'{value:.12g}')
                    actions.append(f'{kind}:{ident}'); used.add(ident)
                record.update(status='applied' if changed else 'unchanged', reason='endpoints_bound_to_owned_shape')
            except (TypeError,ValueError,KeyError,OverflowError) as exc:
                record['reason'] = str(exc)
            continue
        if len(nodes) != 1 or nodes[0].tag.rsplit('}', 1)[-1] != 'g':
            record['reason'] = 'target_not_unique_group'
            continue
        target = nodes[0]
        # Preserve labels and unsupported styled groups rather than deleting them.
        owns_frame = kind == 'coordinate_points' and spec.get('owns_frame') is True
        if any(n.tag.rsplit('}', 1)[-1] in ({'use', 'image'} if owns_frame else {'text', 'use', 'image'}) for n in target.iter()):
            record['reason'] = 'group_contains_unowned_content'
            continue
        # Plain inherited paint does not change ownership or coordinates. These
        # attributes caused the real fraction-circle repair to be skipped.
        paint_keys = {'stroke', 'stroke-width', 'stroke-linecap', 'stroke-linejoin'}
        allowed = {'id'} | (paint_keys if kind == 'fraction_circle' else set())
        if kind == 'count_circles':
            allowed.add('data-mathbridge-counted-circles')
        if any(k not in allowed for k in target.attrib):
            record['reason'] = 'group_has_style_or_other_attributes'
            continue
        children = []
        def add(tag, **attrs):
            el = ElementTree.Element(ns+tag, {k.replace('_','-'):str(v) for k,v in attrs.items()})
            children.append(el)
            return el
        try:
            kind = spec.get('kind')
            if kind == 'fraction_circle':
                from ai.visuals.fraction_geometry import repair_fraction_circle
                changed = repair_fraction_circle(target, spec)
                if changed:
                    actions.append(f'{kind}:{ident}')
                    used.add(ident)
                record.update(status='applied' if changed else 'unchanged', reason='circular_fraction_geometry')
                continue
            elif kind == 'ratio_tape':
                x,y,u,h,gap=(number(spec,k) for k in ('x','y','unit_width','height','gap'))
                if min(u,h) <= 0 or gap < 0:
                    continue
                rows=spec['rows']
                if not isinstance(rows,list) or not 1 <= len(rows) <= 4:
                    continue
                if len(target):
                    unit = spec.get('_shared_ratio_unit', u)
                    cells = list(target)
                    counts = [integer(row,'count',1,100) for row in rows]
                    # A row can expose each equal unit or one continuous bar
                    # spanning its declared number of units. Both share the
                    # same mathematical unit; preserve the chosen depiction.
                    aggregate = len(cells)==len(rows) and len(cells)!=sum(counts)
                    if (len(cells) != sum(counts) and not aggregate) or any(
                        el.tag.rsplit('}',1)[-1] != 'rect' or len(el)
                        or any(k in el.attrib for k in ('transform','style','class','clip-path','mask','filter'))
                        for el in cells):
                        raise ValueError('shared_ratio_requires_owned_rectangles')
                    proposed = []; offset = 0
                    for row, count in enumerate(counts):
                        size=1 if aggregate else count
                        row_cells = cells[offset:offset+size]; offset += size
                        multiplicity=count if aggregate else 1
                        actual_unit = number(row_cells[0].attrib,'width')
                        if not (math.isclose(actual_unit,u*multiplicity) or math.isclose(actual_unit,unit*multiplicity)):
                            raise ValueError('ratio_unit_metadata_mismatch')
                        row_x=number(row_cells[0].attrib,'x');row_y=number(row_cells[0].attrib,'y')
                        cell_gap=(number(row_cells[1].attrib,'x')-row_x-actual_unit) if size>1 else 0
                        if cell_gap < -1e-6:raise ValueError('overlapping_ratio_units')
                        for i, el in enumerate(row_cells):
                            if not all(math.isclose(number(el.attrib,k),v) for k,v in
                                       (('x',row_x+i*(actual_unit+cell_gap)),('y',row_y),('width',actual_unit),('height',h))):
                                raise ValueError('ambiguous_ratio_row_geometry')
                            proposed.append((el,row_x+i*(unit*multiplicity+cell_gap),unit*multiplicity))
                    changed=[]
                    for el,left,width in proposed:
                        if not math.isclose(number(el.attrib,'x'),left) or not math.isclose(number(el.attrib,'width'),width):
                            el.set('x',f'{left:.12g}'); el.set('width',f'{width:.12g}'); changed.append(el)
                    if changed:
                        actions.append(f'{kind}:{ident}'); used.add(ident)
                    record.update(status='applied' if changed else 'unchanged',
                                  reason='shared_ratio_unit_width', unit_width=unit)
                    continue
                # An empty owned group requests construction, not adjustment
                # of existing cells. Apply the same declared shared unit in
                # both paths, preserving the authored layout and row colours.
                u = spec.get('_shared_ratio_unit', u)
                for row, data in enumerate(rows):
                    count=integer(data,'count',1,100);fill=color(data);yy=y+row*(h+gap)
                    bounds(x-2,yy-2,count*u+4,h+4)
                    for i in range(count):
                        add('rect',x=x+i*u,y=yy,width=u,height=h,fill=fill,stroke='#2D3748',stroke_width=2)
            elif kind == 'count_circles':
                x,y,r,gap=(number(spec,k) for k in ('x','y','r','gap'))
                count=integer(spec,'count'); cols=integer(spec,'columns',1,100);fill=color(spec)
                if r <= 0 or gap < 0:
                    continue
                actual = [el for el in target.iter() if el.tag.rsplit('}',1)[-1]=='circle']
                if len(actual)!=count:
                    raise ValueError('circle_count_mismatch_requires_review')
                if any(el.tag.rsplit('}',1)[-1]!='circle' for el in target) or any(el.get('transform') or el.get('style') for el in target.iter()):
                    raise ValueError('unsupported_circle_group_content')
                circle_ids=spec.get('circle_ids')
                if circle_ids is not None:
                    if not isinstance(circle_ids,list) or len(circle_ids)!=count or any(not isinstance(k,str) or not k for k in circle_ids) or len(set(circle_ids))!=count:
                        raise ValueError('invalid_circle_ids')
                    owned={id(n) for n in target.iter()}
                    if any(k==ident or any(id(n) not in owned for n in by_id.get(k,[])) for k in circle_ids):
                        raise ValueError('circle_id_conflict')
                    if [el.get('id') for el in actual]!=circle_ids:
                        raise ValueError('circle_ids_do_not_match_actual_order')
                invalid_radii = []
                for el in actual:
                    try:
                        actual_radius = number(el.attrib, 'r')
                    except (KeyError, ValueError, TypeError):
                        actual_radius = None
                    if actual_radius is None or actual_radius <= 0:
                        invalid_radii.append(el)
                    elif not math.isclose(actual_radius, r):
                        raise ValueError('circle_radius_metadata_mismatch')
                if invalid_radii:
                    # Restore only an invalid attribute on an explicitly owned
                    # existing circle. Never infer a count or add a missing ball.
                    if circle_ids is None or any(len(by_id.get(k, [])) != 1 for k in circle_ids):
                        raise ValueError('radius_repair_requires_unique_circle_ids')
                    for el in actual:
                        if any(k in el.attrib for k in ('style', 'class', 'transform', 'clip-path', 'mask', 'filter')):
                            raise ValueError('unsupported_circle_radius_override')
                    for el in invalid_radii:
                        cx, cy = number(el.attrib, 'cx'), number(el.attrib, 'cy')
                        stroke = number({'v': el.get('stroke-width', '1')}, 'v')
                        if stroke < 0:
                            raise ValueError('invalid_circle_stroke')
                        pad = stroke / 2
                        bounds(cx-r-pad, cy-r-pad, 2*(r+pad), 2*(r+pad))
                    for el in invalid_radii:
                        el.set('r', f'{r:.12g}')
                    actions.append(f'{kind}:{ident}'); used.add(ident)
                    record.update(status='applied', reason='invalid_radius_attribute_restored',
                                  element_ids=[el.get('id') for el in invalid_radii])
                    continue
                # The descriptor's gap can disagree with actual centre spacing.
                # Do not rebuild an already usable arrangement from that value.
                positions = [(number(el.attrib, 'cx'), number(el.attrib, 'cy')) for el in actual]
                strokes = [number({'v': el.get('stroke-width', '1')}, 'v') for el in actual]
                if any(v < 0 for v in strokes):
                    raise ValueError('invalid_circle_stroke')
                radii = [r + v/2 for v in strokes]
                # Pass verified ownership to the existing browser layout step.
                # It measures actual font bounds even if labels lack metadata.
                if target.get('data-mathbridge-counted-circles') != 'true':
                    target.set('data-mathbridge-counted-circles','true')
                    actions.append(f'count_circle_label_bounds:{ident}')
                clearance = max(strokes, default=0)
                def collide(points):
                    return any(math.hypot(ax-bx, ay-by) <= radii[i]+radii[j]
                               for i,(ax,ay) in enumerate(points)
                               for j,(bx,by) in enumerate(points[:i]))
                if not collide(positions):
                    record.update(status='unchanged', reason='existing_circle_layout_clear')
                    continue
                if circle_ids is None or any(len(by_id.get(k, [])) != 1 for k in circle_ids):
                    raise ValueError('spacing_repair_requires_unique_circle_ids')
                parents = {id(child): parent for parent in root.iter() for child in parent}
                def plain_circle(el):
                    node = el
                    while node is not None:
                        if any(k in node.attrib for k in ('style','class','transform','clip-path','mask','filter')):
                            raise ValueError('unsupported_circle_spacing_geometry')
                        node = parents.get(id(node))
                for el in actual:
                    plain_circle(el)
                desired = list(positions)
                for start in range(0, count, cols):
                    row = positions[start:start+cols]
                    if any(not math.isclose(cy,row[0][1],abs_tol=1e-5) for cx,cy in row) or any(row[i][0] <= row[i-1][0] for i in range(1,len(row))):
                        raise ValueError('spacing_requires_explicit_ordered_rows')
                    for i in range(start+1, min(start+cols,count)):
                        desired[i] = (max(positions[i][0], desired[i-1][0]+radii[i-1]+radii[i]+clearance), positions[i][1])
                if collide(desired):
                    raise ValueError('spacing_requires_unmapped_row_change')
                owned = {id(el) for el in actual}
                obstacles = []
                for el in root.iter():
                    if el.tag.rsplit('}',1)[-1] == 'circle' and id(el) not in owned:
                        plain_circle(el)
                        other_r = number(el.attrib, 'r')
                        other_stroke = number({'v':el.get('stroke-width','1')}, 'v')
                        if other_r <= 0 or other_stroke < 0:
                            raise ValueError('invalid_external_circle_geometry')
                        obstacles.append((number(el.attrib,'cx'), number(el.attrib,'cy'), other_r+other_stroke/2))
                # Validate every proposed movement before changing any element.
                for i,((cx,cy),old) in enumerate(zip(desired,positions)):
                    if (cx,cy) == old:
                        continue
                    extent = radii[i]
                    bounds(cx-extent,cy-extent,2*extent,2*extent)
                    if any(math.hypot(cx-ox,cy-oy) < extent+orr+clearance for ox,oy,orr in obstacles):
                        raise ValueError('spacing_would_touch_another_group')
                moved=[]
                for el,(cx,cy),old in zip(actual,desired,positions):
                    if (cx,cy) != old:
                        el.set('cx', f'{cx:.12g}')
                        moved.append(el.get('id'))
                actions.append(f'{kind}:{ident}'); used.add(ident)
                record.update(status='applied', reason='overlapping_circles_shifted_minimally', element_ids=moved)
                continue
            elif kind == 'fraction_bars':
                x,y,w,h,gap,whole_gap=(number(spec,k) for k in ('x','y','width','height','row_gap','whole_gap'))
                bars=spec['bars']
                if not isinstance(bars,list) or not bars or len(bars)>12 or min(w,h)<=0 or min(gap,whole_gap)<0:
                    raise ValueError('invalid_fraction_rows')
                values=[(integer(b,'numerator'),integer(b,'denominator',1,100),color(b)) for b in bars]
                wholes=max(max(1,math.ceil(n/d)) for n,d,_ in values)
                # The same improper fraction may instead be supplied as one
                # full-row descriptor per whole plus a single remainder row.
                # Require the actual cells/paint to corroborate the descriptor
                # before preserving this alternate form; never override an
                # explicit comparison-size or square-shape contract.
                split_wholes = (
                    len(values) > 1 and not spec.get('comparison_id') and not spec.get('whole_shape')
                    and len({(d,fill.lower()) for _,d,fill in values}) == 1
                    and sum(n == d for n,d,_ in values) >= len(values)-1
                    and all(0 < n <= d for n,d,_ in values))
                if split_wholes:
                    cells = list(target)
                    d = values[0][1]
                    split_wholes = len(cells) == len(values)*d and all(
                        el.tag.rsplit('}',1)[-1]=='rect' for el in cells)
                    if split_wholes:
                        ordered = sorted(cells,key=lambda el: (number(el.attrib,'y'),number(el.attrib,'x')))
                        groups = [ordered[i:i+d] for i in range(0,len(ordered),d)]
                        split_wholes = (len({number(g[0].attrib,'y') for g in groups}) == len(groups)
                            and all(len({number(el.attrib,'y') for el in g}) == 1 for g in groups))
                        if split_wholes:
                            counts = [sum(el.get('fill','').lower()==fill.lower() for el in g)
                                      for g,(_,_,fill) in zip(groups,values)]
                            expected = [n for n,_,_ in values]
                            # A full whole has no choice of shaded slots. Correct
                            # only missing fills on that row. Never re-anchor the
                            # remainder row to the opposite end to repair a count.
                            if sorted(counts) != sorted(expected) and all(
                                    count == n or n == d for count,n in zip(counts,expected)):
                                changed = []
                                for g,count,(n,_,fill) in zip(groups,counts,values):
                                    if count != n:
                                        changed.extend((el,fill) for el in g if el.get('fill','').lower()!=fill.lower())
                                row_anchors = all(math.isclose(number(g[0].attrib,'y'),y+i*(h+gap),abs_tol=.01)
                                                  for i,g in enumerate(groups))
                                if changed and row_anchors and all(set(el.attrib).isdisjoint({'class','style','mask','filter','transform','opacity','fill-opacity'})
                                                   and re.fullmatch(r'(?:#[0-9A-Fa-f]{3,8}|[a-zA-Z]+|(?:rgb|hsl)a?\([^()]+\))',el.get('fill',''))
                                                   for el,_ in changed):
                                    for el,fill in changed: el.set('fill',fill)
                                    used.add(ident); actions.append(f'{kind}:{ident}')
                                    record.update(status='applied', reason='completed_full_row_in_place')
                                    continue
                if (wholes > 1 or split_wholes) and len(target):
                    # Width describes the available panel, not the locations of
                    # the individual wholes. Even a complete set of cells can
                    # be stacked, wrapped or paired with labels outside target.
                    # Only an empty target authorizes constructing that layout.
                    record.update(status='unchanged', reason='existing_improper_fraction_layout_preserved')
                    continue
                if wholes>1 and whole_gap==0:
                    whole_gap=min(h*.2,w/(wholes*10))
                unit=spec.get('_shared_unit',(w-(wholes-1)*whole_gap)/wholes)
                h=spec.get('_shared_height',h)
                if spec.get('whole_shape') == 'square':
                    unit=min(unit,h); h=unit
                if unit<=0:
                    raise ValueError('insufficient_whole_width')
                empty_fill=color({'fill':spec.get('_empty_fill','#FFFFFF')})
                for row,(n,d,fill) in enumerate(values):
                    count=max(1,math.ceil(n/d)); yy=y+row*(h+gap)
                    bounds(x-2,yy-2,count*unit+(count-1)*whole_gap+4,h+4)
                    for i in range(count*d):
                        xx=x+(i//d)*(unit+whole_gap)+(i%d)*unit/d
                        add('rect',x=xx,y=yy,width=unit/d,height=h,fill=fill if i<n else empty_fill,stroke='#2D3748',stroke_width=2)
            elif kind == 'coordinate_points':
                left,top,w,h,xmin,xmax,ymin,ymax=(number(spec,k) for k in ('left','top','width','height','xmin','xmax','ymin','ymax'))
                bounds(left-8,top-8,w+16,h+16)
                if xmax <= xmin or ymax <= ymin:
                    continue
                guides=[]
                if owns_frame:
                    for el in target.iter():
                        tag=el.tag.rsplit('}',1)[-1]
                        if tag in ('path','polyline','polygon') or el.get('transform') or el.get('style'):
                            raise ValueError('unmapped_plot_annotation_preserved')
                        if tag=='line' and el.get('stroke-dasharray') not in (None,'','none'):
                            endpoints=[]
                            for suffix in ('1','2'):
                                gx=number(el.attrib,'x'+suffix);gy=number(el.attrib,'y'+suffix)
                                if not left<=gx<=left+w or not top<=gy<=top+h:
                                    raise ValueError('guide_outside_explicit_plot')
                                endpoints.append((xmin+(gx-left)/w*(xmax-xmin),ymin+(top+h-gy)/h*(ymax-ymin)))
                            guides.append((dict(el.attrib),endpoints))
                points=spec['points']
                if not isinstance(points,list) or len(points)>100:
                    continue
                values=[(number(p,'x'),number(p,'y'),str(p.get('label',''))) for p in points]
                if owns_frame:
                    # Expanding a range also changes its grid and labels. Only
                    # do this when the descriptor owns that entire plot group.
                    xmin=math.floor(min([xmin,0]+[x for x,y,label in values]))
                    xmax=math.ceil(max([xmax,0]+[x for x,y,label in values]))
                    ymin=math.floor(min([ymin,0]+[y for x,y,label in values]))
                    ymax=math.ceil(max([ymax,0]+[y for x,y,label in values]))
                px=lambda x:left+(x-xmin)/(xmax-xmin)*w
                py=lambda y:top+h-(y-ymin)/(ymax-ymin)*h
                if owns_frame:
                    font=number(spec,'font_size')
                    if font<=0:
                        raise ValueError('invalid_font_size')
                    def ticks(lo,hi):
                        raw=(hi-lo)/8
                        power=10**math.floor(math.log10(raw))
                        step=next(s*power for s in (1,2,5,10) if s*power>=raw)
                        start=math.ceil(lo/step)
                        return [(start+i)*step for i in range(12) if (start+i)*step<=hi]
                    for value in ticks(xmin,xmax):
                        xx=px(value)
                        add('line',x1=xx,y1=top,x2=xx,y2=top+h,stroke='#E2E8F0',stroke_width=1)
                        if value:
                            add('text',x=xx,y=py(0)-font*.3,font_size=font,text_anchor='middle',fill='#2D3748').text=f'{value:g}'
                    for value in ticks(ymin,ymax):
                        yy=py(value)
                        add('line',x1=left,y1=yy,x2=left+w,y2=yy,stroke='#E2E8F0',stroke_width=1)
                        if value:
                            add('text',x=px(0)+font*.4,y=max(top+font,yy),font_size=font,fill='#2D3748').text=f'{value:g}'
                if ymin <= 0 <= ymax:
                    add('line',x1=left,y1=py(0),x2=left+w,y2=py(0),stroke='#2D3748',stroke_width=2)
                if xmin <= 0 <= xmax:
                    add('line',x1=px(0),y1=top,x2=px(0),y2=top+h,stroke='#2D3748',stroke_width=2)
                for attrs,endpoints in guides:
                    attrs.update(x1=str(px(endpoints[0][0])),y1=str(py(endpoints[0][1])),x2=str(px(endpoints[1][0])),y2=str(py(endpoints[1][1])))
                    children.append(ElementTree.Element(ns+'line',attrs))
                if owns_frame and spec.get('projection_guides') == 'axes':
                    # The same Tutor response explicitly requested projections;
                    # compute their endpoints from the given points and scale.
                    def has_guide(a,b):
                        return any(all(math.isclose(u,v,abs_tol=1e-6) for p,q in zip((a,b),pair) for u,v in zip(p,q))
                                   for _,ends in guides for pair in (ends,list(reversed(ends))))
                    for gx,gy,_ in values:
                        if gx != 0 and not has_guide((gx,gy),(0,gy)):
                            add('line',x1=px(gx),y1=py(gy),x2=px(0),y2=py(gy),stroke='#718096',stroke_width=1,stroke_dasharray='4 4')
                        if gy != 0 and not has_guide((gx,gy),(gx,0)):
                            add('line',x1=px(gx),y1=py(gy),x2=px(gx),y2=py(0),stroke='#718096',stroke_width=1,stroke_dasharray='4 4')
                for x,y,label in values:
                    if not xmin<=x<=xmax or not ymin<=y<=ymax:
                        raise ValueError('point outside explicit range')
                    add('circle',cx=px(x),cy=py(y),r=5,fill='#4C78A8')
                    if owns_frame and label:
                        lx=px(x)+font*.6; ly=max(top+font,py(y)-font*.6)
                        anchor='start'
                        if lx+len(label)*font>left+w:
                            lx=px(x)-font*.6; anchor='end'
                        add('text',x=lx,y=ly,font_size=font,text_anchor=anchor,fill='#2D3748').text=label
            else:
                continue
        except (TypeError, ValueError, KeyError, OverflowError) as exc:
            record['reason'] = str(exc)
            continue
        target[:] = children
        by_id.clear(); unsafe_ids.clear(); index(root)
        used.add(ident)
        actions.append(f'{kind}:{ident}')
        record.update(status='applied',reason='geometry_completed')
    if not actions:
        return svg, []
    ElementTree.register_namespace('', 'http://www.w3.org/2000/svg')
    return ElementTree.tostring(root, encoding='unicode'), actions


def record_svg_stages(stages: Mapping[str, str], **metadata: Any) -> None:
    """Temporary SVG evidence capture; never modify output or invoke a model."""
    try:
        import base64
        import hashlib
        import uuid
        import zlib
        from datetime import datetime, timezone

        if not any(isinstance(value, str) and value.strip() for value in stages.values()):
            return
        trace_id = uuid.uuid4().hex
        record = {
            "trace_id": trace_id,
            "captured_at": datetime.now(timezone.utc).isoformat(),
            "stages": dict(stages),
            "sha256": {name: hashlib.sha256(value.encode("utf-8")).hexdigest()
                       for name, value in stages.items()},
            "metadata": metadata,
        }
        encoded = json.dumps(record, ensure_ascii=False).encode("utf-8")
        try:
            fd, path = tempfile.mkstemp(prefix="mathbridge-svg-stages-", suffix=".json")
            with os.fdopen(fd, "wb") as handle:
                handle.write(encoded)
        except Exception:
            path = None
        # Bounded lines keep full SVGs retrievable from the cloud log download.
        data = base64.b64encode(zlib.compress(encoded)).decode("ascii")
        chunks = [data[i:i + 2000] for i in range(0, len(data), 2000)]
        for index, chunk in enumerate(chunks):
            print("[SVG_STAGE_TRACE]", json.dumps({
                "trace_id": trace_id, "part": index + 1, "parts": len(chunks),
                "encoding": "zlib+base64", "saved_path": path, "data": chunk,
            }), flush=True)
    except Exception:
        # Even unavailable disk/log output must leave the drawing path unchanged.
        pass


def validate_visual_candidate(
    payload: dict[str, Any],
    hint_level: int = 0,
    *, problem_text: str = "", previous_measurement=None, reference_context=None,
) -> dict[str, Any]:
    """Normalize Tutor SVG and complete only explicitly supplied local geometry.

    No quality/disclosure gate, broad scan, or extra model call runs here.
    Unsupported or insufficient geometry metadata preserves the original SVG.
    """
    if payload.get('handoff_error'):
        # A broken owned scene is a rejected candidate, not an absent request.
        # Preserve the existing handoff failure route so a generic fallback
        # cannot silently replace the promised example or its physical objects.
        return {**_safe_no_visual(str(payload['handoff_error'])),
                'geometry_rejected': True, 'failure_kind': 'handoff',
                'scene_layout_failure': str(payload['handoff_error'])}
    try:
        normalized = _normalize_visual_payload(payload, hint_level)
    except Exception as exc:
        return _safe_no_visual(f"Tutor SVG normalization failed safely: {exc}")
    if not normalized.get("needs_visual"):
        record_svg_stages({"candidate_input": str(payload.get("svg") or "")},
                          outcome="no_visual", reason=normalized.get("reason"))
        return normalized

    svg = str((normalized.get("visual_data") or {}).get("svg") or "")
    normalized_svg = svg
    diagnostics = []
    descriptors = payload.get("local_geometry") or []
    from ai.visuals.scene_layout import prepare_scene, finish_scene
    try:
        from ai.visuals.scene_contract import lower_scene, validate_coordinate_literals, validate_example_scene
        validate_example_scene(svg, payload.get('example'))
        if payload.get('scene_layout') == {'version':2}:
            # Validate the original coordinate vocabulary after the existing
            # lossless normalization, before cleanup can discard invalid data.
            validate_coordinate_literals(normalize_svg_syntax(str(payload.get('svg') or '')))
        svg, scene_value, descriptors = lower_scene(svg, payload.get('scene_layout'), descriptors)
        scene = prepare_scene(svg, scene_value, descriptors)
    except (ValueError, TypeError, KeyError, IndexError, ElementTree.ParseError) as exc:
        return {**_safe_no_visual('Scene ownership: '+str(exc)), 'geometry_rejected': True,
                'failure_kind': 'handoff', 'scene_layout_failure': str(exc)}
    from ai.visuals.geometry_handoff import apply_source_transforms
    try:
        svg, source_diagnostics = apply_source_transforms(
            svg, descriptors, ((reference_context or {}).get('base') or {}).get('reference_points') or {},
            follow_unbound_dependents=scene is None)
        diagnostics.extend(source_diagnostics)
    except (ValueError,TypeError,KeyError,IndexError,ElementTree.ParseError) as exc:
        return {**_safe_no_visual('Source geometry handoff: '+str(exc)),
                'local_repair_diagnostics':[{'kind':'source_transform','status':'invalid','reason':str(exc)}]}
    from ai.visuals.svg_arithmetic import apply_arithmetic
    scene_actions = []
    if scene is not None:
        from ai.visuals.scene_layout import complete_scene_geometry
        try:
            arithmetic_svg, scene_actions = complete_scene_geometry(svg, descriptors, _complete_local_geometry, diagnostics)
        except (ValueError, TypeError, KeyError, IndexError, ElementTree.ParseError) as exc:
            return {**_safe_no_visual('Scene geometry: '+str(exc)), 'geometry_rejected': True,
                    'failure_kind': 'handoff', 'scene_layout_failure': str(exc),
                    'local_repair_diagnostics': diagnostics}
    else:
        arithmetic_svg, arithmetic_diagnostics = apply_arithmetic(svg)
        diagnostics.extend(arithmetic_diagnostics)
    from ai.visuals.measured_diagrams import KINDS
    from ai.visuals.measured_diagrams import verify_measurement
    from ai.visuals.measured_diagrams import DrawingLayoutError
    from ai.visuals.measured_diagrams import DrawingHandoffError
    measured = [item for item in descriptors if isinstance(item, dict) and item.get("kind") in KINDS]
    label_kinds={'label_box_fit','label_circle_clearance','label_object_clearance'}
    layout_specs=[s for s in descriptors if isinstance(s,dict) and s.get('kind') not in KINDS | {'source_transform'}]
    if measured or payload.get("representation_type") in KINDS:
        try:
            if len(measured) != 1:
                raise ValueError("one scoped measurement descriptor is required")
            repaired, fingerprint = verify_measurement(arithmetic_svg, measured[0], problem_text, previous_measurement)
            normalized["measurement"] = fingerprint
            actions = [measured[0]["kind"]]
            diagnostics.append({"kind": actions[0], "status": "applied"})
            # Measurement ownership does not consume independent label/layout
            # descriptors from the same response. Resolve generated anchors first.

        except (TypeError, ValueError, KeyError, ArithmeticError, ElementTree.ParseError) as exc:
            record_svg_stages({"candidate_input": svg, "after_shared_arithmetic": arithmetic_svg}, outcome="measurement_rejected", reason=str(exc), local_geometry=descriptors, problem_text=problem_text, local_repair_diagnostics=diagnostics)
            return {**_safe_no_visual(str(exc)), "measurement_rejected": True,
                    'failure_kind': ('layout' if isinstance(exc,DrawingLayoutError) else
                                     'handoff' if isinstance(exc,DrawingHandoffError) else 'mathematics')}
    else:
        repaired, actions = arithmetic_svg, list(scene_actions)
    if scene is None:
        repaired, binding_diagnostics = apply_arithmetic(repaired)
        diagnostics.extend(binding_diagnostics)
    before_layout=ElementTree.fromstring(repaired)
    label_ids={s.get('target_id') for s in layout_specs if s.get('kind') in label_kinds}
    before_positions={n.get('id'):(n.get('x'),n.get('y')) for n in before_layout.iter() if n.get('id') in label_ids}
    if scene is None:
        repaired,layout_actions=_complete_local_geometry(repaired,layout_specs,diagnostics)
        actions.extend(layout_actions)
    # A declared geometry owner must not be reported as a successful diagram
    # when completion left it empty. Preserve populated originals on optional
    # repair failure; do not confuse those with a never-constructed scene.
    try:
        completed_root = ElementTree.fromstring(repaired)
    except ElementTree.ParseError:
        return {**_safe_no_visual('Completed SVG could not be normalized for display.'),
                'geometry_rejected': True, 'failure_kind': 'handoff'}
    owners = {s.get('target_id') for s in descriptors if isinstance(s, dict)}
    empty_owners = [n.get('id') for n in completed_root.iter()
                    if n.get('id') in owners and n.tag.rsplit('}', 1)[-1] == 'g'
                    and not any(child.tag.rsplit('}', 1)[-1] in
                                {'rect', 'circle', 'ellipse', 'line', 'path', 'polygon', 'polyline', 'image', 'use'}
                                for child in n.iter() if child is not n)]
    if empty_owners:
        record_svg_stages({'candidate_input': str(payload.get('svg') or ''), 'after_local_repair': repaired}, outcome='geometry_rejected', local_geometry=descriptors, local_repair_diagnostics=diagnostics, empty_geometry_owners=empty_owners)
        return {**_safe_no_visual('Declared geometry was not completed.'),
                'geometry_rejected': True, 'failure_kind': 'handoff',
                'local_repair_diagnostics': diagnostics, 'empty_geometry_owners': empty_owners}
    if before_positions and 'data-math-' in repaired:
        root=ElementTree.fromstring(repaired)
        for node in root.iter():
            old=before_positions.get(node.get('id'))
            if old:
                for index,key in enumerate(('x','y')):
                    if node.get(key)!=old[index] and node.get('data-math-'+key):
                        node.set('data-math-'+key,node.get(key))
        repaired,binding_diagnostics=apply_arithmetic(ElementTree.tostring(root,encoding='unicode'))
        diagnostics.extend(binding_diagnostics)
    actions = [d['kind'] for d in diagnostics if d.get('kind')=='source_transform' and d.get('status')=='applied'] + actions
    if any(d.get('kind') == 'prism_layers' and d.get('status') == 'invalid' for d in diagnostics):
        return _safe_no_visual("Incomplete prism layer geometry.")
    if any(d.get('kind') == 'triangle_marks' and d.get('status') == 'invalid' for d in diagnostics):
        record_svg_stages({'candidate_input': str(payload.get('svg') or '')},
                          outcome='triangle_rejected', local_geometry=descriptors,
                          local_repair_diagnostics=diagnostics)
        print('[TUTOR_TRIANGLE_REJECTED]', json.dumps(diagnostics), flush=True)
        return {**_safe_no_visual("Triangle markings did not match the supplied geometry."),
                'local_repair_diagnostics': diagnostics}
    if scene is not None:
        # A declared relation cannot silently degrade into an unverified literal
        # diagram. This path makes no model retry and no guessed ownership repair.
        failed = [d for d in diagnostics if d.get('status') in {'invalid', 'skipped'}]
        if failed:
            return {**_safe_no_visual('Scene geometry could not be completed.'),
                    'geometry_rejected': True, 'failure_kind': 'handoff',
                    'local_repair_diagnostics': diagnostics}
        try:
            repaired = finish_scene(repaired, scene)
        except (ValueError, TypeError, KeyError, IndexError, ElementTree.ParseError) as exc:
            return {**_safe_no_visual('Scene anchors: '+str(exc)), 'geometry_rejected': True,
                    'failure_kind': 'handoff', 'scene_layout_failure': str(exc)}
        normalized['scene_layout_status'] = 'pending_browser_measurement'
    else:
        normalized['scene_layout_status'] = 'unverified_legacy'
    normalized["visual_data"]["svg"] = _clean_svg(repaired)
    if not normalized["visual_data"]["svg"]:
        return _safe_no_visual("Completed SVG could not be normalized for display.")
    record_svg_stages({
        "candidate_input": str(payload.get("svg") or ""),
        "after_normalization_cleanup": normalized_svg,
        "after_source_transform": svg,
        "after_shared_arithmetic": arithmetic_svg,
        "after_local_repair": repaired,
        "after_final_cleanup": normalized["visual_data"]["svg"],
    }, local_geometry=payload.get("local_geometry"),
       local_repair_actions=actions, local_repair_diagnostics=diagnostics)
    normalized["local_repair_actions"] = actions
    normalized["local_repair_diagnostics"] = diagnostics
    print('[TUTOR_LOCAL_REPAIR]', json.dumps({
        'metadata_count': len(payload.get('local_geometry') or []) if isinstance(payload.get('local_geometry'), list) else 0,
        'actions': actions, 'details': diagnostics,
    }, ensure_ascii=False), flush=True)
    normalized["generated_by"] = "LLM Tutor SVG"
    return normalized


def _parse_number(value: str) -> float | None:
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _local_whole_number_division_plan(
    user_text: str,
    tutor_reply: str,
) -> dict | None:
    text = f"{user_text}\n{tutor_reply}"
    lower_text = text.lower()

   
    fraction_markers = (
        "unit fraction",
        "non-unit fraction",
        "non unit fraction",
        "reciprocal",
        "fraction division",
        "divide fractions",
        "dividing fractions",
    )

    if any(marker in lower_text for marker in fraction_markers):
        return None

    patterns = [
        r"\b(-?\d+(?:\.\d+)?)\s*÷\s*(-?\d+(?:\.\d+)?)\b",
        r"\b(-?\d+(?:\.\d+)?)\s+divided\s+by\s+(-?\d+(?:\.\d+)?)\b",
    ]

    for pattern in patterns:
        match = re.search(pattern, text, flags=re.IGNORECASE)

        if not match:
            continue

        total = _parse_number(match.group(1))
        group_size = _parse_number(match.group(2))

        if total is None or group_size is None:
            continue

        if total <= 0 or group_size <= 0:
            continue

        return {
            "needs_visual": True,
            "visual_type": "whole_number_division_tape",
            "visual_data": {
                "total": total,
                "group_size": group_size,
                "group_count": None,
                "mode": "measurement_division",
            },
            "reason": (
                "Local deterministic whole-number division tape diagram."
            ),
            "reveals_answer": False,
        }

    return None

def plan_visual(
    user_text: str,
    tutor_reply: str,
    curriculum_context: str = "",
    hint_level: int = 0,
    student_message: str = "",
    previous_visual_summaries: list[str] | None = None,
    disclosure_policy: Mapping[str, Any] | None = None,
    max_repair_attempts: int = 1,
    temperature: float = 0.0,
) -> dict[str, Any]:
    """
    LLM-generated visual planning.

    The model decides whether to draw and directly generates SVG.
    The caller may use a deterministic template only after this agent reports
    that it could not produce a usable plan.  Do not make a local visual
    shortcut here: that would bypass the selected task, the current tutoring
    step, and the LLM's visual decision.
    """
    if not os.getenv("OPENAI_API_KEY"):
        return _safe_no_visual(
            "Visual drawing agent is unavailable because OPENAI_API_KEY is not set."
        )

    llm = ChatOpenAI(
        model=LLM_MODEL,
        temperature=max(0.0, min(float(temperature), 1.0)),
        api_key=os.getenv("OPENAI_API_KEY"),
        # A compact SVG often takes longer than a text-only tutor response.
        # Production Tutor traces take 20+ seconds for multi-figure SVGs.
        # Allow the fallback a comparable budget, without SDK retries.
        timeout=45,
        max_retries=0,
    )

    previous_summaries = [
        str(value or "").strip()[:240]
        for value in (previous_visual_summaries or [])
        if str(value or "").strip()
    ][:6]
    supplied_disclosure = (
        dict(disclosure_policy)
        if isinstance(disclosure_policy, Mapping)
        else {}
    )
    user_payload = {
        "student_text": user_text,
        "student_message": str(student_message or ""),
        "tutor_reply": tutor_reply,
        "curriculum_context": curriculum_context[:3000],
        "hint_level": hint_level,
        "quality_requirements": FREE_LLM_VISUAL_QUALITY_CONTRACT["quality_gate"],
        "previous_visual_summaries": previous_summaries,
        "tutor_disclosure_policy": supplied_disclosure,
        "available_disclosure_relations": [
            "exact_count", "count_comparison", "fraction_magnitude",
            "magnitude_order", "equivalence", "part_whole_relation",
            "proportional_value", "missing_value_if_filled",
            "paired_value_relation", "exact_position",
            "quotient_if_final_multiple_is_shown", "division_progress",
        ],
        "instruction": (
            "The curriculum context may contain a teacher-approved task "
            "contract. Use its quantities, labels, relationships, and current "
            "learning goal exactly; do not replace them with a generic example. "
            "Generate a visual only if it helps the student reason. "
            "Do not use a fixed visual type. Choose the best diagram yourself and draw the SVG directly. "
            "Keep the figure clean and polished. Keep all shapes and labels fully inside the canvas. "
            "Use short labels in the SVG and put longer explanation in the caption. "
            + (
                "Create a materially different composition from the previous visual summaries. "
                "Do not merely recolor, rotate, relabel, or slightly resize the same layout. "
                "Choose another mathematically valid way to show the same supplied information. "
                if previous_summaries else ""
            )
        ),
    }

    _debug_visual("VISUAL AGENT INPUT", user_payload)

    try:
        response = llm.invoke(
            [
                SystemMessage(content=_PROMPT),
                HumanMessage(
                    content=json.dumps(
                        user_payload,
                        ensure_ascii=False,
                        indent=2,
                    )
                ),
            ]
        )

        _debug_visual("VISUAL AGENT RAW OUTPUT", response.content)

        payload = _parse_json(
            str(response.content)
        )
        _debug_visual("VISUAL AGENT PARSED PAYLOAD", payload)

        normalized = _normalize_visual_payload(
            payload,
            hint_level,
        )

        if normalized.get("needs_visual"):
            svg = normalized.get("visual_data", {}).get("svg", "")
            caption = normalized.get("visual_data", {}).get("caption", "")
            issues = _svg_quality_issues(svg)

            _debug_visual("VISUAL SVG QUALITY ISSUES: PASS 1", issues)

            # At most one bounded repair pass. The model may repair presentation
            # only; the mathematical intent must stay the same.
            repair_pass = 0
            allowed_repairs = max(0, min(int(max_repair_attempts), 1))
            while issues and repair_pass < allowed_repairs:
                repair_pass += 1

                repaired_svg, repaired_caption = _repair_svg_with_llm(
                    llm=llm,
                    user_payload=user_payload,
                    current_svg=svg,
                    current_caption=caption,
                    issues=issues,
                )

                if not repaired_svg:
                    break

                svg = repaired_svg
                if repaired_caption:
                    caption = repaired_caption

                issues = _svg_quality_issues(svg)
                _debug_visual(
                    f"VISUAL SVG QUALITY ISSUES: REPAIR {repair_pass}",
                    issues,
                )

            if issues:
                # LLM is allowed to draw, but it is not allowed to publish a
                # diagram that still fails the shared quality gate.
                normalized = _safe_no_visual(
                    "LLM visual was suppressed because it still failed the "
                    "shared visual quality gate after repair."
                )
            else:
                normalized["visual_data"]["svg"] = svg
                normalized["visual_data"]["caption"] = (
                    caption or "AI-generated visual explanation"
                )
                normalized["quality_gate"] = {
                    "passed": True,
                    "violations": [],
                    "source": "visual_quality_gate_v1_1",
                    "repair_passes": repair_pass,
                }

        _debug_visual("VISUAL AGENT NORMALIZED PAYLOAD", normalized)

        return normalized

    except Exception as exc:
        _debug_visual("VISUAL AGENT ERROR", repr(exc))

        return _safe_no_visual(
            f"Visual drawing agent failed safely: {exc}"
        )
