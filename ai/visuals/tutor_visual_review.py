"""One bounded visual-only repair; tutoring, answers and grading stay unchanged."""
import json
import os
import re
from xml.etree import ElementTree as ET

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from ai.visuals.scene_layout import INSTRUCTIONS as SCENE_LAYOUT_INSTRUCTIONS
from config import LLM_MODEL
from ai.visuals.visual_planner import validate_visual_candidate
from ai.visuals.visual_planner import FREE_LLM_VISUAL_QUALITY_CONTRACT
from ai.visuals.visual_quality_gate_v1_1 import evaluate_visual_quality


def presentation_issues(plan):
    svg = (plan.get('visual_data') or {}).get('svg', '')
    if not svg:
        return []
    report = evaluate_visual_quality(svg, FREE_LLM_VISUAL_QUALITY_CONTRACT)
    # A label deliberately inside a triangle is not a collision with its fill.
    # Do not use generic path bounds for arcs or move labels by scanning text.
    prefixes = ('text_out_of_bounds:', 'text_overlap:', 'text_too_crowded:',
                'text_over_geometry:line:')
    return [v for v in report.violations if v.startswith(prefixes)]


def unowned_triangle_arcs(payload):
    """Directly drawn triangle arcs bypass the vertex-based geometry owner."""
    try:
        root = ET.fromstring(payload.get('svg', ''))
    except (ET.ParseError, TypeError):
        return []
    triangles = [n for n in root.iter() if n.tag.rsplit('}', 1)[-1] == 'polygon'
                 and len(re.findall(r'[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?', n.get('points', ''))) == 6]
    arcs = [n for n in root.iter() if n.tag.rsplit('}', 1)[-1] == 'path'
            and re.search(r'[Aa]', n.get('d', ''))]
    if triangles and arcs:
        return ['unowned_triangle_angle_arcs: use empty triangle_marks owner groups and vertex-based local_geometry; do not draw angle arcs directly']
    return []


def _repair(payload, issues, problem_text, student_message, reference_context=None, reference_images=None):
    # Reuse the Tutor's strict Visual Output / local_geometry schema.
    from ai.hints.tutor_chain import _tutor_response_format
    from ai.hints.tutor_chain import _normalize_tutor_visual_output
    from ai.visuals.geometry_handoff import HANDOFF_INSTRUCTIONS
    root = _tutor_response_format(reference_points=((reference_context or {}).get('base') or {}).get('reference_points'))['json_schema']['schema']
    schema = dict(root['properties']['visual_output'])
    schema['$defs'] = root['$defs']
    llm = ChatOpenAI(model=LLM_MODEL, temperature=0, api_key=os.getenv('OPENAI_API_KEY'),
                     timeout=45, max_retries=0)
    repair_text = json.dumps({'problem':problem_text,'request':student_message,
        'candidate':payload,'issues':issues,'course_reference':reference_context or {}},ensure_ascii=False)
    repair_content = [{"type":"text","text":repair_text}]
    for url in (reference_images or [])[:4]:
        repair_content.append({"type":"image_url","image_url":{"url":url,"detail":"high"}})
    response = llm.invoke([
        SystemMessage(content=(
            'Repair exactly one existing mathematical SVG using the strict visual_output schema. '
            'Preserve the current activity, supplied values, unknowns and meaning. Do not solve it, '
            'invent measurements, change the question, or generate alternatives. This is a drawing-only pass. '
            'When supplied, completed_svg is the actual locally completed candidate that produced issues; svg retains the authored parameters. Repair against those completed coordinates and preserve their source bindings. '
            'Use a white background, at least 32px outer padding, short readable labels in reserved space '
            'outside edges, and prose only in caption. Keep labels away from diagonal sides. '
            'Use horizontal labels where a rotated label caused clipping; do not rotate or scale the whole drawing. '
            'Keep labels, circles at vertices and headings separated. Never put a vertex label in the title band. '
            'When using local_geometry, identify the existing triangle polygon or its dedicated group, with no transforms. Draw the complete triangle; do not leave an empty owner. '
            'For illustrative equilateral/isosceles/right triangles choose the explicit construction; '
            'otherwise from_vertices must match the real supplied geometry. Equal arc counts assert equal angles. '
            'For three unspecified unequal angles, use construction=angles with valid distinct angle_degrees '
            'summing to 180 and do not print invented angle values. For an arbitrary triangle do not mark all '
            'angles equal: omit equality arcs or choose counts corresponding to actual distinct measures. '
            'Never draw triangle angle arcs directly as SVG paths. Correct arc centers and ticks are drawn locally from vertices. Labels stay outside owned groups. The owner draws the ENTIRE triangle, not only its marks: never duplicate its polygon outside the group or add independent circles at approximate vertices. '
            'If the activity merely asks to identify the three angles or their sum without equality givens, '
            'use angle_marks=[] and vertex labels A/B/C. Never assert equal angles or distinct arc counts for that task. '
            'Source-derived shapes use reference_transforms when the source supplies reference_points. '
            'Unrelated illustrative polygons without marks may use local_geometry=[]. '
            'Retain measured diagrams and their supplied values; never change a measured figure into a schematic. For measured triangles provide side_lengths in side-i order with null unknowns and one common unit; use construction=sides to construct exact given ratios locally within the vertices bounding box; with two given sides the illustrative included angle comes from those vertices. Never label the unknown third length. Use from_vertices only for existing source figures whose coordinates already share one scale factor within 3 percent. Use triangle_marks even without angle/side marks when checking supplied side lengths. Do not compute unknown lengths. For supplied angles use construction=angles with angle_degrees in vertex order; one unknown may be null and is completed locally for geometry without printing the answer. '
            'Return show_visual=true only for a usable repaired diagram, matched_hint with empty strings, alternatives=[].'
            + HANDOFF_INSTRUCTIONS
            + SCENE_LAYOUT_INSTRUCTIONS
        )),
        HumanMessage(content=repair_content),
    ], response_format={'type':'json_schema','json_schema':{
        'name':'visual_repair','strict':True,'schema':schema}})
    return _normalize_tutor_visual_output(json.loads(response.content))


def review_tutor_visual_candidate(payload, *, problem_text='', student_message='', hint_level=0, reference_context=None, reference_images=None):
    original = validate_visual_candidate(payload, hint_level, problem_text=problem_text, reference_context=reference_context)
    ownership_issues = unowned_triangle_arcs(payload)
    if reference_context:
        from ai.visuals.course_reference_flow import triangle_handoff_issues
        ownership_issues += triangle_handoff_issues(payload)
    if ownership_issues:
        original = {**original, 'needs_visual':False, 'reason':ownership_issues[0], 'visual_data':{}}
    if payload.get('scene_layout') is not None:
        # Geometry and presentation have explicit owners. Do not introduce a
        # second model writer when the ownership contract is invalid or pending.
        original['visual_review'] = {'repair_attempts': 0,
            'status': original.get('scene_layout_status', 'failed'),
            'remaining_issues': [] if original.get('needs_visual') else [original.get('reason')]}
        return original
    issues = presentation_issues(original) if original.get('needs_visual') else [original.get('reason','invalid candidate')]
    if original.get('needs_visual') and issues:
        # Font-width estimates are not mathematical errors. The iframe now
        # measures actual glyphs and places labels after geometry transforms.
        # Keep these diagnostics for measured display QA, without another
        # drawing pass or discarding an otherwise valid figure.
        original['visual_review'] = {'repair_attempts':0, 'remaining_issues':[],
                                     'browser_layout_checks':issues}
        return original
    if not original.get('needs_visual'):
        issues += [d.get('reason','') for d in original.get('local_repair_diagnostics',[]) if d.get('status')=='invalid']
    if not issues or not payload.get('show_visual') or not os.getenv('OPENAI_API_KEY'):
        return original
    print('[TUTOR_VISUAL_REVIEW]', json.dumps({'issues':issues,'repair_attempts':1}), flush=True)
    try:
        # Issues are measured on the completed SVG. Carry that exact candidate
        # alongside the authored parameters so the existing repair does not
        # operate on stale coordinates from before local geometry completion.
        repair_payload={**payload,
            'completed_svg':(original.get('visual_data') or {}).get('svg',''),
            'local_repair_diagnostics':original.get('local_repair_diagnostics',[])}
        raw = _repair(repair_payload, issues, problem_text, student_message, reference_context, reference_images)
        candidate = validate_visual_candidate(raw, hint_level, problem_text=problem_text, reference_context=reference_context)
        if unowned_triangle_arcs(raw) or (reference_context and triangle_handoff_issues(raw)):
            candidate = {**candidate, 'needs_visual':False, 'reason':'triangle ownership checks failed', 'visual_data':{}}
        remaining = presentation_issues(candidate) if candidate.get('needs_visual') else [candidate.get('reason','invalid repair')]
        # Never substitute a geometrically invalid repair. When a valid original
        # has only presentation issues, keep it if the single repair is worse.
        if candidate.get('needs_visual') and (not original.get('needs_visual') or len(remaining) < len(issues)):
            candidate['visual_review'] = {'repair_attempts':1,'remaining_issues':[],
                                          'browser_layout_checks':remaining}
            return candidate
    except Exception as exc:
        print('[TUTOR_VISUAL_REPAIR_FAILED]', type(exc).__name__, flush=True)
    original['visual_review'] = {'repair_attempts':1,'remaining_issues':issues}
    return original
