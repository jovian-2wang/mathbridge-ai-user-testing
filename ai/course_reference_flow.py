"""Opt-in course originals and same-task LLM reference variants."""
import base64
import re
from xml.etree import ElementTree as ET

FLOW = 'course_original_then_llm_variants'


def course_reference_flow_enabled(task):
    return (isinstance(task, dict) and isinstance(task.get('task_spec'), dict)
            and task['task_spec'].get('visual_flow') == FLOW)


def original_was_shown(original, history):
    vid = original.get('visual_id')
    return bool(vid and any(item.get('visual_id') == vid
                           and item.get('source_resolver') == 'task_asset'
                           for item in history))


def raster_reference_images(svg):
    """Only already embedded, bounded raster data; never fetch remote URLs."""
    try:
        root = ET.fromstring(svg or '')
    except (ET.ParseError, TypeError):
        return []
    images = []
    for node in root.iter():
        if node.tag.rsplit('}', 1)[-1] != 'image':
            continue
        url = node.get('href') or node.get('{http://www.w3.org/1999/xlink}href') or ''
        if not re.match(r'^data:image/(png|jpeg|webp);base64,', url):
            continue
        try:
            size = len(base64.b64decode(url.split(',', 1)[1], validate=True))
        except (ValueError, TypeError):
            continue
        if 0 < size <= 4_000_000 and url not in images:
            images.append(url)
        if len(images) == 4:
            break
    return images


def course_original_reference(task, original, history):
    """The curriculum original stays pinned even after multiple redraws."""
    data = original.get('visual_data') or {}
    svg = data.get('svg') or ''
    images = raster_reference_images(svg)
    base = {'source_task_id': task.get('source_task_id'),
            'visual_id': original.get('visual_id'),
            'visual_summary': data.get('caption') or original.get('reason') or '',
            'representation_type': original.get('representation_type') or '',
            'raster_image_attached': bool(images)}
    if svg and len(svg) <= 24000 and not images:
        base['svg'] = svg
    if images:
        # Preserve vector annotations around an embedded crop, without dumping
        # base64 into the text prompt or duplicating the image content.
        try:
            root = ET.fromstring(svg)
            base['labels'] = [''.join(n.itertext()) for n in root.iter()
                              if n.tag.rsplit('}',1)[-1] == 'text']
        except ET.ParseError:
            pass
    def compact(item):
        return {k:v for k,v in item.items() if k != 'svg' or len(v) <= 24000}
    return {'base':base, 'current':compact(history[-1]) if history else {},
            'shown':[{k:str(v)[:320] for k,v in x.items() if k != 'svg'} for x in history[-8:]]}, images


def triangle_handoff_issues(payload):
    """An explicitly owned triangle must not also be drawn outside its owner."""
    try:
        root=ET.fromstring(payload.get('svg') or '')
        for spec in payload.get('local_geometry') or []:
            if spec.get('kind') != 'triangle_marks':
                continue
            owner=next((n for n in root.iter() if n.get('id')==spec.get('target_id')),None)
            if owner is None or owner.tag.rsplit('}',1)[-1] != 'g':
                continue
            owned=set(owner.iter())
            expected=[float(p[k]) for p in spec['vertices'] for k in ('x','y')]
            for n in root.iter():
                if n in owned or n.tag.rsplit('}',1)[-1] != 'polygon':
                    continue
                values=[float(v) for v in n.get('points','').replace(',',' ').split()]
                if len(values)==6 and len(expected)==6 and all(abs(a-b)<1e-6 for a,b in zip(values,expected)):
                    return ['duplicate_triangle_handoff: triangle_marks draws the entire triangle; remove the matching external polygon and independent vertex circles, and use one empty owner group']
    except (ET.ParseError,TypeError,ValueError,KeyError):
        pass
    return []


def course_reference_plan(task, original, history, raw_candidate, *, problem_text='',
                          student_message='', hint_level=0):
    """First: exact asset. Later: one Tutor variant, never a from-scratch fallback."""
    if not original.get('needs_visual'):
        return {'needs_visual':False, 'visual_type':'none','visual_data':{},
                'visual_contract_attached':True,
                'reason':'The course original is unavailable; a reference variant cannot be generated.'}
    if not original_was_shown(original, history):
        return {**original,'visual_contract_attached':True}
    from ai.tutor_visual_review import review_tutor_visual_candidate
    context, images = course_original_reference(task, original, history)
    plan = review_tutor_visual_candidate(raw_candidate, problem_text=problem_text,
        student_message=student_message, hint_level=hint_level,
        reference_context=context, reference_images=images)
    if plan.get('needs_visual'):
        return {**plan,'visual_contract_attached':True,
                'course_reference_visual_id':original.get('visual_id'),
                'course_reference_task_id':task.get('source_task_id')}
    # A rejected variant never replaces the checked original with another model
    # call or a disconnected deterministic drawing.
    data = {**original.get('visual_data',{}),
            'caption':'The new drawing did not pass the checks. Here is the course original.'}
    return {**original,'visual_data':data,'visual_contract_attached':True,
            'reason':'Reference variant rejected; retained course original.'}
