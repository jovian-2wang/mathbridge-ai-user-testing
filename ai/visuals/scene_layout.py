"""Explicit drawing ownership, carried by the existing Tutor response.

SVG is the authored composition. This contract contains identities and permitted
motions, never a second set of layout coordinates or subject-specific templates.
Only the browser places labels/objects; geometry completion keeps its own writer.
"""
import copy
import json
import math
import re
from xml.etree import ElementTree as ET
from ai.visuals.geometry_handoff import shape_vertices

POSITION_KINDS = {'label_box_fit', 'label_circle_clearance', 'label_object_clearance',
                  'object_slot_layout', 'object_frame_fit'}
INSTRUCTIONS = """
SCENE OWNERSHIP (same response, no additional call):
Return scene_layout={version:1,objects:[...],labels:[...]}. When no SVG is needed,
return version 1 with empty arrays. Choose the composition and its initial SVG
positions freely. The contract declares relationships, NOT duplicate coordinates.
Plan scene_layout BEFORE writing svg. Assign the object, shape and label IDs
there first, then write those exact IDs into the SVG elements. A text label
without its declared id cannot be attached to its owner. Do not invent references
after drawing the SVG. Include headings and explanatory text in this plan too.
Each object is an existing SVG <g> with a unique target_id, mobility 'fixed' or
 'translate', and overlap_with (IDs of other object groups intentionally allowed
to overlap). Include its outlines, fills, labels and guides in that group. Keep
connected mathematical constructions in ONE group; layout only translates whole
groups, never distorts a shape or moves a point independently. Distinct groups
are separated unless overlap_with explicitly allows their overlap. A whole-canvas
background is the only unowned visible shape allowed. Put headings in a fixed group.
Declare EVERY <text> in labels: target_id, owner_id, kind, vertices. A target
may also be a text-only <g> so a value, its unit and translations move together. The owner must
be in the same group. kind='fixed' means retain the authored position (vertices=[]);
'inside' stays inside its explicitly identified shape (vertices=[]). Use
'outside' for a label of a WHOLE partitioned diagram so it cannot be mistaken
for the value of one part; its owner is the whole outline and vertices=[].
'point' uses one vertex index; 'edge' uses two endpoint indices; 'angle' uses
[ray_endpoint,vertex,other_ray_endpoint]. Indices are in the owner's SVG vertex
order, not DOM child order. Line endpoints are 0/1; a circle center is vertex 0.
Angle labels stay inside that specific angle; edge labels keep their position
along their own edge and may move only in its normal direction. Label placement
starts from the original authored position and follows its owner after geometry
completion. Never use the label's position to define mathematical geometry.
Do not also add data-math-x/y/transform or local label/object placement descriptors
for scene-owned text/groups. Geometry bindings remain allowed on shapes. All
related guides and source attachments must be in their mathematical object group.
local_geometry is for mathematical construction only. Scene ownership replaces
all previous instructions to repair label boxes, object slots, or infer ownership.
"""


def wire_schema():
    def obj(props):
        return {'type': 'object', 'properties': props, 'required': list(props), 'additionalProperties': False}
    string = {'type': 'string'}
    return obj({'version': {'type': 'integer', 'enum': [1]},
        'objects': {'type': 'array', 'items': obj({'target_id': string,
            'mobility': {'type': 'string', 'enum': ['fixed', 'translate']},
            'overlap_with': {'type': 'array', 'items': string}})},
        'labels': {'type': 'array', 'items': obj({'target_id': string, 'owner_id': string,
            'kind': {'type': 'string', 'enum': ['fixed', 'inside', 'outside', 'point', 'edge', 'angle']},
            'vertices': {'type': 'array', 'items': {'type': 'integer'}}})}})


def _mul(a, b):
    return (a[0]*b[0]+a[2]*b[1], a[1]*b[0]+a[3]*b[1],
            a[0]*b[2]+a[2]*b[3], a[1]*b[2]+a[3]*b[3],
            a[0]*b[4]+a[2]*b[5]+a[4], a[1]*b[4]+a[3]*b[5]+a[5])


def _matrix(node, parents):
    identity = (1., 0., 0., 1., 0., 0.)
    chain = []
    while node is not None:
        chain.append(node); node = parents.get(node)
    result = identity
    for node in reversed(chain):
        if re.search(r'(?:^|;)\s*transform\s*:', node.get('style', '')):
            raise ValueError('CSS geometry transforms require an explicit SVG transform')
        raw = node.get('transform', '')
        calls = list(re.finditer(r'([A-Za-z]+)\s*\(([^()]*)\)', raw))
        if re.sub(r'([A-Za-z]+)\s*\(([^()]*)\)', '', raw).strip(' ,\t\n'):
            raise ValueError('invalid SVG transform')
        for call in calls:
            k, values = call.groups(); v = [float(x) for x in re.split(r'[\s,]+', values.strip()) if x]
            if not all(math.isfinite(x) for x in v): raise ValueError('nonfinite transform')
            if k == 'matrix' and len(v) == 6: m = tuple(v)
            elif k == 'translate' and len(v) in (1, 2): m = (1, 0, 0, 1, v[0], v[1] if len(v)>1 else 0)
            elif k == 'scale' and len(v) in (1, 2): m = (v[0], 0, 0, v[-1], 0, 0)
            elif k == 'rotate' and len(v) in (1, 3):
                c, s = math.cos(math.radians(v[0])), math.sin(math.radians(v[0])); m = (c, s, -s, c, 0, 0)
                if len(v)==3: m = _mul(_mul((1,0,0,1,v[1],v[2]),m),(1,0,0,1,-v[1],-v[2]))
            elif k in ('skewX', 'skewY') and len(v)==1:
                t = math.tan(math.radians(v[0])); m = (1, t if k=='skewY' else 0, t if k=='skewX' else 0, 1, 0, 0)
            else: raise ValueError('unsupported SVG transform')
            result = _mul(result, m)
    if abs(result[0]*result[3]-result[1]*result[2]) < 1e-12: raise ValueError('singular SVG transform')
    return result


def vertices(node, parents):
    tag = node.tag.rsplit('}', 1)[-1]
    if tag in ('polygon', 'polyline', 'path'): pts = shape_vertices(node)
    elif tag == 'line': pts = [(float(node.get('x1', 0)),float(node.get('y1', 0))), (float(node.get('x2', 0)),float(node.get('y2', 0)))]
    elif tag in ('circle', 'ellipse'): pts = [(float(node.get('cx', 0)), float(node.get('cy', 0)))]
    elif tag == 'rect':
        x,y,w,h = [float(node.get(k, 0)) for k in ('x','y','width','height')]; pts = [(x,y),(x+w,y),(x+w,y+h),(x,y+h)]
    else: raise ValueError('anchor owner must provide explicit vertices')
    m = _matrix(node, parents)
    result = [[m[0]*x+m[2]*y+m[4],m[1]*x+m[3]*y+m[5]] for x,y in pts]
    if not all(math.isfinite(v) for p in result for v in p): raise ValueError('nonfinite anchor')
    return result


def prepare_scene(svg, value, descriptors):
    """Validate membership before any mutation; snapshot original anchors only."""
    if value is None: return None
    if not isinstance(value, dict) or set(value) != {'version','objects','labels'} or type(value['version']) is not int or value['version'] != 1:
        raise ValueError('invalid scene ownership contract')
    scene = copy.deepcopy(value)
    if not isinstance(descriptors,list) or any(not isinstance(d,dict) for d in descriptors):
        raise ValueError('invalid mathematical owner declarations')
    if not isinstance(scene['objects'], list) or not 1 <= len(scene['objects']) <= 40 or not isinstance(scene['labels'], list) or len(scene['labels']) > 120:
        raise ValueError('invalid scene size')
    root = ET.fromstring(svg); parents = {n:p for p in root.iter() for n in p}; ids = {}
    for n in root.iter():
        if n.get('id'):
            if n.get('id') in ids: raise ValueError('duplicate SVG ID')
            ids[n.get('id')] = n
    groups = {}
    for spec in scene['objects']:
        if not isinstance(spec, dict) or set(spec) != {'target_id','mobility','overlap_with'}: raise ValueError('invalid object declaration')
        key = spec['target_id']
        if not isinstance(key,str) or key not in ids or key in groups or ids[key].tag.rsplit('}',1)[-1] != 'g': raise ValueError('objects require distinct SVG groups')
        if spec['mobility'] not in ('fixed','translate') or not isinstance(spec['overlap_with'],list) or any(not isinstance(v,str) for v in spec['overlap_with']): raise ValueError('invalid object motion')
        groups[key] = ids[key]
    def group(n):
        found = []
        while n is not None:
            if n.get('id') in groups: found.append(n.get('id'))
            n = parents.get(n)
        if len(found)>1: raise ValueError('scene objects cannot be nested')
        return found[0] if found else None
    for spec in scene['objects']:
        group(groups[spec['target_id']])
        if set(spec['overlap_with']) - groups.keys() or spec['target_id'] in spec['overlap_with']: raise ValueError('invalid overlap relation')
        if groups[spec['target_id']].get('data-math-transform'): raise ValueError('layout and geometry cannot both own a group transform')
    labels = set(); covered_text = set()
    for spec in scene['labels']:
        if not isinstance(spec,dict) or set(spec) != {'target_id','owner_id','kind','vertices'}: raise ValueError('invalid label declaration')
        key,owner,kind = spec['target_id'],spec['owner_id'],spec['kind']
        if not isinstance(key,str) or not isinstance(owner,str) or key in labels or key not in ids or owner not in ids or ids[key].tag.rsplit('}',1)[-1] not in {'text','g'}: raise ValueError('invalid label identity')
        texts = {n for n in ids[key].iter() if n.tag.rsplit('}',1)[-1]=='text'}
        if not texts or covered_text & texts or any(n.tag.rsplit('}',1)[-1] not in {'g','text','tspan','title','desc'} for n in ids[key].iter()):
            raise ValueError('a label must own distinct text, never mathematical shapes')
        covered_text.update(texts)
        if kind not in {'fixed','inside','outside','point','edge','angle'}: raise ValueError('invalid label relation')
        if group(ids[key]) is None or group(ids[key]) != group(ids[owner]): raise ValueError('label and owner must belong to the same object')
        if any(ids[key].get('data-math-'+a) is not None for a in ('x','y','dx','dy','transform')): raise ValueError('label position has two writers')
        indexes = spec['vertices']; count = {'fixed':0,'inside':0,'outside':0,'point':1,'edge':2,'angle':3}[kind]
        if not isinstance(indexes,list) or len(indexes)!=count or len(set(indexes))!=count or any(type(i) is not int or i<0 for i in indexes): raise ValueError('invalid anchor vertex indices')
        spec['object_id'] = group(ids[key])
        if count:
            points = vertices(ids[owner],parents)
            if any(i>=len(points) for i in indexes): raise ValueError('unknown anchor vertex')
            spec['original_anchor'] = [points[i] for i in indexes]
        labels.add(key)
    geometry = {'path','line','rect','circle','ellipse','polygon','polyline','text','use','image'}
    view = [float(v) for v in root.get('viewBox','').replace(',',' ').split()]
    for n in root.iter():
        tag = n.tag.rsplit('}',1)[-1]
        ancestors=[];p=n
        while p is not None: ancestors.append(p.tag.rsplit('}',1)[-1]);p=parents.get(p)
        if set(ancestors)&{'defs','clipPath','mask','marker','symbol'}:continue
        if tag=='text' and n not in covered_text: raise ValueError('every visible label needs an explicit owner')
        if tag in geometry and group(n) is None:
            background = tag=='rect' and parents.get(n) is root and len(view)==4 and not n.get('transform') and n.get('fill')!='none'
            if background:
                try: background = float(n.get('x',0))==view[0] and float(n.get('y',0))==view[1] and all(n.get(k)=='100%' or float(n.get(k,0))==v for k,v in [('width',view[2]),('height',view[3])])
                except ValueError: background=False
            if not background: raise ValueError('unowned visible SVG element')
        for attr,expression in n.attrib.items():
            if attr.startswith('data-math-'):
                for ref in re.findall(r'\b([A-Za-z][A-Za-z0-9_]*)\.',expression):
                    if ref in labels or ids.get(ref) in covered_text: raise ValueError('mathematical geometry must not depend on movable text')
                    if ref in ids and group(n)!=group(ids[ref]): raise ValueError('connected geometry must share one object')
    for spec in descriptors:
        if not isinstance(spec,dict):continue
        if spec.get('kind') in POSITION_KINDS: raise ValueError('legacy placement and scene layout cannot both write positions')
        if spec.get('kind')=='source_transform' and spec.get('attach'):
            a,b=ids.get(spec.get('target_id')),ids.get(spec['attach'].get('target_id'))
            if a is None or b is None or group(a)!=group(b):raise ValueError('attached source pieces must share one object')
    return scene


def finish_scene(svg, scene):
    """Carry the validated graph to browser layout after final geometry completion."""
    if scene is None: return svg
    root = ET.fromstring(svg);parents={n:p for p in root.iter() for n in p};ids={n.get('id'):n for n in root.iter() if n.get('id')}
    for label in scene['labels']:
        if label['target_id'] not in ids or label['owner_id'] not in ids: raise ValueError('geometry completion removed an owned element')
        if label['vertices']:
            pts=vertices(ids[label['owner_id']],parents)
            try: label['anchor']=[pts[i] for i in label['vertices']]
            except IndexError:raise ValueError('geometry completion changed anchor identity')
    root.set('data-scene-layout',json.dumps(scene,separators=(',',':'),ensure_ascii=False))
    ET.register_namespace('', 'http://www.w3.org/2000/svg')
    return ET.tostring(root,encoding='unicode')


COORDINATE_ATTRIBUTES = {'x','y','x1','x2','y1','y2','cx','cy','r','rx','ry','width','height','dx','dy','d','points','transform'}


def complete_scene_geometry(svg, descriptors, complete_local, diagnostics):
    """Evaluate mathematical owners in dependency order, with one writer each.

    Local construction and arithmetic are existing executors. This compiler
    orders their invocations instead of repeatedly overwriting whole SVGs.
    """
    from ai.visuals.svg_arithmetic import apply_arithmetic
    from ai.visuals.measured_diagrams import KINDS
    root=ET.fromstring(svg);parents={n:p for p in root.iter() for n in p}
    ids={n.get('id'):n for n in root.iter() if n.get('id')}; tasks={}; owners={}
    def bindings(n):
        return [v for k,v in n.attrib.items() if k.startswith('data-math-') and k[10:] in COORDINATE_ATTRIBUTES]
    # Source copies have already been resolved atomically; later geometry must
    # not write a second construction into that same subtree.
    source_nodes={n for d in descriptors if d.get('kind')=='source_transform'
                  for n in ids[d['target_id']].iter()}
    local_descriptors=[d for d in descriptors if d.get('kind') not in KINDS | {'source_transform'}]
    declared={d.get('target_id') for d in local_descriptors}
    for n in root.iter():
        if n.get('data-countable-grid')=='true' and n.get('id') not in declared:
            local_descriptors.append({'kind':'countable_grid','target_id':n.get('id')})
        if n.get('data-layer-count') is not None and n.get('id') not in declared:
            local_descriptors.append({'kind':'prism_layers','target_id':n.get('id'),'count':int(n.get('data-layer-count')),'height':float(n.get('data-stack-height'))})
    cohorts={}
    for d in local_descriptors:
        key=d.get('target_id');node=ids.get(key)
        if node is None:raise ValueError('mathematical owner is missing')
        members=set(node.iter())
        if members & source_nodes or any(n in owners or bindings(n) for n in members):
            raise ValueError('mathematical coordinates have competing writers')
        comparison=(d.get('kind'),d.get('comparison_id')) if d.get('comparison_id') else None
        task_key=cohorts.setdefault(comparison,key) if comparison else key
        tasks.setdefault(task_key,{'kind':'local','descriptors':[],'reads':set()})['descriptors'].append(d)
        if len(tasks[task_key]['descriptors'])>12:raise ValueError('too many comparison owners')
        for n in members:owners[n]=task_key
    sequence=0
    for n in root.iter():
        expressions=bindings(n)
        if not expressions:continue
        if n in source_nodes or n in owners:raise ValueError('mathematical coordinates have competing writers')
        if not n.get('id'):
            while 'scene-coordinate-'+str(sequence) in ids:sequence+=1
            n.set('id','scene-coordinate-'+str(sequence));ids[n.get('id')]=n
        key=n.get('id');tasks[key]={'kind':'arithmetic','expressions':expressions,'reads':set()};owners[n]=key
    variables={}
    for d in root.get('data-math-vars','').split(';'):
        if '=' in d:
            key,expr=d.split('=',1);variables[key.strip()]=expr
    def refs(expression, visiting=None):
        visiting=set() if visiting is None else visiting
        found=set(re.findall(r'\b([A-Za-z][A-Za-z0-9_]*)\.',expression))
        for name in re.findall(r'(?<![.\w])([A-Za-z][A-Za-z0-9_]*)\b',expression):
            if name in variables:
                if name in visiting:raise ValueError('cyclic coordinate variables')
                found.update(refs(variables[name],visiting|{name}))
        return found
    for key,t in tasks.items():
        if t['kind']=='arithmetic':read=set().union(*(refs(e) for e in t['expressions']))
        else:
            read={d[k] for d in t['descriptors'] for k in ('polygon_id','sector_id') if d.get(k)}
        for other in read:
            if other not in ids:raise ValueError('unknown mathematical dependency')
            producer=owners.get(ids[other])
            if producer and producer!=key:t['reads'].add(producer)
            elif producer==key and t['kind']=='local':raise ValueError('cyclic mathematical ownership')
    order=[];pending=set(tasks)
    while pending:
        ready=sorted(k for k in pending if not tasks[k]['reads'] & pending)
        if not ready:raise ValueError('cyclic mathematical ownership')
        order.extend(ready);pending.difference_update(ready)
    result=ET.tostring(root,encoding='unicode');actions=[]
    for key in order:
        task=tasks[key]
        if task['kind']=='arithmetic':
            result,ds=apply_arithmetic(result,target_ids={key});diagnostics.extend(ds)
            if any(d.get('status')=='skipped' for d in ds):raise ValueError('coordinate binding could not be evaluated')
        else:
            result,done=complete_local(result,task['descriptors'],diagnostics,infer_owners=False);actions.extend(done)
            if any(d.get('status') in {'invalid','skipped'} for d in diagnostics):raise ValueError('mathematical owner could not be completed')
    if not any(t['kind']=='arithmetic' for t in tasks.values()):
        result,ds=apply_arithmetic(result,target_ids=set());diagnostics.extend(ds)
        if any(d.get('status')=='skipped' for d in ds):raise ValueError('mathematical constraints could not be evaluated')
    diagnostics.append({'kind':'scene_dependency_order','status':'applied','order':order})
    return result,actions
