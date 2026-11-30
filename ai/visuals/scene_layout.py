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
SCENE OWNERSHIP - INLINE HANDOFF (same response, no additional call):
Return scene_layout={"version":2}. The SVG itself is the ONE membership and
relationship source; do not generate a separate objects/labels inventory.
Keep your existing contextual objects, composition, colors, initial positions,
representation choice and explanation. This changes only the geometry handoff.
Put each connected construction, its guides and its labels in an SVG group
with data-scene-object="translate" and an id. This permits only the existing
browser layout to translate the complete mathematical object after construction;
it never changes the internal shape, scale or incidence. Reserve "fixed" for
headings/captions or a genuinely immovable frame, not the initial position of
a shape whose final geometry depends on constraints. Put headings in a
separate fixed group. Nested geometry-only groups are allowed; scene objects
must not nest. Layout may translate a whole object but never individual points.
For a multi-line heading use one text-only <g data-label-kind="fixed"> block,
so its lines retain their authored grouping. Separate headings use separate blocks.
Place a whole-canvas background directly under svg, before the scene objects;
it is a paint plane, never the heading's geometry or a collision obstacle.
Only that background and defs may sit outside scene objects.
If distinct objects deliberately overlap, declare data-overlap-with="other_id".
Declare EVERY text's role DIRECTLY on its <text>:
data-label-kind="fixed|point|edge|angle|inside|outside|segment", data-label-owner="shape_id",
and data-label-vertices="indices" when required. The owner is the ACTUAL shape:
line, polygon, polyline, straight path, rectangle or circle, never a container
with several unrelated shapes. Inside/outside may instead name a dedicated
construction group to refer to its final complete outline.
For a label belonging to the enclosing subject/collection group, use
data-label-owner="parent" on a direct child text with kind=outside (or inside
for a group caption). This refers structurally to that actual parent, without
inventing a second ID. Put the subject's geometry and its label in that group.
An inside/outside caption's enclosing subject is its default owner if a named
reference is absent. A label for an individual geometric point/edge/angle still
needs that exact existing owner and cannot fall back to a container.
For inside, name the actual closed SHAPE domain, not a membership group.
A group caption retains its authored position; it does not mean inside an
incidental shape. A symbol printed on an object names that object's surface
path/rectangle/circle directly, even when the object has several other parts.
The owner's ID must exist in this SVG. Only headings and nonmathematical
captions use fixed, with no owner/vertices needed. A dimension, number of layers,
angle value or tick value MUST declare its actual mathematical owner, not fixed.
For an extruded solid, base dimensions can own edges of the top boundary and a
layer-count label can own the outside of the complete construction group.
Point uses one vertex index; edge uses two; angle uses ray-endpoint,vertex,other
ray-endpoint. A polygon's indices follow its points order. Line endpoints are
0 and 1; a circle center is 0. Inside/outside use no vertex indices. A text-only
group may carry the relationship when a value and its unit must move together.
Only independent page/region headings retain their position (kind=fixed).
An object/axis caption declares outside/segment on that object/axis; a symbol
printed on an object declares inside on its physical surface. Do not omit these
roles on text inside a repeated prototype. A freestanding line's edge annotation
is lowered to the existing midpoint callout; a closed shape's edge keeps its
boundary relation. Guides consume the measured surface's coordinates, never a
surrounding decorative frame's independently authored dimensions.
Label positions are authored once in the SVG. Geometry completion transfers
their anchors; the browser alone resolves label clearance. Never bind text x/y
with data-math-* or add local label/object position-repair descriptors.

local_geometry retains the existing mathematical constructors. A construction
scope contains geometry ONLY, not labels or unrelated guides. The runtime also
accepts a containing scene object with one declared polygon boundary and isolates
that geometry; other members retain their IDs and original positions.
For fraction_bars and ratio_tape, row_target_ids lists the SVG group ID for EACH
entry of bars/rows in the SAME order. Put each row's geometry in that group.
The overall target_id identifies the collection relation; it need not name an
extra SVG container when rows belong to separate scene objects. Labels remain in their scene object
and name the row group as outside owner. Never reference just the first cell
for a whole-row quantity. Author only the cells/partitions the descriptor owns.
One row may be placed beside another or below it; row IDs define membership,
not proximity, color or an assumed vertical layout.
For fraction_bars, existing cells define the row's measured surface. Use
frame_ids=null for populated rows. For empty cell groups, frame_ids names one
authored rectangle per row in the same order, defining x/y/width/height.
For an equal-whole comparison, declare ONE shared width and height in the
root data-math-vars for that comparison. Bind each row's cell widths to that
shared width divided by its denominator, and cell x positions to its own
origin plus the same cell width times the cell index. Bind the physical whole
boundary and its contours to those SAME dimensions using the existing
data-math-* expressions. Do not independently estimate the width of each whole
from its number of cells. Separate example/original comparisons have separate
variable names, even when they share one canvas. The existing arithmetic
evaluates these bindings before the fraction constructor reads its surface.
Put each frame OUTSIDE its row_target_ids construction group but inside the
same scene object. Keep silhouettes, decoration and labels outside that group;
only its partition cells/fills are replaced. Use a separate group (possibly
empty) for those cells. Put decorative contours after the cells in SVG paint
order. Authored geometry is the size source: existing cell surfaces retain their
aspect ratio; empty groups use their frames. Do not emit competing
width/height/whole_shape values.
Use untransformed coordinates for these existing collection constructors.
For ratio_tape, row.count counts equal RATIO UNITS, not the unknown actual
quantity in a row. A total is distributed over the sum of these unit counts.
Keep unit counts, amount per unit, and actual row amounts distinct in labels,
captions and matched_hint. Until the scale is known, label counts as ratio
units/parts; never call them that many actual items. Decorative interest icons
do not change what one mathematical unit represents.
triangle_marks construction=from_vertices DECORATES the final authored boundary;
its arithmetic bindings run first. Other triangle constructions OWN the boundary
coordinates. Their construction_frame=[x,y,width,height] explicitly reserves
space for the result, independently of the seed polygon's vertex positions.
The seed vertices supply only edge orientation, vertex order and handedness;
they are NOT the construction frame. Use null for construction=from_vertices.
Do not add a competing data-math-points writer to a constructed boundary.
Every triangle_marks fact belongs ONLY to the three boundary vertices/edges.
right_vertices means a triangle INTERIOR corner formed by two boundary edges.
A perpendicular guide meeting an edge has a different angle owner; its junction
is not a triangle vertex. Declare a right-angle glyph on its <polyline> using
data-right-angle="first_line_id second_line_id", data-ray-ends="0 1" (the chosen
endpoint index of each line pointing away from their intersection), and
data-marker-size="size_in_svg_units". The runtime constructs the glyph from
those final lines. Do not independently bind this glyph's points or assert the
junction in right_vertices. An angle label owned by this glyph refers to the
intersection of its two rays; the runtime supplies that semantic point anchor.
Explanatory sentences belong in the caption.
Use no triangle_marks descriptor for a
plain authored triangle that needs no boundary marks or boundary construction.
Use side_lengths only for construction=sides; otherwise leave it null.
Dependent guides must reference the final shape's x0/y0, x1/y1, ... attributes,
not duplicate pre-construction coordinates. Known unequal angle values do not
assert equality: use meaning=indicator for arcs identifying their corners,
meaning=equality only for a given equal-angle fact.
Let triangle_marks create the declared marks. If you author a separate angle
path, list its ID in that mark's glyph_ids; otherwise use an empty glyph_ids list.
Every mark consumes the final boundary vertex, including colored indicator arcs.
For a one-dimensional number line, put data-axis-range="minimum maximum" on the axis LINE.
Its actual two endpoints map to those values. Arrowheads are decorations; do
not extend the mathematical line past that interval. Put data-axis-source="axis_id"
and data-axis-value="number" on every tick LINE and plotted point CIRCLE.
For every displacement guide (LINE or open absolute M/L/Q/C PATH), use data-axis-source="axis_id", data-axis-from="origin_id"
and data-axis-delta="signed_change". The origin can be a valued point or tick,
or a prior displacement whose END value is the next start. It already carries its value;
the runtime derives both jump endpoints from that point and the shared scale.
It preserves the authored perpendicular offset, colors and marker style.
Also declare that displacement in local_geometry as kind=axis_displacement,
target_id=its guide ID, axis_id, start_id and delta (the GIVEN signed change).
This is a typed relation, not a request to draw a second arrow. Keep a polygon
arrowhead's tip exactly incident on its shaft endpoint, or use an SVG marker.
Every quantified displacement, including a dashed curve without an arrowhead,
must carry its numeric relation;
untyped arrows are rejected, since their length cannot be checked as a value.
Withholding a result label must never shorten, detach or rescale a quantified
operation. Preserve the given operation's geometry and leave its result text
for the learner; an arrow icon detached from the scale is not a unit step.
Do not independently bind these members' coordinates with data-math-* or repeat
number_line_ticks descriptors. Keep the axis_displacement relation even when
no other constructor is needed. A tick label uses kind=point, owner=its tick ID, vertices="1".
Use actual ID attributes on every referenced shape. Do not print a hidden answer.
Only the documented perpendicular constraint belongs in data-math-constraints.
When a perpendicular construction represents two GIVEN lengths, include their
length_ratio in that constraint. Perpendicularity alone does not encode their
relative lengths. The boundary and height must read the same constrained points;
numeric labels cannot substitute for this mathematical relation or justify
retaining inconsistent seed coordinates.
For a separate planar layer of a prism, put data-grid-source="prism_target_id"
on the separate layer's RECT or POLYGON boundary, never on the source prism.
Draw that boundary once; do not separately draw its cells, mesh lines or a second
grid descriptor. The runtime inherits the source top_grid counts into the
layer's authored boundary. Keep its labels in the same scene object, outside
any geometry-only group. Whole and detail then have ONE source of cell counts.
For a segment callout that needs an explicit leader, declare kind=segment with
its LINE owner and no vertex indices. It compiles to the semantic midpoint.
Use this for a measured line inside a filled figure, where clearance can move
text far from that line. Ordinary edge labels retain their original edge
relationship and do not acquire a leader. No authored text positions change.
Triangle side/angle facts belong to the existing local_geometry descriptor.
These handoff rules supersede earlier instructions to put labels outside their
owning scene object or to give label coordinates to geometry repair functions.
No extra model calls, stock diagrams, topic classifiers or fixed layouts.
"""


def wire_schema():
    return {'type':'object','properties':{'version':{'type':'integer','enum':[2]}},
            'required':['version'],'additionalProperties':False}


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
    if tag=='path' and node.get('data-axis-from') is not None:
        from ai.visuals.scene_contract import axis_path
        commands=axis_path(node);pts=[commands[0][1][0],commands[-1][1][-1]]
    elif tag in ('polygon', 'polyline', 'path'): pts = shape_vertices(node)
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
    """Compile coordinate producers and read-only/decorating consumers once.

    A constructor, an arithmetic binding and a label are different owners. A
    decoration consumes final shape coordinates; it is not another writer of
    those coordinates. The browser still exclusively owns presentation.
    """
    from ai.visuals.svg_arithmetic import apply_arithmetic
    from ai.visuals.measured_diagrams import KINDS
    from ai.visuals.scene_contract import validate_tick_frame, retain_boundary_identity, complete_relation
    root=ET.fromstring(svg)
    ids={n.get('id'):n for n in root.iter() if n.get('id')};tasks={};owners={}
    def bindings(n):
        return [v for k,v in n.attrib.items() if k.startswith('data-math-') and k[10:] in COORDINATE_ATTRIBUTES]
    source_nodes={n for d in descriptors if d.get('kind')=='source_transform'
                  for n in ids[d['target_id']].iter()}
    specs=[copy.deepcopy(d) for d in descriptors if d.get('kind') not in KINDS | {'source_transform'}]
    declared={d.get('target_id') for d in specs}
    # Inline markers are defaults for otherwise unowned geometry. An explicit
    # constructor may have been lowered into a private scope under the same
    # labeled row, so comparing container IDs alone creates a second writer.
    explicit_geometry={n for d in specs if d.get('_coordinate_role') in {'construct','construct_members'}
                       for n in ids[d['target_id']].iter()
                       if n.tag.rsplit('}',1)[-1] in {'rect','circle','line','path','polygon','polyline','ellipse'}}
    for n in root.iter():
        if n.get('data-countable-grid')=='true' and n.get('id') not in declared:
            cells={c for c in n.iter() if c.tag.rsplit('}',1)[-1]=='rect'}
            if cells and cells<=explicit_geometry:
                diagnostics.append({'kind':'coordinate_provider','target_id':n.get('id'),
                                    'status':'resolved','provider':'explicit_collection'})
            else:specs.append({'kind':'countable_grid','target_id':n.get('id')})
        if n.get('data-layer-count') is not None and n.get('id') not in declared:
            specs.append({'kind':'prism_layers','target_id':n.get('id'),'count':int(n.get('data-layer-count')),'height':float(n.get('data-stack-height'))})
    cohorts={}
    for d in specs:
        key=d.get('target_id');node=ids.get(key)
        if node is None:raise ValueError('mathematical owner is missing')
        members=set(node.iter())|{ids[k] for k in d.get('_write_ids',[])};role=d.get('_coordinate_role')
        boundary=ids.get(d.get('_boundary_id'))
        read_ids=set(d.get('_read_ids',[]))
        if role=='validate_collection':
            members=set();read_ids=set(d['_unit_ids'])
            kind='validate_collection';task_key='collection:'+key
        elif d.get('kind')=='number_line_ticks':
            members=set();read_ids={key}|{t['tick_id'] for t in d.get('ticks',[])}
            kind='validate_ticks';task_key='frame:'+key
        else:
            kind='relation' if d.get('kind') in {'scene_grid','scene_right_angle','scene_axis_member','scene_midpoint','scene_boundary_trace','scene_endpoint_glyph','scene_dimension'} else 'local'
            if role in {'decorate','augment'}:
                members.discard(boundary);read_ids.add(d['_boundary_id'])
            elif role=='construct' and boundary is not None:
                # The explicit construction owns its boundary. Arithmetic on
                # that same boundary is an authored seed, never a later writer.
                removed=[]
                for attr in list(boundary.attrib):
                    if attr.startswith('data-math-') and attr[10:] in COORDINATE_ATTRIBUTES:
                        removed.append(attr);del boundary.attrib[attr]
                if removed:diagnostics.append({'kind':'coordinate_provider','status':'resolved',
                    'target_id':d['_boundary_id'],'provider':d['kind'],'seed_bindings':removed})
            if members & source_nodes or any(n in owners or (bindings(n) and role!='construct_members') for n in members):
                raise ValueError('mathematical coordinates have competing writers')
            comparison=(d.get('kind'),d.get('comparison_id')) if d.get('comparison_id') else None
            task_key=cohorts.setdefault(comparison,key) if comparison else key
        task=tasks.setdefault(task_key,{'kind':kind,'descriptors':[],'reads':set(),'read_ids':set()})
        task['descriptors'].append(d);task['read_ids'].update(read_ids)
        if role=='construct_members':
            task.setdefault('seed_ids',set()).update(n.get('id') for n in members if bindings(n))
            task.setdefault('seed_expressions',[]).extend(e for n in members for e in bindings(n))
        if len(task['descriptors'])>12:raise ValueError('too many comparison owners')
        for n in members:owners[n]=task_key
    sequence=0
    for n in root.iter():
        expressions=bindings(n)
        if not expressions:continue
        if n in owners and n.get('id') in tasks[owners[n]].get('seed_ids',set()):continue
        if n in source_nodes or n in owners:raise ValueError('mathematical coordinates have competing writers')
        if not n.get('id'):
            while 'scene-coordinate-'+str(sequence) in ids:sequence+=1
            n.set('id','scene-coordinate-'+str(sequence));ids[n.get('id')]=n
        key=n.get('id');tasks[key]={'kind':'arithmetic','expressions':expressions,'reads':set()};owners[n]=key
    variables={}
    for item in root.get('data-math-vars','').split(';'):
        if '=' in item:
            key,expr=item.split('=',1);variables[key.strip()]=expr
    def refs(expression, visiting=None):
        visiting=set() if visiting is None else visiting
        found=set(re.findall(r'\b([A-Za-z][A-Za-z0-9_]*)\.',expression))
        for name in re.findall(r'(?<![.\w])([A-Za-z][A-Za-z0-9_]*)\b',expression):
            if name in variables:
                if name in visiting:raise ValueError('cyclic coordinate variables')
                found.update(refs(variables[name],visiting|{name}))
        return found
    for key,task in tasks.items():
        if task['kind']=='arithmetic':read=set().union(*(refs(e) for e in task['expressions']))
        else:
            read=task['read_ids']|{d[k] for d in task['descriptors'] for k in ('polygon_id','sector_id') if d.get(k)}
            for expression in task.get('seed_expressions',[]):read.update(refs(expression))
        for other in read:
            if other not in ids:raise ValueError('unknown mathematical dependency')
            producer=owners.get(ids[other])
            if producer and producer!=key:task['reads'].add(producer)
            elif producer==key and task['kind']!='arithmetic' and other not in task.get('seed_ids',set()):raise ValueError('cyclic mathematical ownership')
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
        elif task['kind']=='validate_collection':
            actual=ET.fromstring(result);actual_ids={n.get('id'):n for n in actual.iter() if n.get('id')}
            for d in task['descriptors']:
                owner=actual_ids[d['target_id']]
                units=[n for n in owner if n.get('id') in d['_unit_ids']]
                if len(units)!=d['_count']:raise ValueError('authored collection count changed')
                diagnostics.append({'kind':'ratio_tape','target_id':d['target_id'],
                                    'status':'validated','reason':'authored_compound_units','count':len(units)})
        elif task['kind']=='validate_ticks':
            for d in task['descriptors']:diagnostics.append(validate_tick_frame(result,d))
        elif task['kind']=='relation':
            for d in task['descriptors']:
                result=complete_relation(result,d);actions.append(d['kind'])
                diagnostics.append({'kind':d['kind'],'target_id':d['target_id'],'status':'applied'})
        else:
            if task.get('seed_ids'):
                result,ds=apply_arithmetic(result,target_ids=task['seed_ids']);diagnostics.extend(ds)
                if any(d.get('status')=='skipped' for d in ds):raise ValueError('construction seed could not be evaluated')
                seed_root=ET.fromstring(result)
                for n in seed_root.iter():
                    if n.get('id') in task['seed_ids']:
                        for attr in list(n.attrib):
                            if attr.startswith('data-math-') and attr[10:] in COORDINATE_ATTRIBUTES:del n.attrib[attr]
                result=ET.tostring(seed_root,encoding='unicode')
            before=result;offset=len(diagnostics)
            if any(d.get('_frame_id') or d.get('_cell_ids') for d in task['descriptors']):
                frame_root=ET.fromstring(result)
                frame_nodes={n.get('id'):n for n in frame_root.iter() if n.get('id')}
                for d in task['descriptors']:
                    if not d.get('_frame_id') and not d.get('_cell_ids'):continue
                    frame=frame_nodes.get(d.get('_frame_id'))
                    # The existing collection renderer works in canvas coordinates.
                    # Keep the original authored frame as its only size provider.
                    frame_parents={n:p for p in frame_root.iter() for n in p}
                    if (frame is not None and _matrix(frame,frame_parents)!=(1,0,0,1,0,0)) or _matrix(frame_nodes[d['target_id']],frame_parents)!=(1,0,0,1,0,0):
                        raise ValueError('fraction construction requires an untransformed authored frame')
                    if frame is not None:
                        d.update({k:float(frame.get(k,'0')) for k in ('x','y','width','height')})
                        if not all(math.isfinite(d[k]) for k in ('x','y','width','height')) or min(d['width'],d['height'])<=0:
                            raise ValueError('invalid fraction frame')
                    # Existing cells declare the measured surface within the
                    # reference whole. The outer physical frame may also own
                    # structural bands/edges, so it cannot enlarge that surface.
                    # Empty construction groups read the frame itself.
                    cells=[frame_nodes[k] for k in d.get('_cell_ids',[])]
                    if cells and (frame is None or all(b['numerator']<=b['denominator'] for b in d['bars'])):
                        if any(_matrix(c,frame_parents)!=(1,0,0,1,0,0) for c in cells):
                            raise ValueError('fraction cells require an untransformed surface')
                        boxes=[tuple(float(c.get(k,'0')) for k in ('x','y','width','height')) for c in cells]
                        if any(not all(math.isfinite(v) for v in b) or min(b[2:])<=0 for b in boxes):
                            raise ValueError('invalid fraction cell surface')
                        left=min(b[0] for b in boxes);top=min(b[1] for b in boxes)
                        right=max(b[0]+b[2] for b in boxes);bottom=max(b[1]+b[3] for b in boxes)
                        if frame is not None and (left<d['x']-.01 or top<d['y']-.01 or right>d['x']+d['width']+.01 or bottom>d['y']+d['height']+.01):
                            raise ValueError('fraction surface exceeds its reference frame')
                        d.update(x=left,y=top,width=right-left,height=bottom-top)
                    d['row_gap']=0
                    d.pop('whole_shape',None)
                # Equal-whole comparisons cannot silently shrink only their
                # mathematical cells while leaving the authored physical whole
                # larger. The source owns these surfaces; contradictory extents
                # are invalid input, not a request for a position/size patch.
                comparison_surfaces={}
                for d in task['descriptors']:
                    if d.get('kind')!='fraction_bars' or not d.get('comparison_id') or not d.get('_cell_ids'):continue
                    if any(b['numerator']>b['denominator'] for b in d['bars']):continue
                    comparison_surfaces.setdefault(d['comparison_id'],[]).append((d['width'],d['height']))
                for surfaces in comparison_surfaces.values():
                    if any(not all(math.isclose(a,b,rel_tol=1e-6,abs_tol=.01) for a,b in zip(surfaces[0],s)) for s in surfaces[1:]):
                        raise ValueError('fraction comparison has unequal authored whole surfaces')
            result,done=complete_local(result,task['descriptors'],diagnostics,infer_owners=False);actions.extend(done)
            if any(d.get('status') in {'invalid','skipped'} for d in diagnostics[offset:]):raise ValueError('mathematical owner could not be completed')
            result=retain_boundary_identity(before,result,task['descriptors'])
    if not any(t['kind']=='arithmetic' for t in tasks.values()):
        result,ds=apply_arithmetic(result,target_ids=set());diagnostics.extend(ds)
        if any(d.get('status')=='skipped' for d in ds):raise ValueError('mathematical constraints could not be evaluated')
    # Validate the constructed mathematical surface, not only successful
    # execution of a constructor. Example rows use this same owned path.
    final_root=ET.fromstring(result);final_ids={n.get('id'):n for n in final_root.iter() if n.get('id')}
    for d in descriptors:
        if d.get('kind')!='fraction_bars' or len(d.get('bars',[]))!=1 or not d.get('_cell_ids'):continue
        bar=d['bars'][0];numerator=bar['numerator'];denominator=bar['denominator']
        if numerator>denominator:continue
        cells=[n for n in final_ids[d['target_id']] if n.tag.rsplit('}',1)[-1]=='rect']
        if len(cells)!=denominator or sum(n.get('fill','').lower()==bar['fill'].lower() for n in cells)!=numerator:
            raise ValueError('constructed fraction cells disagree with their mathematical value')
        dimensions=[(float(n.get('width')),float(n.get('height'))) for n in cells]
        if any(not all(math.isclose(a,b,rel_tol=1e-6,abs_tol=.01) for a,b in zip(dimensions[0],s)) for s in dimensions[1:]):
            raise ValueError('constructed fraction cells are not equal parts')
    diagnostics.append({'kind':'scene_dependency_order','status':'applied','order':order})
    return result,actions
