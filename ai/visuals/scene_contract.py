"""Lower the existing Tutor SVG into one geometry/annotation ownership graph.

This is a handoff adapter, not a drawing generator. Authored positions, paint,
context and choice of representation remain in the original SVG. Constructors
receive only their geometry scope; labels retain their own coordinate frame.
"""
import copy
import math
import re
from xml.etree import ElementTree as ET

NS = '{http://www.w3.org/2000/svg}'
SHAPES = {'path', 'line', 'polygon', 'polyline', 'rect', 'circle', 'ellipse'}
HIDDEN = {'defs', 'marker', 'mask', 'clipPath', 'symbol'}


def tag(node):
    return node.tag.rsplit('}', 1)[-1]


def _inverse(m):
    a,b,c,d,e,f=m;det=a*d-b*c
    if abs(det)<1e-12:raise ValueError('singular label coordinate frame')
    return d/det,-b/det,-c/det,a/det,(c*f-d*e)/det,(b*e-a*f)/det


def lower_scene(svg, value, descriptors):
    """Version 2 carries membership and label relations ON the SVG nodes.

    Version 1 remains readable. No missing v1 identities are guessed from text,
    proximity or problem topics. A valid old scene uses its original contract.
    """
    if not isinstance(value, dict) or value.get('version') != 2:
        return svg,value,descriptors
    if value != {'version':2}:raise ValueError('invalid inline scene contract')
    if not isinstance(descriptors,list) or any(not isinstance(d,dict) for d in descriptors):
        raise ValueError('invalid mathematical owner declarations')
    from ai.visuals.scene_layout import _matrix, _mul
    root=ET.fromstring(svg);parents={n:p for p in root.iter() for n in p}
    ids={};serial=0
    for n in root.iter():
        if n.get('id'):
            if n.get('id') in ids:raise ValueError('duplicate SVG ID')
            ids[n.get('id')]=n
    def identity(n):
        nonlocal serial
        if not n.get('id'):
            while f'scene-node-{serial}' in ids:serial+=1
            n.set('id',f'scene-node-{serial}');ids[n.get('id')]=n;serial+=1
        return n.get('id')
    def excluded(n):
        while n is not None:
            if tag(n) in HIDDEN:return True
            n=parents.get(n)
        return False
    objects=[];object_nodes=set()
    for n in root.iter():
        motion=n.get('data-scene-object')
        if motion is not None:
            if tag(n)!='g' or motion not in {'fixed','translate'}:raise ValueError('invalid scene object')
            object_nodes.add(n);objects.append({'target_id':identity(n),'mobility':motion,
                'overlap_with':n.get('data-overlap-with','').split()})
    if not objects:raise ValueError('SVG needs explicit object membership')
    def object_of(n):
        while n is not None:
            if n in object_nodes:return n
            n=parents.get(n)
        return None
    specs=copy.deepcopy(descriptors)
    # A constructor target is not the complete scene object. Lower a declared
    # boundary into a private construction group, leaving all other members in
    # place. This does not move them or ask the constructor to recreate them.
    boundary_alias={}
    for d in specs:
        if d.get('kind') not in {'triangle_marks','prism_layers'}:continue
        target=ids.get(d.get('target_id'))
        if target is None:raise ValueError('missing construction target')
        if tag(target)=='polygon':boundary=target
        elif tag(target)=='g':
            boundaries=[n for n in target if tag(n)=='polygon']
            if len(boundaries)!=1:raise ValueError('construction needs one explicit boundary')
            boundary=boundaries[0]
        else:raise ValueError('construction target must identify its boundary')
        boundary_id=identity(boundary);boundary_alias[identity(target)]=boundary_id
        parent=parents[boundary];index=list(parent).index(boundary)
        scope=ET.Element(NS+'g');scope_id=identity(scope)
        parent.remove(boundary);scope.append(boundary);parent.insert(index,scope)
        parents[scope]=parent;parents[boundary]=scope
        d['target_id']=scope_id;d['_boundary_id']=boundary_id
        if d['kind']=='triangle_marks':
            d['_coordinate_role']='decorate' if (d.get('construction') or 'from_vertices')=='from_vertices' else 'construct'
        else:d['_coordinate_role']='augment'
    labels=[];covered=set()
    for n in list(root.iter()):
        if excluded(n) or n in covered:continue
        if tag(n)!='text' and not (tag(n)=='g' and n.get('data-label-kind')):continue
        texts={e for e in n.iter() if tag(e)=='text'}
        if not texts:continue
        if any(tag(e) not in {'g','text','tspan','title','desc'} for e in n.iter()):raise ValueError('label group contains geometry')
        kind=n.get('data-label-kind','fixed')
        owner_id=n.get('data-label-owner')
        if not owner_id:
            if kind!='fixed':raise ValueError('constrained label needs an explicit shape owner')
            owner=object_of(n)
            if owner is None:raise ValueError('annotation has no scene object')
            owner_id=identity(owner)
        if kind in {'point','edge','angle'}:owner_id=boundary_alias.get(owner_id,owner_id)
        owner=ids.get(owner_id)
        if owner is None:raise ValueError('label references a missing shape')
        owner_object=object_of(owner)
        if owner_object is None:raise ValueError('label owner has no scene object')
        if object_of(n) is not owner_object:
            # The declared reference determines membership. Preserve the exact
            # root-space transform when attaching an externally authored label.
            transform=_mul(_inverse(_matrix(owner_object,parents)),_matrix(n,parents))
            parents[n].remove(n);owner_object.append(n);parents[n]=owner_object
            n.set('transform','matrix('+ ' '.join(f'{x:.12g}' for x in transform)+')')
        try:indexes=[int(x) for x in re.split(r'[\s,]+',n.get('data-label-vertices','').strip()) if x]
        except ValueError:raise ValueError('invalid label vertex references')
        labels.append({'target_id':identity(n),'owner_id':owner_id,'kind':kind,'vertices':indexes})
        covered.update(texts)
    # Constructors and the browser receive this same normalized graph. There is
    # no separately generated label inventory to disagree with the actual SVG.
    scene={'version':1,'objects':objects,'labels':labels}
    return ET.tostring(root,encoding='unicode'),scene,specs


def validate_tick_frame(svg, spec):
    """Check a declared numeric scale without a second position writer.

    Axis arrow overhang is not its numeric domain. The explicit valued ticks
    define the affine frame; existing arithmetic bindings construct positions.
    """
    from ai.visuals.scene_layout import vertices
    root=ET.fromstring(svg);ids={n.get('id'):n for n in root.iter() if n.get('id')}
    parents={n:p for p in root.iter() for n in p}
    ticks=spec.get('ticks',[])
    if len(ticks)<2:raise ValueError('numeric frame requires two valued anchors')
    axis=ids.get(spec.get('target_id'))
    if axis is None or tag(axis)!='line':raise ValueError('missing numeric axis')
    (x1,y1),(x2,y2)=vertices(axis,parents)
    length=math.hypot(x2-x1,y2-y1)
    if length<=0:raise ValueError('zero length numeric axis')
    ux,uy=(x2-x1)/length,(y2-y1)/length;anchors=[];seen=set()
    for t in ticks:
        v=float(t['value']);tick=ids.get(t['tick_id']);label=ids.get(t['label_id'])
        if not math.isfinite(v) or tick is None or label is None or tag(tick)!='line':raise ValueError('invalid valued tick')
        if v in seen or not float(spec['minimum'])<=v<=float(spec['maximum']):raise ValueError('duplicate or out of range tick')
        seen.add(v)
        if float(''.join(label.itertext()).strip())!=v:raise ValueError('tick label value mismatch')
        (a,b),(c,d)=vertices(tick,parents)
        sa=(a-x1)*ux+(b-y1)*uy;sb=(c-x1)*ux+(d-y1)*uy
        na=(a-x1)*(-uy)+(b-y1)*ux;nb=(c-x1)*(-uy)+(d-y1)*ux
        if abs(sa-sb)>1e-5 or na*nb>1e-5:raise ValueError('tick does not intersect its axis normally')
        for connector_id in t.get('connector_ids',[]):
            connector=ids.get(connector_id)
            if connector is None or tag(connector)!='line':raise ValueError('missing tick correspondence line')
            if any(abs((px-x1)*ux+(py-y1)*uy-sa)>1e-5 for px,py in vertices(connector,parents)):
                raise ValueError('correspondence line disagrees with its valued tick')
        anchors.append((v,(sa+sb)/2))
    anchors.sort();lo,hi=anchors[0],anchors[-1];scale=(hi[1]-lo[1])/(hi[0]-lo[0])
    if scale<=0 or any(abs(s-(lo[1]+(v-lo[0])*scale))>1e-4 for v,s in anchors):raise ValueError('nonuniform numeric coordinate frame')
    return {'kind':'number_line_ticks','status':'verified','reason':'single_affine_frame','scale':scale,'ticks':len(ticks)}


def retain_boundary_identity(before, after, descriptors):
    """Merge constructor output by identity, never replace an object container."""
    old=ET.fromstring(before);root=ET.fromstring(after)
    old_ids={n.get('id'):n for n in old.iter() if n.get('id')};ids={n.get('id'):n for n in root.iter() if n.get('id')}
    for d in descriptors:
        boundary_id=d.get('_boundary_id')
        if not boundary_id or boundary_id in ids:continue
        scope=ids.get(d['target_id']);original=old_ids.get(boundary_id)
        shapes=[] if scope is None else [n for n in scope if tag(n)=='polygon']
        if len(shapes)!=1 or original is None:raise ValueError('constructor lost boundary identity')
        shape=shapes[0];shape.set('id',boundary_id)
        for k,v in original.attrib.items():
            if k not in {'id','points','d'} and not k.startswith('data-math-'):shape.set(k,v)
    return ET.tostring(root,encoding='unicode')
