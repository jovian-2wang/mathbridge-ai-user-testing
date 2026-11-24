"""Execute authored layouts and source-coordinate copies, without choosing scenes."""
import math
import re
from xml.etree import ElementTree as ET


HANDOFF_INSTRUCTIONS = """
EXECUTABLE GEOMETRY HANDOFF (same response):
Use only layouts encoded in the SVG or local_geometry; caption, visual_summary
and matched_hint describe those actual elements. Do not promise a feature only
in prose. Numeric SVG attributes contain numbers, never number words.
For axis_marks, optional label_positions is an array, in the SAME order as inputs,
of {x,y,anchor,leader}, with anchor=start|middle|end and leader=true|false.
Choose the positions freely inside box. A leader connects the actual measured
point to that label. Use this field when separating annotations; there is no
implicit callout-lane feature. Null retains collision-aware default labels.
The box must contain the axis, ticks and complete labels. Reserve space for all
of them; there is no fixed minimum height for axes. Other local_geometry label
repairs run after measurement completion. Keep headings outside the box.
If the pinned base supplies reference_points, preserve source shapes using
reference_transforms (the required source-copy array in the response schema).
Use a source_transform for EVERY source-derived polygon/polyline/straight closed path, including
each cut piece, on an EXISTING SVG element, with no triangle_marks owner
for that same shape. This changes coordinates only, retaining its SVG styling.
points is an ordered array of {start,end,fraction}: each point is
reference_points[start] + fraction*(reference_points[end]-reference_points[start]).
Use fraction=0 for a source vertex. Fractions from 0 to 1 can select cut points
on an existing source edge. Source names must come from reference_points.
Draw its literal vertices in the desired arrangement. The runtime fits the
source shape to those SVG vertices with ONE uniform similarity transform,
preserving source lengths/angles while following the authored position,
orientation and scale. Do not provide a second set of position/scale parameters.
List source selections in the SAME vertex order as that SVG shape.
Optional attach={target_id,from_vertex,to_vertex} aligns this copy's first edge
to that already transformed polygon's named edge and joins their start vertices;
This is suitable for adjoining copied pieces
without estimating angles. Choose piece order, arrangement and scale freely.
Keep source corner identity and its two incident edge directions when cutting
corners; do not replace a source corner with an unrelated illustrated triangle.
SVG data-math-* expressions can reference polygon_id.x0/y0, x1/y1, etc. to attach
labels and guides to the transformed vertices. These bindings resolve AFTER
source transforms and local geometry; supply valid literal coordinates too.
Private reference coordinates are construction data, never labels or givens.
"""


def shape_vertices(node):
    """Read equivalent straight SVG outlines, without approximating curves."""
    tag=node.tag.rsplit('}',1)[-1]
    if tag in ('polygon','polyline'):
        values=[float(v) for v in node.get('points','').replace(',',' ').split()]
        if len(values)%2:raise ValueError('incomplete polygon point')
        return list(zip(values[::2],values[1::2]))
    if tag!='path':raise ValueError('source copy needs a straight outline')
    raw=node.get('d','')
    tokens=re.findall(r'[MLHVZmlhvz]|[-+]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][-+]?\d+)?',raw)
    if re.sub(r'[MLHVZmlhvz]|[-+]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][-+]?\d+)?|[\s,]','',raw):
        raise ValueError('curved source paths need explicit curve geometry')
    result=[];i=0;cmd=None;point=(0.,0.)
    while i<len(tokens):
        if tokens[i].isalpha():
            cmd=tokens[i];i+=1
            if cmd.lower()=='z':
                if i!=len(tokens):raise ValueError('multiple source subpaths')
                break
        if cmd is None or cmd.lower() not in ('m','l','h','v'):
            raise ValueError('invalid straight path')
        n=2 if cmd.lower() in ('m','l') else 1
        values=list(map(float,tokens[i:i+n]));i+=n
        if len(values)!=n:raise ValueError('incomplete path coordinate')
        x,y=point
        if n==2:
            if cmd.lower()=='m' and result:raise ValueError('multiple source subpaths')
            point=(values[0]+(x if cmd.islower() else 0),values[1]+(y if cmd.islower() else 0))
            if cmd.lower()=='m':cmd='l' if cmd.islower() else 'L'
        elif cmd.lower()=='h':point=(values[0]+(x if cmd.islower() else 0),y)
        else:point=(x,values[0]+(y if cmd.islower() else 0))
        result.append(point)
    if len(result)>2 and result[0]==result[-1]:result.pop()
    return result


def _similarity(source,destination):
    """Least-squares similarity, allowing reflection but never angle distortion."""
    if len(source)!=len(destination) or len(source)<2:
        raise ValueError('source and SVG vertex counts differ')
    center=lambda pts:tuple(sum(p[k] for p in pts)/len(pts) for k in (0,1))
    sx,sy=center(source);tx,ty=center(destination)
    denom=sum((x-sx)**2+(y-sy)**2 for x,y in source)
    if denom<1e-12:raise ValueError('zero source extent')
    choices=[]
    for sign in (1,-1):
        u=[(x-sx,sign*(y-sy)) for x,y in source]
        v=[(x-tx,y-ty) for x,y in destination]
        a=sum(x*xx+y*yy for (x,y),(xx,yy) in zip(u,v))/denom
        b=sum(x*yy-y*xx for (x,y),(xx,yy) in zip(u,v))/denom
        scale=math.hypot(a,b)
        transformed=[(tx+a*x-b*y,ty+b*x+a*y) for x,y in u]
        error=sum(math.dist(p,q)**2 for p,q in zip(transformed,destination))
        choices.append((error,sign,scale,math.atan2(b,a),transformed[0]))
    _,sign,scale,angle,origin=min(choices,key=lambda q:q[0])
    if scale<1e-9:raise ValueError('zero authored destination extent')
    return sign,scale,angle,origin


def _interior_weights(point, vertices):
    """Mean-value coordinates for an unambiguous interior label anchor."""
    if len(vertices)<3:return None
    vectors=[(x-point[0],y-point[1]) for x,y in vertices]
    radii=[math.hypot(*v) for v in vectors]
    cross=[vectors[i][0]*vectors[(i+1)%len(vertices)][1]-vectors[i][1]*vectors[(i+1)%len(vertices)][0] for i in range(len(vertices))]
    if not (all(v>1e-7 for v in cross) or all(v<-1e-7 for v in cross)):
        return None
    halves=[]
    for i,(x,y) in enumerate(vectors):
        j=(i+1)%len(vertices);xx,yy=vectors[j]
        denominator=radii[i]*radii[j]+x*xx+y*yy
        if abs(denominator)<1e-10:return None
        halves.append(cross[i]/denominator)
    weights=[(halves[i-1]+halves[i])/r for i,r in enumerate(radii)]
    total=sum(weights)
    return [w/total for w in weights] if abs(total)>1e-10 else None


def reference_points(metadata):
    """Read reviewed source facts, not student text or model-proposed coordinates.

    Prefer structured catalog data. Legacy reviewed constraints have explicit
    NAME=(x,y) facts; extract only that notation, without inferring a shape.
    """
    result = {}
    if not isinstance(metadata, dict):
        return result
    structured = metadata.get('reference_points')
    pairs = list(structured.items()) if isinstance(structured, dict) else []
    if not pairs:
        numeric = r'[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?'
        pattern = rf'\b([A-Za-z][A-Za-z0-9_]{{0,39}})\s*=\s*\(\s*({numeric})\s*,\s*({numeric})\s*\)'
        for constraint in metadata.get('reference_constraints') or []:
            if isinstance(constraint, str):
                pairs.extend((name, {'x': x, 'y': y}) for name, x, y in re.findall(pattern, constraint))
    try:
        for name, point in pairs:
            if not re.fullmatch(r'[A-Za-z][A-Za-z0-9_]{0,39}', name):
                raise ValueError('invalid source point name')
            xy = {key: float(point[key]) for key in ('x', 'y')}
            if any(not math.isfinite(v) or abs(v) > 1e9 for v in xy.values()):
                raise ValueError('invalid source coordinate')
            if name in result and result[name] != xy:
                raise ValueError('ambiguous source coordinate')
            result[name] = xy
        return result if len(result) <= 100 else {}
    except (ValueError, TypeError, KeyError):
        return {}


def apply_source_transforms(svg, specs, source):
    """Similarity-transform explicitly selected source points; add no elements."""
    copies = [s for s in specs if isinstance(s, dict) and s.get('kind') == 'source_transform']
    if not copies:
        return svg, []
    root = ET.fromstring(svg)
    parents = {id(n): p for p in root.iter() for n in p}
    ids = {}
    for node in root.iter():
        if node.get('id'):
            ids.setdefault(node.get('id'), []).append(node)
    by_target = {s['target_id']: s for s in copies}
    if len(by_target) != len(copies) or len(copies) > 32:
        raise ValueError('duplicate or excessive source transforms')
    resolved, pending, scales = {}, set(), {}
    authored_shapes={ident:shape_vertices(ids[ident][0]) for ident in by_target
                     if len(ids.get(ident,[]))==1}
    # Exact shared vertices in the authored SVG are already explicit topology.
    # Preserve those relations even if the separate attachment field is absent.
    inferred={}
    prior=[]
    def depends_on(other,ident):
        seen=set()
        while other in by_target and other not in seen:
            if other==ident:return True
            seen.add(other)
            other=(by_target[other].get('attach') or {}).get('target_id')
        return False
    for ident in by_target:
        shape=authored_shapes.get(ident,[])
        options=[]
        for other in prior:
            if depends_on(other,ident):continue
            pairs=[(i,j) for i,p in enumerate(shape) for j,q in enumerate(authored_shapes.get(other,[])) if math.dist(p,q)<1e-7]
            if pairs:options.append((len(pairs),other,pairs))
        if options and not by_target[ident].get('attach') and 'position' not in by_target[ident]:
            _,other,pairs=max(options,key=lambda x:x[0])
            inferred[ident]=(other,pairs)
        prior.append(ident)
    def number(value):
        if isinstance(value, bool):
            raise ValueError('boolean coordinate')
        value = float(value)
        if not math.isfinite(value) or abs(value) > 1e9:
            raise ValueError('invalid coordinate')
        return value
    def resolve(ident):
        if ident in resolved:
            return resolved[ident]
        if ident in pending or ident not in by_target:
            raise ValueError('cyclic or unknown source attachment')
        pending.add(ident)
        spec = by_target[ident]
        nodes = ids.get(ident, [])
        if len(nodes) != 1 or nodes[0].tag.rsplit('}', 1)[-1] not in ('polygon', 'polyline','path'):
            raise ValueError('source transform needs one existing straight outline')
        node = nodes[0]
        ancestor = node
        while ancestor is not None:
            if ancestor.get('transform') or ancestor.get('data-math-transform'):
                raise ValueError('source transform requires a shared coordinate frame')
            ancestor = parents.get(id(ancestor))
        if node.get('data-math-points') or node.get('data-math-d'):
            raise ValueError('two owners for source polygon coordinates')
        chosen = spec['points']
        if not isinstance(chosen, list) or not 2 <= len(chosen) <= 100:
            raise ValueError('invalid source point selection')
        pts = []
        for item in chosen:
            a, b = source[item['start']], source[item['end']]
            t = number(item['fraction'])
            if not 0 <= t <= 1:
                raise ValueError('source interpolation outside edge')
            pts.append(tuple(number(a[k]) + t*(number(b[k])-number(a[k])) for k in ('x', 'y')))
        authored=shape_vertices(node)
        if 'position' in spec:
            # Backward compatibility for saved candidates. New responses use
            # SVG vertices as the single layout source.
            scale=number(spec['scale']);sign=-1 if spec.get('reflect') is True else 1
            angle=math.radians(number(spec['rotation']))
            destination=tuple(number(spec['position'][k]) for k in ('x','y'))
        else:
            sign,scale,angle,destination=_similarity(pts,authored)
        if scale <= 0:raise ValueError('nonpositive source scale')
        attachment=spec.get('attach')
        origin_index,edge_index=0,1
        if not attachment and ident in inferred:
            target_id,pairs=inferred[ident]
            origin_index,target_origin=pairs[0]
            attachment={'target_id':target_id,'from_vertex':target_origin}
            if len(pairs)>1:
                edge_index,target_edge=pairs[1]
                attachment['to_vertex']=target_edge
        origin = pts[origin_index]
        vectors = [(x-origin[0], sign*(y-origin[1])) for x, y in pts]
        attach = attachment
        if attach:
            target = resolve(attach['target_id'])[1]
            i, j = attach['from_vertex'], attach.get('to_vertex',attach['from_vertex'])
            if type(i) is not int or type(j) is not int or not 0 <= i < len(target) or not 0 <= j < len(target):
                raise ValueError('invalid attachment vertices')
            destination = target[i]
            if ident in inferred:scale=scales[attach['target_id']]
            direction = (target[j][0]-target[i][0], target[j][1]-target[i][1])
            if i==j:
                direction=None
            elif math.hypot(*direction) < 1e-8 or math.hypot(*vectors[edge_index]) < 1e-8:
                raise ValueError('zero attachment edge')
            # Adjacent convex copies belong on opposite sides of their shared
            # edge. Resolve that relation without selecting a lesson or layout.
            cross=lambda u,v:u[0]*v[1]-u[1]*v[0]
            sides=[cross(direction,(p[0]-destination[0],p[1]-destination[1])) for k,p in enumerate(target) if k not in (i,j)] if direction else []
            local=[cross(vectors[edge_index],v) for k,v in enumerate(vectors) if k not in (origin_index,edge_index)]
            if sides and local and (all(s>1e-8 for s in sides) and all(s>1e-8 for s in local)
                                    or all(s<-1e-8 for s in sides) and all(s<-1e-8 for s in local)):
                vectors=[(x,-y) for x,y in vectors]
            if direction:angle = math.atan2(direction[1], direction[0])-math.atan2(vectors[edge_index][1], vectors[edge_index][0])
        c, s = math.cos(angle), math.sin(angle)
        transformed = [(destination[0]+scale*(c*x-s*y), destination[1]+scale*(s*x+c*y)) for x, y in vectors]
        vx, vy, vw, vh = map(float, root.get('viewBox', '').replace(',', ' ').split())
        if any(not vx <= x <= vx+vw or not vy <= y <= vy+vh for x, y in transformed):
            raise ValueError('source copy outside canvas')
        resolved[ident] = node, transformed
        scales[ident]=scale
        pending.remove(ident)
        return resolved[ident]
    for ident in by_target:
        resolve(ident)
    # A label authored inside exactly one copied polygon stays with that region.
    # Explicit coordinate bindings retain precedence; ambiguous labels are not guessed.
    for node in root.iter():
        if node.tag.rsplit('}',1)[-1]!='text' or node.get('data-math-x') or node.get('data-math-y'):
            continue
        try:
            x,y=float(node.get('x')),float(node.get('y'))
            size=float(node.get('font-size',16));width=len(''.join(node.itertext()))*size*.56
            anchor=node.get('text-anchor','start')
            center=(x+(width/2 if anchor=='start' else -width/2 if anchor=='end' else 0),y-size*.35)
        except (ValueError,TypeError):continue
        owners=[]
        for ident,old in authored_shapes.items():
            weights=_interior_weights(center,old)
            if weights is not None:owners.append((ident,weights))
        if len(owners)==1:
            ident,weights=owners[0];new=resolved[ident][1]
            target=tuple(sum(w*p[k] for w,p in zip(weights,new)) for k in (0,1))
            node.set('x',f'{x+target[0]-center[0]:.12g}')
            node.set('y',f'{y+target[1]-center[1]:.12g}')
    # Apply atomically, including dependent copies. Styling and unrelated SVG stay intact.
    movements={}
    for node, pts in resolved.values():
        old=shape_vertices(node)
        if len(old)==len(pts):
            for a,b in zip(old,pts):movements.setdefault(a,set()).add(tuple(round(v,9) for v in b))
        if node.tag.rsplit('}',1)[-1]=='path':
            closed=bool(re.search(r'[zZ]\s*$',node.get('d','')))
            node.set('d','M '+' L '.join(f'{x:.12g} {y:.12g}' for x,y in pts)+(' Z' if closed else ''))
        else:node.set('points', ' '.join(f'{x:.12g},{y:.12g}' for x, y in pts))
    for node in root.iter():
        for xkey,ykey in [('cx','cy'),('x1','y1'),('x2','y2')]:
            try:old=(float(node.get(xkey)),float(node.get(ykey)))
            except (TypeError,ValueError):continue
            destinations=movements.get(old,set())
            if len(destinations)==1:
                x,y=next(iter(destinations));node.set(xkey,f'{x:.12g}');node.set(ykey,f'{y:.12g}')
    ET.register_namespace('', 'http://www.w3.org/2000/svg')
    return ET.tostring(root, encoding='unicode'), [{'kind': 'source_transform', 'status': 'applied', 'target_id': ident} for ident in resolved]
