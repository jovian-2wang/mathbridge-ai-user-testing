"""Lower the existing Tutor SVG into one geometry/annotation ownership graph.

This is a handoff adapter, not a drawing generator. Authored positions, paint,
context and choice of representation remain in the original SVG. Constructors
receive only their geometry scope; labels retain their own coordinate frame.
"""
import copy
import json
import math
import re
from xml.etree import ElementTree as ET

NS = '{http://www.w3.org/2000/svg}'
SHAPES = {'path', 'line', 'polygon', 'polyline', 'rect', 'circle', 'ellipse'}
HIDDEN = {'defs', 'marker', 'mask', 'clipPath', 'symbol'}


def tag(node):
    return node.tag.rsplit('}', 1)[-1]


def _prism_authored_members(target, spec, root):
    """Resolve an already declared extrusion by incidence, never by node names.

    A complete prism sometimes arrives with its derived faces authored too.
    Only a unique footprint whose other faces are exact downward extrusions
    may transfer those members to the existing constructor. Unrelated shapes
    and referenced derived identities cannot be silently replaced.
    """
    from ai.visuals.geometry_handoff import shape_vertices
    polygons=[n for n in target if tag(n)=='polygon']
    height=float(spec.get('height',0))
    if not math.isfinite(height) or height<=0:return None,[]
    if any(n.get('transform') or any(k.startswith('data-math-') for k in n.attrib)
           for n in polygons):return None,[]
    points={n:shape_vertices(n) for n in polygons}
    def same(a,b):
        return len(a)==len(b)==4 and all(any(math.dist(p,q)<1e-6 for q in b) for p in a)
    candidates=[]
    for base,vertices in points.items():
        if len(vertices)!=4:continue
        edges=list(zip(vertices,vertices[1:]+vertices[:1]))
        faces=[[a,b,(b[0],b[1]+height),(a[0],a[1]+height)] for a,b in edges if abs(a[0]-b[0])>1e-6]
        others=[n for n in polygons if n is not base]
        if others and all(any(same(points[n],f) for f in faces) for n in others):candidates.append((base,others,edges))
    if len(candidates)!=1:return None,[]
    base,derived,edges=candidates[0]
    def cross(a,b,c):return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    vertices=points[base]
    envelope=sorted(set(vertices+[(x,y+height) for x,y in vertices]))
    chains=[]
    for order in (envelope,list(reversed(envelope))):
        chain=[]
        for point in order:
            while len(chain)>1 and cross(chain[-2],chain[-1],point)<=0:chain.pop()
            chain.append(point)
        chains.append(chain[:-1])
    hull=chains[0]+chains[1]
    lines=[n for n in target if tag(n)=='line']
    grid=spec.get('top_grid') or {}
    expected=sum(int(grid.get(k,1))-1 for k in ('along_first_edge','along_second_edge'))
    expected+=len(derived)*(int(spec.get('count',1))-1)
    if len(lines)!=expected:return None,[]
    for line in lines:
        if line.get('transform') or any(k.startswith('data-math-') for k in line.attrib):return None,[]
        a=(float(line.get('x1')),float(line.get('y1')))
        b=(float(line.get('x2')),float(line.get('y2')))
        if math.dist(a,b)<1e-6 or any(cross(c,d,p)<-1e-6 for p in (a,b) for c,d in zip(hull,hull[1:]+hull[:1])):return None,[]
        if not any(abs((b[0]-a[0])*(d[1]-c[1])-(b[1]-a[1])*(d[0]-c[0]))<1e-6 for c,d in edges):return None,[]
    derived+=lines
    lost={n.get('id') for n in derived if n.get('id')}
    for node in root.iter():
        if node in derived:continue
        for key,value in node.attrib.items():
            if key in {'data-label-owner','data-grid-source','data-dimension-source'} and value in lost:
                raise ValueError('derived prism member has a separately referenced identity')
            if key.startswith('data-math-') and any(re.search(r'(?<![\w-])'+re.escape(i)+r'\.',value) for i in lost):
                raise ValueError('derived prism member has a separately referenced identity')
    return base,derived


def axis_path(node):
    """An open authored Bezier guide, with endpoints separate from controls."""
    raw=node.get('d','');pattern=r'[MLQC]|[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
    tokens=re.findall(pattern,raw)
    if re.sub(pattern,'',raw).strip(' ,\t\r\n'):raise ValueError('axis guide needs an absolute open M/L/Q/C path')
    commands=[];i=0
    while i<len(tokens):
        command=tokens[i];i+=1;count={'M':1,'L':1,'Q':2,'C':3}.get(command)
        if count is None or i+2*count>len(tokens) or (command=='M')!= (not commands):
            raise ValueError('invalid axis guide path')
        points=[tuple(map(float,tokens[j:j+2])) for j in range(i,i+2*count,2)]
        if not all(math.isfinite(v) for p in points for v in p):raise ValueError('nonfinite axis guide')
        commands.append((command,points));i+=2*count
    if len(commands)<2:raise ValueError('axis guide needs two endpoints')
    return commands


def axis_path_midpoint(node):
    """A point on the authored guide, rather than the middle of its chord."""
    commands=axis_path(node)
    position=(len(commands)-1)/2
    index=min(int(position),len(commands)-2)
    points=[commands[index][1][-1],*commands[index+1][1]]
    t=position-index
    while len(points)>1:
        points=[tuple((1-t)*a[k]+t*b[k] for k in (0,1)) for a,b in zip(points,points[1:])]
    return points[0]


def _inverse(m):
    a,b,c,d,e,f=m;det=a*d-b*c
    if abs(det)<1e-12:raise ValueError('singular label coordinate frame')
    return d/det,-b/det,-c/det,a/det,(c*f-d*e)/det,(b*e-a*f)/det


def validate_coordinate_literals(svg):
    """Reject invalid authored coordinates before an XML cleaner can erase them."""
    root=ET.fromstring(svg)
    number=r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
    for node in root.iter():
        for attr in ('x','y','x1','y1','x2','y2','cx','cy','r','rx','ry','width','height','dx','dy'):
            if node.get(attr) is None:continue
            for token in re.split(r'[\s,]+',node.get(attr).strip()):
                match=re.fullmatch('('+number+r')(?:px|em|ex|pt|pc|cm|mm|in|%)?',token)
                if not match or not math.isfinite(float(match.group(1))):
                    raise ValueError('invalid numeric SVG coordinate: '+attr)


def point_template_pairs(raw, count, closed):
    """Read equivalent point-list and absolute straight-path notations."""
    scalar=r'\{[^{}]+\}|[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
    # An explicitly separated pair list carries the same ordered vertices as
    # SVG points. Keep expressions intact (including function argument commas)
    # and hand them to the existing arithmetic evaluator as coordinate slots.
    # Never split an expression by its variable names or invent missing pairs.
    if ';' in raw:
        def split_top_level(value, separator):
            parts=[];start=0;stack=[]
            for index,char in enumerate(value):
                if char in '({':stack.append(char)
                elif char in ')}':
                    if not stack or stack.pop()!= {')':'(', '}':'{'}[char]:
                        raise ValueError('unbalanced point binding')
                elif char==separator and not stack:
                    parts.append(value[start:index].strip());start=index+1
            if stack:raise ValueError('unbalanced point binding')
            parts.append(value[start:].strip())
            if any(not part for part in parts):raise ValueError('empty point binding')
            return parts
        pairs=[]
        for pair in split_top_level(raw,';'):
            components=split_top_level(pair,',')
            if len(components)==1 and pair.startswith('(') and pair.endswith(')'):
                components=split_top_level(pair[1:-1],',')
            if len(components)!=2:raise ValueError('point binding needs two coordinates')
            pairs.append(tuple(c if re.fullmatch(scalar,c) else '{'+c+'}' for c in components))
        if len(pairs)!=count:raise ValueError('point binding changed vertex identity')
        return pairs
    # Parenthesized coordinate pairs carry the same vertex identities as SVG
    # pairs. Normalize only complete pairs; unmatched/nested punctuation is
    # still invalid, and arithmetic inside a binding remains untouched.
    raw=re.sub(r'\(\s*('+scalar+r')\s*,\s*('+scalar+r')\s*\)',r'\1,\2',raw)
    pattern=r'\{[^{}]+\}|[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[A-Za-z]'
    tokens=re.findall(pattern,raw)
    if re.sub(pattern,'',raw).strip(' ,\t\r\n'):
        raise ValueError('invalid point binding notation')
    commands=[t for t in tokens if re.fullmatch('[A-Za-z]',t)]
    if commands:
        if not closed or tokens[0]!='M' or commands[0]!='M' or any(c!='L' for c in commands[1:-1]) or commands[-1]!='Z' or tokens[-1]!='Z':
            raise ValueError('point binding must describe the same straight closed boundary')
        tokens=[t for t in tokens if t not in {'M','L','Z'}]
    if len(tokens)!=count*2:raise ValueError('point binding changed vertex identity')
    return list(zip(tokens[::2],tokens[1::2]))


def transform_template(raw):
    """Canonicalize expression arguments to the existing arithmetic slot syntax.

    Translate(x (y+step)) and translate({x} {y+step}) have the same two
    coordinate owners. Split only at top-level separators, never within an
    expression/function call; ambiguous arity remains an error.
    """
    arities={'translate':{1,2},'scale':{1,2},'rotate':{1,3},'matrix':{6}}
    number=re.compile(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?')
    pos=0;commands=[]
    while pos<len(raw):
        start=re.match(r'\s*(translate|scale|rotate|matrix)\s*\(',raw[pos:])
        if not start:raise ValueError('invalid transform binding command')
        name=start[1];pos+=start.end();depth=0;braces=0;args=[];token=''
        while pos<len(raw):
            c=raw[pos];pos+=1
            if c==')' and not depth and not braces:
                if token.strip():args.append(token.strip())
                break
            if (c.isspace() or c==',') and not depth and not braces:
                if token.strip():args.append(token.strip());token=''
                continue
            token+=c
            if c=='{':braces+=1
            elif c=='}':braces-=1
            elif c=='(':depth+=1
            elif c==')':depth-=1
            if depth<0 or braces<0:raise ValueError('unbalanced transform binding')
        else:raise ValueError('unclosed transform binding')
        if len(args) not in arities[name] or depth or braces:
            raise ValueError('ambiguous transform binding arguments')
        slots=[a if number.fullmatch(a) or re.fullmatch(r'\{[^{}]+\}',a) else '{'+a+'}' for a in args]
        commands.append(name+'('+' '.join(slots)+')')
        while pos<len(raw) and (raw[pos].isspace() or raw[pos]==','):pos+=1
    return ' '.join(commands)


def bind_example_region(svg, example, subjects=None):
    """Join authored fragments in their existing shared canvas coordinates.

    The response field owns its example markup. No coordinates, objects,
    quantities, drawing style or layout are generated by this adapter.
    """
    if not isinstance(example,dict) or example.get('scope')!='teaching_example' or 'svg' not in example:
        return svg
    from ai.visuals.visual_planner import normalize_svg_syntax
    root=ET.fromstring(normalize_svg_syntax(svg));region=ET.fromstring(normalize_svg_syntax(example['svg']))
    if tag(root)!='svg' or tag(region)!='g':raise ValueError('example markup needs one SVG group')
    # Empty transport fragments can accompany a fully authored canvas. Recover
    # only explicit subject ownership, including instances of named prototypes;
    # never infer a region from wording, quantities or spatial proximity.
    if not list(region) and subjects:
        if {n.get('data-scene-role') for n in root.iter()} >= {'current_problem','teaching_example'}:
            validate_example_scene(svg,example)
            return svg
        parents={n:p for p in root.iter() for n in p}
        ids={n.get('id'):n for n in root.iter() if n.get('id')}
        scopes={};claimed={}
        def hidden(n):
            return tag(n) in HIDDEN or (n in parents and hidden(parents[n]))
        def object_root(n):
            owner=None
            while n is not root:
                if n.get('data-scene-object'):owner=n
                n=parents[n]
            return owner
        for subject in subjects:
            scope=subject.get('scope');keys=subject.get('recognition',{}).get('structure_ids',[])
            if scope not in {'current_problem','teaching_example'}:continue
            for key in keys:
                target=ids.get(key)
                if target is None:raise ValueError('pictured subject identity is missing')
                instances=[n for n in root.iter() if n.get('href')=='#'+key or n.get('{http://www.w3.org/1999/xlink}href')=='#'+key] if hidden(target) else [target]
                if not instances:raise ValueError('subject prototype has no pictured instance')
                for instance in instances:
                    owner=object_root(instance)
                    if owner is None or parents[owner] is not root:
                        raise ValueError('subject needs one explicit canvas object')
                    if owner in claimed and claimed[owner]!=scope:raise ValueError('subject object has conflicting scopes')
                    claimed[owner]=scope;scopes.setdefault(scope,set()).add(owner)
        if not all(scopes.get(k) for k in ('current_problem','teaching_example')):
            raise ValueError('empty example fragment has no complete subject ownership')
        for scope,members in scopes.items():
            wrapper=ET.Element(NS+'g',{'data-scene-role':scope})
            for n in list(root):
                if n in members:root.remove(n);wrapper.append(n)
            root.append(wrapper)
        ET.register_namespace('', 'http://www.w3.org/2000/svg')
        return ET.tostring(root,encoding='unicode')
    if 'local_geometry' in example:
        geometry=example['local_geometry'];region_ids={n.get('id') for n in region.iter() if n.get('id')}
        if not isinstance(geometry,list):raise ValueError('example geometry must be a list')
        for spec in geometry:
            if not isinstance(spec,dict):raise ValueError('invalid example geometry owner')
            targets=spec.get('row_target_ids') or [spec.get('target_id')]
            if not isinstance(targets,list) or not targets or any(k not in region_ids for k in targets):
                raise ValueError('example construction must belong to its own fragment')
    # A producer may include the complete example in the canvas as well as in
    # its owning field. Bind the identical authored subtree once. Never merge
    # by proximity, subject name, or a partial set of coincident coordinates.
    def signature(node, outer=False):
        ignored={'id','data-scene-role'} if outer else set()
        return (tag(node),sorted((k,v) for k,v in node.attrib.items() if k not in ignored),
                (node.text or '').strip(),tuple(signature(c) for c in node))
    matches=[n for n in root.iter() if tag(n)=='g' and signature(n,True)==signature(region,True)]
    roles=[n for n in root.iter() if n.get('data-scene-role')=='teaching_example']
    if len(matches)>1 or any(n not in matches for n in roles):
        raise ValueError('example geometry has conflicting owners')
    region.set('data-scene-role','teaching_example')
    if matches:
        previous=matches[0];parent=next(p for p in root.iter() if previous in list(p))
        index=list(parent).index(previous);parent.remove(previous)
        # Preserve a distinct containing identity for existing references;
        # its transform/style belongs to the fragment and is applied once.
        if previous.get('id') and previous.get('id')!=region.get('id'):
            alias=ET.Element(previous.tag,{'id':previous.get('id')});alias.append(region)
            parent.insert(index,alias)
        else:parent.insert(index,region)
    else:root.append(region)
    ET.register_namespace('', 'http://www.w3.org/2000/svg')
    return ET.tostring(root,encoding='unicode')


def validate_example_scene(svg, example):
    """Check the existing SVG region that owns the same-call example text.

    Scope is structural, never inferred from nouns, numbers or screen positions.
    Legacy replies have no explicit example contract and remain readable.
    """
    if example is None:return
    if not isinstance(example,dict) or example.get('scope') not in {'none','current_problem','teaching_example'}:
        raise ValueError('invalid example scene scope')
    if example['scope']=='none':return
    root=ET.fromstring(svg);parents={n:p for p in root.iter() for n in p}
    regions={}
    for n in root.iter():
        role=n.get('data-scene-role')
        if not role:continue
        if role not in {'current_problem','teaching_example'} or role in regions or tag(n)!='g':
            raise ValueError('example regions need distinct group scopes')
        ancestor=parents.get(n)
        while ancestor is not None:
            if ancestor.get('data-scene-role'):raise ValueError('example and original regions cannot nest')
            ancestor=parents.get(ancestor)
        def geometry(node):
            return tag(node) not in HIDDEN and (tag(node) in SHAPES or any(geometry(c) for c in node))
        if not geometry(n):raise ValueError('example region has no pictured geometry')
        regions[role]=n
    if example['scope']=='teaching_example' and 'svg' in example:
        if 'teaching_example' not in regions:raise ValueError('example fragment was not handed off')
        return
    # The existing single SVG is the original scene. An example explicitly
    # reusing that scene does not require another container or redundant tag.
    # Distinct quantities do require distinct, authored regions.
    if example['scope']=='current_problem' and not regions:return
    if not {'current_problem',example['scope']}<=regions.keys():
        raise ValueError('example text has no corresponding pictured region')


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
    validate_coordinate_literals(svg)
    root=ET.fromstring(svg);parents={n:p for p in root.iter() for n in p}
    from ai.visuals.geometry_handoff import shape_vertices
    for node in root.iter():
        if node.get('data-math-transform'):
            node.set('data-math-transform',transform_template(node.get('data-math-transform')))
        if tag(node) in {'polygon','polyline'} and node.get('data-math-points') and not node.get('data-right-angle'):
            pairs=point_template_pairs(node.get('data-math-points'),len(shape_vertices(node)),tag(node)=='polygon')
            node.set('data-math-points',' '.join(x+','+y for x,y in pairs))
    relations=[];relation_keys={}
    for carrier in root.iter():
        raw=carrier.get('data-math-constraints')
        if raw is None:continue
        if carrier is not root and not (tag(carrier)=='metadata' and parents.get(carrier) is root):
            raise ValueError('segment relation carrier has no root coordinate scope')
        declared=json.loads(raw)
        if not isinstance(declared,list) or any(not isinstance(r,dict) for r in declared):
            raise ValueError('invalid segment relations')
        for relation in declared:
            key=json.dumps({k:v for k,v in relation.items() if k!='length_ratio'},sort_keys=True)
            if key in relation_keys:
                if relation_keys[key]!=relation:raise ValueError('conflicting declarations of the same relation')
                continue
            relation_keys[key]=relation;relations.append(relation)
        if carrier is not root:carrier.attrib.pop('data-math-constraints')
    if relations:
        from ai.visuals.svg_arithmetic import calculate
        values={'pi':math.pi,'tau':math.tau}
        for definition in root.get('data-math-vars','').split(';'):
            if definition.strip():
                name,expression=definition.split('=',1)
                values[name.strip()]=calculate(expression.strip(),values)
        for relation in relations:
            # The wire describes an undirected segment. The existing solver
            # expects [moving point, foot]; variable identity makes the foot's
            # dependency on the reference baseline explicit, independent of
            # the authored endpoint order.
            if not isinstance(relation,dict) or relation.get('kind')!='perpendicular':continue
            base=relation.get('baseline');segment=relation.get('segment')
            if not all(isinstance(v,list) and len(v)==2 and all(isinstance(p,list) and len(p)==2 and all(isinstance(k,str) for k in p) for p in v) for v in [base,segment]):
                raise ValueError('invalid segment endpoint identities')
            baseline_keys=set(base[0]+base[1])
            shared=[bool(set(p)&baseline_keys) for p in segment]
            a,b=[tuple(values[k] for k in p) for p in base]
            dx,dy=b[0]-a[0],b[1]-a[1]
            length=math.hypot(dx,dy)
            if length<=1e-9:raise ValueError('zero reference segment')
            incident=[abs(dx*(values[p[1]]-a[1])-dy*(values[p[0]]-a[0]))<=1e-9*length for p in segment]
            # Endpoint order is undirected. An independently named foot still
            # lies on the baseline; it need not reuse a baseline variable name.
            if incident==[True,False] or (incident==[False,False] and shared==[True,False]):
                relation['segment']=segment[::-1]
        root.set('data-math-constraints',json.dumps(relations,separators=(',',':')))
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
    # A canvas-sized paint plane belongs to the root, even when an author
    # wraps it with the heading. It is not the heading's collision domain.
    # Unwrap only an initial background in a presentation-neutral root group:
    # this preserves coordinates, inherited paint and exact paint order. A
    # styled/transformed panel or any mathematical owner remains untouched.
    view=root.get('viewBox','').split()
    if len(view)==4:
        view=list(map(float,view))
        neutral={'id','data-label-kind','data-scene-object'}
        for group in list(root):
            if tag(group) in HIDDEN:continue
            if tag(group)!='g' or set(group.attrib)-neutral:break
            if group.get('data-label-kind')!='fixed' or group.get('data-scene-object') not in {None,'fixed'}:break
            visible=[n for n in group if tag(n) not in HIDDEN]
            if not visible:continue
            background=visible[0]
            if tag(background)!='rect' or background.get('transform') or background.get('fill') in {None,'none'}:break
            if any(k.startswith('data-') for k in background.attrib):break
            try:
                bounds=[float(background.get('x',0)),float(background.get('y',0)),
                        view[2] if background.get('width')=='100%' else float(background.get('width',0)),
                        view[3] if background.get('height')=='100%' else float(background.get('height',0))]
            except ValueError:break
            if bounds!=view:break
            referenced=background.get('id')
            if referenced and (any(n.get('data-label-owner')==referenced or n.get('href')=='#'+referenced or n.get('{http://www.w3.org/1999/xlink}href')=='#'+referenced for n in root.iter()) or referenced in json.dumps(descriptors)):break
            group.remove(background);root.insert(list(root).index(group),background)
            parents[background]=root
            break
    # An authored fixed annotation panel may include a background/border.
    # That panel owns the painted geometry; only its text owns a label. Do not
    # feed the complete panel to the text-only annotation contract.
    for group in list(root.iter()):
        if tag(group)!='g' or excluded(group) or group.get('data-label-kind')!='fixed':continue
        if not any(tag(n) in SHAPES for n in group.iter()):continue
        if any(n.get('data-label-kind','fixed')!='fixed' for n in group.iter() if tag(n)=='text'):
            raise ValueError('fixed annotation panel contains a mathematical label')
        group.attrib.pop('data-label-kind')
        group.attrib.pop('data-label-owner',None)
        if not group.get('data-scene-object'):group.set('data-scene-object','fixed')
    # A text-only authored group is one annotation block. Keep its structural
    # identity instead of inventing an independent fixed object for each line.
    # Explicit scene containers retain the legacy disconnected-title contract;
    # data-label-kind on a group explicitly declares a single text block.
    for group in list(root.iter()):
        if tag(group)!='g' or excluded(group) or group.get('data-scene-object') or group.get('data-label-kind'):continue
        nodes=list(group.iter())
        if any(tag(n) not in {'g','text','tspan','title','desc'} for n in nodes):continue
        texts=[n for n in nodes if tag(n)=='text']
        if texts and all(n.get('data-label-kind','fixed')=='fixed' for n in texts):
            group.set('data-label-kind','fixed')
    # Disconnected, immovable annotations do not occupy the empty rectangle
    # between them. Preserve their common style/transform container, but expose
    # each text unit as a fixed object to the unchanged browser layout contract.
    annotation_containers=set()
    for group in list(root.iter()):
        if tag(group)!='g' or group.get('data-scene-object')!='fixed' or group.get('data-label-kind'):continue
        if any(tag(n) not in {'g','text','tspan','title','desc'} for n in group.iter()):continue
        units=[n for n in group if tag(n) in {'text','g'} and any(tag(e)=='text' for e in n.iter())]
        if units and all(tag(n)=='text' and n.get('data-label-kind','fixed')=='fixed' for n in units):
            group.set('data-label-kind','fixed')
            continue
        if len(units)<2:continue
        annotation_containers.add(identity(group))
        group.attrib.pop('data-scene-object')
        for unit in units:
            index=list(group).index(unit);scope=ET.Element(NS+'g',{'data-scene-object':'fixed'})
            group.remove(unit);scope.append(unit);group.insert(index,scope)
            parents[scope]=group;parents[unit]=scope;identity(scope)
    # A root-frame fixed annotation owns itself. A missing grouping wrapper
    # does not change its placement or make it belong to a nearby construction.
    for node in list(root.iter()):
        if excluded(node) or tag(node) not in {'text','g'} or node.get('data-label-kind','fixed')!='fixed':continue
        if tag(node)=='g' and node.get('data-label-kind') is None:continue
        ancestor=node
        while ancestor is not None and ancestor.get('data-scene-object') is None:ancestor=parents.get(ancestor)
        if ancestor is not None:continue
        parent=parents.get(node)
        if parent is None:continue
        index=list(parent).index(node);scope=ET.Element(NS+'g',{'data-scene-object':'fixed'})
        parent.remove(node);scope.append(node);parent.insert(index,scope)
        parents[scope]=parent;parents[node]=scope;identity(scope)
    objects=[];object_nodes=set()
    for n in root.iter():
        motion=n.get('data-scene-object')
        if motion is not None:
            if tag(n)!='g' or motion not in {'fixed','translate'}:raise ValueError('invalid scene object')
            ancestor=parents.get(n)
            while ancestor is not None and ancestor not in object_nodes:ancestor=parents.get(ancestor)
            if ancestor is not None:
                # An explicitly composed object owns its nested geometry as a
                # unit. Nested groups retain their transforms and identities;
                # they do not introduce an independent placement writer.
                n.attrib.pop('data-scene-object')
                continue
            object_nodes.add(n);objects.append({'target_id':identity(n),'mobility':motion,
                'overlap_with':n.get('data-overlap-with','').split()})
    if not objects:raise ValueError('SVG needs explicit object membership')
    def object_of(n):
        while n is not None:
            if n in object_nodes:return n
            n=parents.get(n)
        return None
    # A collection may transport its repeated complete glyphs inside a style
    # group. Preserve that group's transform/style frame; membership does not
    # require moving the glyphs to be direct children of the scene object.
    # Recover omitted unit markers only for a single homogeneous leaf-glyph
    # list, never by names, quantities, proximity or mathematical primitives.
    for obj in object_nodes:
        if obj.get('data-scene-layout-mode')!='discrete_collection':continue
        if any(n.get('data-scene-unit')=='true' for n in obj.iter()):continue
        wrappers=[n for n in obj if tag(n)=='g' and not n.get('data-label-kind')]
        if len(wrappers)!=1:raise ValueError('collection needs explicit unit membership')
        members=list(wrappers[0])
        if len(members)<2 or any(tag(n)!='g' or not list(n) for n in members):
            raise ValueError('collection needs explicit unit membership')
        signatures=[]
        for member in members:
            nodes=list(member.iter())
            if any(tag(n) not in SHAPES for n in list(member)) or any(
                n.get('data-label-kind') or any(k.startswith('data-math-') for k in n.attrib)
                for n in nodes):
                raise ValueError('collection needs complete nonmeasured glyph membership')
            signatures.append(tuple(tag(n) for n in list(member)))
        if len(set(signatures))!=1:raise ValueError('collection glyph membership is ambiguous')
        for member in members:member.set('data-scene-unit','true')
    # Preserve exact authored incidences of constrained mathematical points.
    # The constraint owns a junction, not one line's duplicate x/y variables.
    # This compiles existing connectivity; it never searches nearby positions,
    # parses a question, or joins shapes across objects/coordinate frames.
    junction_sources=[]
    for relation in relations:
        if relation.get('kind')!='perpendicular':continue
        keys=relation['segment'][0]
        sources=[(n,i) for n in list(root.iter()) if tag(n)=='line' and not excluded(n)
                 for i in (1,2) if [n.get('data-math-x'+str(i)),n.get('data-math-y'+str(i))]==keys]
        if not sources:continue
        node,index=sources[0];obj=object_of(node)
        if obj is None:raise ValueError('constrained point needs object membership')
        point=(float(node.get('x'+str(index))),float(node.get('y'+str(index))))
        frame=_matrix(node,parents)
        if any(o is obj and m==frame and p==point and k!=keys for o,m,p,k,a in junction_sources):
            raise ValueError('coincident constrained points have distinct owners')
        anchor=ET.Element(NS+'circle',{'r':'0','fill':'none','stroke':'none',
            'cx':str(point[0]),'cy':str(point[1]),'data-math-cx':keys[0],'data-math-cy':keys[1]})
        if node.get('transform'):anchor.set('transform',node.get('transform'))
        parent=parents[node];parent.append(anchor);parents[anchor]=parent
        old_id=identity(anchor);anchor_id=old_id.replace('-','_')
        while anchor_id in ids:anchor_id+='_'
        ids[anchor_id]=ids.pop(old_id);anchor.set('id',anchor_id)
        junction_sources.append((obj,frame,point,keys,anchor_id))
    for node in list(root.iter()):
        if excluded(node) or tag(node) not in {'polygon','polyline','line'}:continue
        matches=[j for j in junction_sources if object_of(node) is j[0] and _matrix(node,parents)==j[1]]
        if not matches:continue
        if tag(node)=='line':
            for i in (1,2):
                p=(float(node.get('x'+str(i))),float(node.get('y'+str(i))))
                for _,_,point,_,anchor in matches:
                    if p==point:
                        node.set('data-math-x'+str(i),anchor+'.cx');node.set('data-math-y'+str(i),anchor+'.cy')
        else:
            points=shape_vertices(node);raw=node.get('data-math-points')
            if node.get('data-right-angle') or not any(tuple(p)==j[2] for p in points for j in matches):continue
            pairs=point_template_pairs(raw,len(points),tag(node)=='polygon') if raw else []
            pairs=pairs or [(f'{x:.12g}',f'{y:.12g}') for x,y in points]
            changed=False
            for i,p in enumerate(points):
                for _,_,point,_,anchor in matches:
                    if tuple(p)==point:
                        pairs[i]=('{'+anchor+'.cx}','{'+anchor+'.cy}');changed=True
            if changed:
                node.set('data-math-points',' '.join(x+','+y for x,y in pairs))
                node.set('data-scene-junction-boundary','true')
    specs=copy.deepcopy(descriptors)
    # Collection constructors own only their declared row's geometry. Keep the
    # original row/scene containers, labels and IDs outside that write scope.
    # Each row exports an identity, so a multi-row descriptor cannot silently
    # replace the first row while leaving the other comparison untouched.
    collections=[]
    for d in specs:
        kind=d.get('kind')
        if kind not in {'fraction_bars','ratio_tape','count_circles'}:
            collections.append(d);continue
        target=ids.get(d.get('target_id'))
        row_key='bars' if kind=='fraction_bars' else 'rows'
        rows=d.get(row_key) if kind!='count_circles' else [None]
        if not isinstance(rows,list) or not rows:raise ValueError('collection needs declared rows')
        row_ids=d.get('row_target_ids')
        if row_ids is None and (target is None or tag(target)!='g'):
            raise ValueError('collection needs a group owner')
        if row_ids is not None and (len(row_ids)!=len(rows) or len(set(row_ids))!=len(row_ids)):
            raise ValueError('each collection row needs one distinct owner')
        row_nodes=[ids.get(k) for k in row_ids] if row_ids is not None else [target]*len(rows)
        if any(n is None or tag(n)!='g' for n in row_nodes):raise ValueError('missing collection row owner')
        frame_ids=d.get('frame_ids')
        if frame_ids is not None:
            if kind!='fraction_bars' or len(frame_ids)!=len(rows):
                raise ValueError('each fraction row needs one authored frame')
            for owner,frame_id in zip(row_nodes,frame_ids):
                frame=ids.get(frame_id)
                if frame is None and any(tag(n)=='rect' for n in owner):
                    continue  # The authored cell surface already owns its extent.
                if frame is None or tag(frame)!='rect':
                    raise ValueError('fraction frame must identify an authored read-only rectangle')
                if object_of(frame) is not object_of(owner):
                    raise ValueError('fraction frame and construction must share their scene object')
        candidates=[n for n in target if tag(n) in SHAPES] if target is not None else []
        grouped=[]
        if row_ids is not None:
            grouped=[[n for n in owner if tag(n) in SHAPES] for owner in row_nodes]
        elif len(rows)==1:
            grouped=[candidates]
        elif kind=='ratio_tape':
            counts=[r.get('count') for r in rows]
            if any(type(c) is not int or c<1 for c in counts) or len(candidates)!=sum(counts) or any(tag(n)!='rect' for n in candidates):
                raise ValueError('ratio rows need explicit member ownership')
            at=0
            for count in counts:grouped.append(candidates[at:at+count]);at+=count
        else:
            levels=sorted({float(n.get('y')) for n in candidates if tag(n)=='rect'})
            if len(levels)!=len(rows):raise ValueError('fraction rows exceed their declared owner')
            for y in levels:
                grouped.append([n for n in candidates if (tag(n)=='rect' and float(n.get('y'))==y) or
                    (tag(n)=='line' and min(float(n.get('y1')),float(n.get('y2')))==y)])
            if set(n for group in grouped for n in group)!=set(candidates):
                raise ValueError('fraction geometry has no declared row')
        row_units=[[n for n in owner if tag(n)=='g' and any(tag(e) in SHAPES for e in n.iter())] for owner in row_nodes]
        for i,(owner,members,units) in enumerate(zip(row_nodes,grouped,row_units)):
            if kind=='fraction_bars':
                # The existing bar constructor owns rectangular partitions and
                # their straight dividers, not every painted member of a
                # containing subject. Keep other authored contours/decorations
                # outside its write domain and at their original paint index.
                members=[n for n in members if tag(n) in {'rect','line'}]
            if kind=='ratio_tape' and not units and members:
                # A containing subject may own a frame/handles as well as its
                # plain mathematical cells. The descriptor's unit dimensions
                # and count identify an exact construction, not nearby shapes.
                # Ambiguous or inconsistent collections remain invalid.
                try:
                    cells=[n for n in members if tag(n)=='rect'
                           and math.isclose(float(n.get('width')),float(d['unit_width']),abs_tol=1e-6)
                           and math.isclose(float(n.get('height')),float(d['height']),abs_tol=1e-6)]
                except (TypeError,ValueError,KeyError):cells=[]
                if len(cells)==rows[i].get('count'):
                    members=cells
            if frame_ids is not None:
                # Read-only frame ownership does not depend on whether it is
                # authored beside the row group or as one of its children.
                members=[n for n in members if n.get('id') not in frame_ids]
            if units:
                # Existing compound units already own their drawing. A ratio
                # count consumes those units; it cannot create a second tape
                # because there are no direct plain-cell construction members.
                if kind!='ratio_tape' or members or type(rows[i].get('count')) is not int or len(units)!=rows[i]['count']:
                    raise ValueError('collection construction cannot overwrite or duplicate authored compound units')
                collections.append({'kind':'ratio_tape','target_id':identity(owner),
                    '_coordinate_role':'validate_collection','_unit_ids':[identity(n) for n in units],
                    '_count':rows[i]['count']})
                continue
            if any(tag(n) not in ({'circle'} if kind=='count_circles' else {'rect','line'}) for n in members):
                raise ValueError('collection contains unrelated geometry')
            scope=ET.Element(NS+'g');scope_id=identity(scope)
            insert=min((list(owner).index(n) for n in members),default=len(owner))
            for n in members:owner.remove(n);scope.append(n);parents[n]=scope
            owner.insert(insert,scope);parents[scope]=owner
            row=copy.deepcopy(d);row.pop('row_target_ids',None)
            row.pop('frame_ids',None)
            row.update(target_id=scope_id,_coordinate_role='construct_members',
                       _member_ids=[identity(n) for n in members])
            if kind!='count_circles':
                row[row_key]=[rows[i]]
                cells=[n for n in members if tag(n)=='rect']
                if kind=='fraction_bars' and (frame_ids is not None or not {'width','height'}<=d.keys()):
                    if frame_ids is not None and frame_ids[i] in ids:
                        row['_frame_id']=frame_ids[i]
                        row['_read_ids']=[frame_ids[i]]
                    row['_cell_ids']=[identity(n) for n in cells]
                    if not cells and not row.get('_frame_id'):
                        raise ValueError('empty fraction construction needs a reference frame')
                    # Mathematical completion owns the selected count; the
                    # authored cells own the material's unselected paint.
                    unselected={n.get('fill') for n in cells
                                if n.get('fill','').lower() not in {rows[i]['fill'].lower(),'none',''}}
                    if len(unselected)==1:
                        paint=next(iter(unselected))
                        if paint and re.fullmatch(r'#[0-9a-fA-F]{6}',paint):row['_empty_fill']=paint
                elif cells:
                    row['x']=min(float(n.get('x')) for n in cells)
                    row['y']=min(float(n.get('y')) for n in cells)
                else:row['y']=float(d['y'])+i*(float(d['height'])+float(d.get('row_gap',d.get('gap',0))))
                if len(rows)>1 and not row.get('comparison_id'):
                    row['comparison_id']='collection:'+d['target_id']
            collections.append(row)
    specs=collections
    authored_constructors={d.get('target_id'):d for d in specs}
    # A constructor target is not the complete scene object. Lower a declared
    # boundary into a private construction group, leaving all other members in
    # place. This does not move them or ask the constructor to recreate them.
    boundary_alias={}
    for d in specs:
        if d.get('kind') not in {'triangle_marks','prism_layers'}:continue
        target=ids.get(d.get('target_id'))
        if target is None:raise ValueError('missing construction target')
        if d.get('kind')=='prism_layers' and d.get('boundary_id'):
            boundary=ids.get(d['boundary_id'])
            if boundary is None or tag(boundary)!='polygon' or boundary not in set(target.iter()):
                raise ValueError('prism boundary must belong to its declared construction target')
            derived=[]
            for key in d.get('derived_ids',[]):
                node=ids.get(key)
                if node is None or node is boundary or tag(node) not in {'polygon','line','path','polyline'}:
                    raise ValueError('invalid derived prism member')
                if object_of(node) is not object_of(boundary):raise ValueError('derived prism member belongs to another object')
                if node in derived:raise ValueError('duplicate derived prism identity')
                derived.append(node)
            lost=set(d.get('derived_ids',[]))
            for node in root.iter():
                if node in derived:continue
                for key,value in node.attrib.items():
                    if (key in {'data-label-owner','data-grid-source','data-dimension-source'} and value in lost
                            or key.startswith('data-math-') and any(re.search(r'(?<![\w-])'+re.escape(i)+r'\.',value) for i in lost)):
                        raise ValueError('derived prism member has a separately referenced identity')
            for node in derived:parents[node].remove(node)
        elif tag(target)=='polygon':boundary=target
        elif tag(target)=='g':
            boundaries=[n for n in target if tag(n)=='polygon']
            if len(boundaries)>1 and d.get('kind')=='prism_layers':
                boundary,derived=_prism_authored_members(target,d,root)
                if boundary is not None:
                    for member in derived:target.remove(member)
                    boundaries=[boundary]
            if len(boundaries)!=1:raise ValueError('construction needs one explicit boundary')
            boundary=boundaries[0]
        else:raise ValueError('construction target must identify its boundary')
        boundary_id=identity(boundary);boundary_alias[identity(target)]=boundary_id
        parent=parents[boundary];index=list(parent).index(boundary)
        scope=ET.Element(NS+'g');scope_id=identity(scope)
        parent.remove(boundary);scope.append(boundary);parent.insert(index,scope)
        parents[scope]=parent;parents[boundary]=scope
        d['target_id']=scope_id;d['_boundary_id']=boundary_id
        authored_constructors[boundary_id]=d
        authored_constructors[scope_id]=d
        if d['kind']=='triangle_marks':
            d['_coordinate_role']='decorate' if (d.get('construction') or 'from_vertices')=='from_vertices' else 'construct'
            if d['_coordinate_role']=='construct' and boundary.get('data-scene-junction-boundary'):
                raise ValueError('constructor and junction constraint cannot both own the boundary')
            frame=d.get('construction_frame')
            if frame is not None:
                if d['_coordinate_role']!='construct' or not isinstance(frame,list) or len(frame)!=4:
                    raise ValueError('construction frame belongs to a constructed boundary')
                x,y,w,h=map(float,frame)
                if not all(math.isfinite(v) for v in (x,y,w,h)) or min(w,h)<=0:
                    raise ValueError('invalid construction frame')
                # The frame allocates space; seed vertices supply orientation.
                # They are different roles, not competing shape coordinates.
                d['vertices']=[{'x':x,'y':y},{'x':x+w,'y':y},{'x':x,'y':y+h}]
            marks=d.get('angle_marks') or []
            if any(m.get('meaning','equality') not in {'indicator','equality'} for m in marks):
                raise ValueError('unknown angle-mark meaning')
            d['_angle_indicators']=[m for m in marks if m.get('meaning')=='indicator']
            d['angle_marks']=[m for m in marks if m.get('meaning')!='indicator']
            # A glyph consumes its vertex's final rays. Explicit glyph IDs are
            # the wire contract; an exact legacy M(vertex)-...-A path carries
            # the same incidence and can be lowered without proximity guesses.
            points=shape_vertices(boundary)
            for mark in marks:
                v=mark.get('vertex');glyphs=[]
                for node in list(root.iter()):
                    explicit=node.get('id') in (mark.get('glyph_ids') or [])
                    if tag(node)!='path' or excluded(node):continue
                    start=re.match(r'^\s*M\s*([+-]?[\d.]+)[ ,]+([+-]?[\d.]+)',node.get('d',''))
                    incident=(start is not None and re.search(r'[Aa]',node.get('d','')) is not None and
                              type(v) is int and 0<=v<len(points) and tuple(map(float,start.groups()))==tuple(points[v]))
                    if not explicit and not incident:continue
                    if object_of(node) is not object_of(boundary) or _matrix(node,parents)!=_matrix(boundary,parents):
                        if explicit:raise ValueError('angle glyph has a different coordinate owner')
                        continue
                    if any(k.startswith('data-math-') for k in node.attrib):raise ValueError('angle glyph has competing coordinates')
                    glyphs.append(dict(node.attrib));parents[node].remove(node);scope.append(node);parents[node]=scope
                mark['_glyphs']=glyphs
        else:d['_coordinate_role']='augment'
    # Derived geometry refers to an existing source, never repeats its facts
    # or asks the model to expand a shared relation into independent coordinates.
    # An exact second outline is a paint layer of the same boundary, not a
    # second shape with independent seed coordinates. Retain its paint/path
    # commands and make its vertices consume the constructed boundary.
    for d in list(specs):
        if d.get('_coordinate_role')!='construct':continue
        boundary=ids[d['_boundary_id']];points=[tuple(p) for p in shape_vertices(boundary)]
        if len(set(points))!=len(points):continue
        edges={frozenset((points[i],points[(i+1)%len(points)])) for i in range(len(points))}
        for node in list(root.iter()):
            if tag(node)!='path' or excluded(node) or object_of(node) is not object_of(boundary):continue
            if _matrix(node,parents)!=_matrix(boundary,parents):continue
            raw=node.get('d','');pattern=r'[MLZ]|[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?'
            tokens=re.findall(pattern,raw)
            if re.sub(pattern,'',raw).strip(' ,\t\r\n'):continue
            commands=[];seen=set();current=start=None;i=0;valid=True
            while i<len(tokens):
                command=tokens[i];i+=1
                if command=='Z':
                    if current is None or start is None:valid=False;break
                    seen.add(frozenset((current,start)));current=start;commands.append(['Z']);continue
                if command not in {'M','L'} or i+1>=len(tokens):valid=False;break
                try:point=(float(tokens[i]),float(tokens[i+1]))
                except ValueError:valid=False;break
                i+=2
                if point not in points:valid=False;break
                if command=='L':
                    if current is None:valid=False;break
                    seen.add(frozenset((current,point)))
                else:start=point
                current=point;commands.append([command,points.index(point)])
            if not valid or seen!=edges:continue
            if node.get('data-math-d'):raise ValueError('boundary paint has a competing coordinate writer')
            specs.append({'kind':'scene_boundary_trace','target_id':identity(node),
                          '_read_ids':[identity(boundary)],'commands':commands})
    junctions={}
    for n in list(root.iter()):
        source=n.get('data-grid-source')
        if source:
            provider=authored_constructors.get(source)
            if provider is None or provider.get('kind')!='prism_layers' or not provider.get('top_grid'):
                raise ValueError('layer grid needs a declared source grid')
            if identity(n) in {source,provider['target_id'],provider['_boundary_id']}:
                # A source referring to itself is the already-owned top mesh,
                # not a second writer or a newly invented separate layer.
                n.attrib.pop('data-grid-source',None)
                continue
            boundaries=[n] if tag(n) in {'polygon','rect'} else [e for e in n if tag(e) in {'polygon','rect'}]
            if len(boundaries)!=1:raise ValueError('derived grid needs one explicit boundary')
            boundary=boundaries[0];boundary_alias[identity(n)]=identity(boundary)
            # Match the constructor boundary rule: annotations may be members
            # of the object, but are never children of its mesh writer.
            parent=parents[boundary];index=list(parent).index(boundary)
            scope=ET.Element(NS+'g');scope_id=identity(scope)
            mesh=[e for e in n if tag(e)=='line'] if tag(n)=='g' else []
            for e in [boundary,*mesh]:
                parents[e].remove(e);scope.append(e);parents[e]=scope
            parent.insert(index,scope);parents[scope]=parent
            n.attrib.pop('data-grid-source',None)
            specs.append({'kind':'scene_grid','target_id':scope_id,'_boundary_id':identity(boundary),
                          '_coordinate_role':'augment','_read_ids':[provider['target_id']],
                          'grid':copy.deepcopy(provider['top_grid'])})
        if n.get('data-right-angle'):
            references=n.get('data-right-angle').split()
            ends=n.get('data-ray-ends','').split()
            if tag(n)!='polyline' or len(references)!=2 or len(ends)!=2 or any(e not in {'0','1'} for e in ends):
                raise ValueError('right angle needs two lines and their ray endpoints')
            if any(r not in ids or tag(ids[r])!='line' or object_of(ids[r]) is not object_of(n) for r in references):
                raise ValueError('right angle rays must share its scene object')
            n.attrib.pop('data-math-points',None)
            # The angle owner is the intersection of its rays. The little
            # square is only its glyph: its corners are not semantic vertices.
            anchor=ET.Element(NS+'circle',{'r':'0','fill':'none','stroke':'none',
                                         'data-scene-junction':identity(n)})
            if n.get('transform'):anchor.set('transform',n.get('transform'))
            parents[n].append(anchor);parents[anchor]=parents[n]
            anchor_id=identity(anchor);junctions[identity(n)]=anchor_id
            rays,j=_angle_frame(n,references,ids,parents,require_perpendicular=False)
            anchor.set('cx',f'{j[0]:.12g}');anchor.set('cy',f'{j[1]:.12g}')
            specs.append({'kind':'scene_right_angle','target_id':identity(n),'_read_ids':references,
                          '_write_ids':[anchor_id],
                          'ray_ends':list(map(int,ends)),'size':float(n.get('data-marker-size','nan'))})
    # An affine axis owns the numerical projection of its members. Initial SVG
    # positions keep their perpendicular offsets, never their guessed values.
    for d in specs:
        if d.get('kind')!='axis_displacement':continue
        node=ids.get(d.get('target_id'))
        if node is None or tag(node) not in {'line','path'}:raise ValueError('displacement needs its guide identity')
        if tag(node)=='path':axis_path(node)
        for attr,key in [('data-axis-source','axis_id'),('data-axis-from','start_id'),('data-axis-delta','delta')]:
            value=str(d[key]);old=node.get(attr)
            if old is not None and (float(old)!=float(value) if key=='delta' else old!=value):
                raise ValueError('conflicting numeric displacement relation')
            node.set(attr,value)
    specs=[d for d in specs if d.get('kind')!='axis_displacement']
    numeric_axes={identity(n):n for n in root.iter()
                  if n.get('data-axis-range') is not None or n.get('data-axis-calibration') is not None}
    # Corresponding quantity axes share one affine calibration. Resolve this
    # numeric relationship before either axis projects its members; an authored
    # endpoint range on a dependent axis is only a seed, not a second authority.
    calibrated=set();calibrating=set()
    def calibrate(key):
        if key in calibrated:return
        if key in calibrating:raise ValueError('cyclic axis calibration')
        axis=numeric_axes[key];source=axis.get('data-axis-calibration')
        if source is not None:
            if source not in numeric_axes or object_of(axis) is not object_of(numeric_axes[source]):
                raise ValueError('axis calibration needs a source in the same scene object')
            calibrating.add(key);calibrate(source)
            pairs=[list(map(float,p.split())) for p in axis.get('data-axis-pairs','').split(';')]
            if len(pairs)!=2 or any(len(p)!=2 for p in pairs) or not all(math.isfinite(v) for p in pairs for v in p):
                raise ValueError('axis calibration needs two finite corresponding pairs')
            (a,b),(c,d)=pairs
            if c==a or (d-b)/(c-a)<=0:raise ValueError('axis calibration needs an increasing affine relation')
            limits=list(map(float,numeric_axes[source].get('data-axis-range').split()))
            derived=[b+(v-a)*(d-b)/(c-a) for v in limits]
            axis.set('data-axis-range',' '.join(f'{v:.12g}' for v in derived))
            calibrating.remove(key)
        limits=list(map(float,axis.get('data-axis-range','').split()))
        if tag(axis)!='line' or len(limits)!=2 or not all(math.isfinite(v) for v in limits) or limits[1]<=limits[0]:
            raise ValueError('axis needs two increasing endpoint values')
        calibrated.add(key)
    for axis_id in numeric_axes:calibrate(axis_id)
    for d in specs:
        if d.get('kind')!='number_line_ticks' or d.get('target_id') not in numeric_axes:continue
        for tick in d.get('ticks',[]):
            node=ids.get(tick.get('tick_id'))
            if node is None or tag(node)!='line':raise ValueError('numeric tick needs its line identity')
            for attr,value in [('data-axis-source',d['target_id']),('data-axis-value',str(tick['value']))]:
                old=node.get(attr)
                if old is not None and (float(old)!=float(value) if attr=='data-axis-value' else old!=value):
                    raise ValueError('conflicting numeric tick relation')
                node.set(attr,value)
    axis_objects={object_of(axis) for axis in numeric_axes.values()}
    # An arrow marker's attachment point is its tip. Keep this ownership local
    # to the numeric guide: other uses of the authored marker remain untouched.
    for guide in list(root.iter()):
        if guide.get('data-axis-from') is None:continue
        for attr in ('marker-start','marker-end'):
            match=re.fullmatch(r'url\(#([^()]+)\)',guide.get(attr,''))
            marker=ids.get(match.group(1)) if match else None
            if marker is None or tag(marker)!='marker':continue
            shapes=[n for n in marker.iter() if tag(n) in SHAPES]
            if len(shapes)!=1 or tag(shapes[0]) not in {'polygon','path'}:continue
            try:points=shape_vertices(shapes[0])
            except ValueError:continue
            if len(points)!=3:continue
            marker_parents={n:p for p in marker.iter() for n in p}
            m=_matrix(shapes[0],marker_parents)
            points=[(m[0]*x+m[2]*y+m[4],m[1]*x+m[3]*y+m[5]) for x,y in points]
            tips=[p for i,p in enumerate(points) if abs(points[(i+1)%3][0]-points[(i+2)%3][0])<1e-9
                  and abs(p[0]-points[(i+1)%3][0])>1e-9]
            if len(tips)!=1:continue
            tip=tips[0]
            if all(abs(float(marker.get(key,'0'))-v)<1e-9 for key,v in zip(('refX','refY'),tip)):continue
            owned=copy.deepcopy(marker);owned.attrib.pop('id',None)
            # Child IDs belong to the original definition, not to this copy.
            for child in owned.iter():child.attrib.pop('id',None)
            for key,v in zip(('refX','refY'),tip):owned.set(key,f'{v:.12g}')
            parents[marker].append(owned);parents[owned]=parents[marker]
            guide.set(attr,'url(#'+identity(owned)+')')
    # A separate polygon arrowhead has the same endpoint ownership as an SVG
    # marker. Exact incidence identifies the shaft, without nearest-shape tests.
    for glyph in list(root.iter()):
        if excluded(glyph) or tag(glyph)!='polygon' or object_of(glyph) not in axis_objects:continue
        points=shape_vertices(glyph)
        if len(points)!=3:continue
        matches=[]
        for line in root.iter():
            if tag(line)!='line' or object_of(line) is not object_of(glyph) or _matrix(line,parents)!=_matrix(glyph,parents):continue
            ends=[(float(line.get('x'+i)),float(line.get('y'+i))) for i in ('1','2')]
            dx,dy=ends[1][0]-ends[0][0],ends[1][1]-ends[0][1];length=math.hypot(dx,dy)
            if length<=1e-9:continue
            u=(dx/length,dy/length);normal=(-u[1],u[0])
            for end,p in enumerate(ends):
                tip=next((i for i,q in enumerate(points) if tuple(q)==tuple(p)),None)
                if tip is None:continue
                base=[q for i,q in enumerate(points) if i!=tip]
                mid=tuple((base[0][k]+base[1][k])/2-p[k] for k in (0,1))
                edge=tuple(base[0][k]-base[1][k] for k in (0,1))
                if abs(sum(mid[k]*normal[k] for k in (0,1)))>1e-6 or abs(sum(edge[k]*u[k] for k in (0,1)))>1e-6:continue
                if sum(mid[k]*u[k] for k in (0,1))*(1 if end else -1)>=0:continue
                offsets=[[sum((q[k]-p[k])*v[k] for k in (0,1)) for v in (u,normal)] for q in points]
                matches.append((line,end,offsets))
        if len(matches)>1:raise ValueError('arrowhead has ambiguous endpoint ownership')
        if not matches:continue
        line,end,offsets=matches[0]
        if identity(line) not in numeric_axes and not line.get('data-axis-from'):
            raise ValueError('axis displacement arrow has no numeric relationship')
        specs.append({'kind':'scene_endpoint_glyph','target_id':identity(glyph),
                      '_read_ids':[identity(line)],'end':end,'offsets':offsets})
    for node in root.iter():
        if (not excluded(node) and object_of(node) in axis_objects
                and tag(node) in {'line','path','polyline'} and node.get('id') not in numeric_axes
                and any(node.get(k) for k in ('marker-start','marker-end'))
                and not node.get('data-axis-source')):
            raise ValueError('axis displacement arrow has no numeric relationship')
    specs=[d for d in specs if not (d.get('kind')=='number_line_ticks' and d.get('target_id') in numeric_axes)]
    for n in list(root.iter()):
        axis_id=n.get('data-axis-source')
        if not axis_id:continue
        if axis_id not in numeric_axes or object_of(n) is not object_of(ids[axis_id]):
            raise ValueError('numeric member needs its owned affine axis')
        start=n.get('data-axis-from');value=n.get('data-axis-value')
        if (start is None)==(value is None):raise ValueError('numeric member needs one value source')
        reads=[axis_id]
        if start is not None:
            if (start not in ids or ids[start].get('data-axis-source')!=axis_id
                    or not any(ids[start].get(k) is not None for k in ('data-axis-value','data-axis-from'))
                    or n.get('data-axis-delta') is None):
                raise ValueError('numeric displacement needs its start on the same axis')
            reads.append(start)
        elif not math.isfinite(float(value)):raise ValueError('nonfinite axis value')
        if tag(n) not in {'line','circle','path'} or (start and tag(n) not in {'line','path'}) or (tag(n)=='path' and not start):
            raise ValueError('numeric relation needs a point, tick or displacement line')
        for attr in ('x1','y1','x2','y2','cx','cy','d'):
            n.attrib.pop('data-math-'+attr,None)
        specs.append({'kind':'scene_axis_member','target_id':identity(n),'_read_ids':reads,
                      'value':None if value is None else float(value),
                      'delta':None if start is None else float(n.get('data-axis-delta'))})
    # A dimension guide is a derived segment of a physical edge, not another
    # independently positioned line. Its enclosure supplies final clearance.
    for n in list(root.iter()):
        source=n.get('data-dimension-source')
        if not source:continue
        enclosure=n.get('data-dimension-enclosure',source)
        indexes=list(map(int,n.get('data-dimension-vertices','').split()))
        if tag(n)!='line' or source not in ids or enclosure not in ids or len(indexes)!=2 or indexes[0]==indexes[1]:
            raise ValueError('dimension guide needs an edge and its physical enclosure')
        body=ids[enclosure]
        if n in body.iter() or any(object_of(ids[k]) is not object_of(n) for k in (source,enclosure)):
            raise ValueError('dimension guide must be separate from its owned physical body')
        gap=float(n.get('data-dimension-gap','12'))
        if not math.isfinite(gap) or gap<=0:raise ValueError('dimension clearance must be positive')
        reads=[source,enclosure]+[identity(c) for c in body.iter() if tag(c) in SHAPES]
        reads += [d['target_id'] for d in specs if ids.get(d.get('target_id')) in set(body.iter())]
        for attr in ('x1','y1','x2','y2'):n.attrib.pop('data-math-'+attr,None)
        specs.append({'kind':'scene_dimension','target_id':identity(n),'_read_ids':list(dict.fromkeys(reads)),
                      'enclosure':enclosure,'vertices':indexes,'gap':gap})
    # Named point annotations export semantic vertex identities. Equations
    # such as a symbol = measure (or ?) can refer to that same identity rather
    # than introducing an independently guessed angle index.
    named_vertices={}
    for n in root.iter():
        if excluded(n) or tag(n)!='text' or n.get('data-label-kind')!='point':continue
        symbol=''.join(n.itertext()).strip()
        indexes=n.get('data-label-vertices','').strip()
        if not re.fullmatch(r'[^\W\d]\w*',symbol) or not re.fullmatch(r'\d+',indexes):continue
        owner=boundary_alias.get(n.get('data-label-owner'),n.get('data-label-owner'))
        named_vertices.setdefault((owner,symbol),set()).add(int(indexes))
    labels=[];covered=set()
    for n in list(root.iter()):
        if excluded(n) or n in covered:continue
        if tag(n)!='text' and not (tag(n)=='g' and n.get('data-label-kind')):continue
        texts={e for e in n.iter() if tag(e)=='text'}
        if not texts:continue
        if any(tag(e) not in {'g','text','tspan','title','desc'} for e in n.iter()):raise ValueError('label group contains geometry')
        kind=n.get('data-label-kind','fixed')
        owner_id=n.get('data-label-owner')
        if kind in {'inside','outside'} and owner_id not in ids:
            # Caption membership has an existing structural default. A missing
            # redundant name cannot detach it from the actual enclosing subject.
            # Vertex/edge/angle references never use this default.
            parent=parents.get(n)
            if parent is not None and tag(parent)=='g' and any(tag(e) in SHAPES for e in parent.iter()):
                owner_id='parent'
        if owner_id=='parent':
            owner=parents.get(n)
            if kind not in {'inside','outside'} or owner is None or tag(owner)!='g' or not any(tag(e) in SHAPES for e in owner.iter()):
                raise ValueError('parent label ownership needs a geometric group and inside/outside relation')
            owner_id=identity(owner)
            n.set('data-label-owner',owner_id)
        if kind=='fixed' and owner_id in annotation_containers:
            owner_id=identity(object_of(n))
        if kind=='angle' and owner_id in junctions:
            kind='point';owner_id=junctions[owner_id]
            n.set('data-label-kind',kind);n.set('data-label-owner',owner_id)
            n.set('data-label-vertices','0')
        if not owner_id:
            if kind!='fixed':raise ValueError('constrained label needs an explicit shape owner')
            owner=object_of(n)
            if owner is None:raise ValueError('annotation has no scene object')
            owner_id=identity(owner)
        if kind in {'point','edge','angle'}:owner_id=boundary_alias.get(owner_id,owner_id)
        owner=ids.get(owner_id)
        if owner is None:raise ValueError('label references a missing shape')
        if kind=='segment' and tag(owner)=='g':
            # A dimension is often authored as a line with two perpendicular
            # end caps. Resolve that compound's unique measured segment by
            # incidence, never by longest-line or nearest-label heuristics.
            shapes=[e for e in owner.iter() if tag(e) in SHAPES]
            lines=[e for e in shapes if tag(e)=='line']
            candidates=[]
            if len(lines)==len(shapes):
                from ai.visuals.scene_layout import vertices
                for line in lines:
                    a,b=vertices(line,parents);u=(b[0]-a[0],b[1]-a[1]);length=math.hypot(*u)
                    if length<=1e-9:continue
                    caps=[cap for cap in lines if cap is not line]
                    if not caps:candidates.append(line);continue
                    if len(caps)!=2:continue
                    incidence=[]
                    for cap in caps:
                        c,d=vertices(cap,parents);v=(d[0]-c[0],d[1]-c[1]);span=math.hypot(*v)
                        if span<=1e-9 or abs(sum(u[k]*v[k] for k in (0,1)))>1e-9*length*span:break
                        ends=[]
                        for i,p in enumerate((a,b)):
                            cross=(p[0]-c[0])*v[1]-(p[1]-c[1])*v[0]
                            along=sum((p[k]-c[k])*v[k] for k in (0,1))
                            if abs(cross)<=1e-9*span and -1e-9<=along<=span*span+1e-9:ends.append(i)
                        incidence.append(ends)
                    if sorted(incidence)==[[0],[1]]:candidates.append(line)
            if len(candidates)!=1:raise ValueError('compound segment needs one unambiguous measured line')
            owner=candidates[0];owner_id=identity(owner);n.set('data-label-owner',owner_id)
        if kind=='inside' and tag(owner)=='g' and owner_id not in boundary_alias:
            # Scene groups express membership, not a closed mathematical
            # domain. A caption inside that container retains its authored
            # placement; an interior constraint must name a shape/construction.
            # Do not ask the browser to fit it inside an incidental point or
            # marker belonging to the same composite object.
            kind='fixed';n.set('data-label-kind',kind)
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
        # Intrinsic topology can supply omitted indices only when there is
        # exactly one possible relation: a line's edge or a circle's point.
        if not indexes and ((kind=='edge' and tag(owner)=='line') or (kind=='point' and tag(owner)=='circle')):
            indexes=[0,1] if kind=='edge' else [0]
            n.set('data-label-vertices',' '.join(map(str,indexes)))
        if kind=='angle':
            facts=authored_constructors.get(owner_id)
            label_text=''.join(n.itertext()).strip()
            equation=re.fullmatch(r'([^\W\d]\w*)\s*=\s*(.+)',label_text)
            named_index=None
            if equation:
                matches=named_vertices.get((owner_id,equation.group(1)),set())
                if len(matches)>1:raise ValueError('ambiguous named angle vertex')
                if matches:
                    named_index=next(iter(matches))
                    count=len(shape_vertices(owner))
                    if count<3 or named_index>=count:raise ValueError('named angle needs its boundary vertex')
                    indexes=[(named_index+1)%count,named_index,(named_index-1)%count]
                    n.set('data-label-vertices',' '.join(map(str,indexes)))
                label_text=equation.group(2)
            value=re.fullmatch(r'\s*([+-]?\d+(?:\.\d+)?)\s*°\s*',label_text)
            degrees=(facts or {}).get('angle_degrees') or []
            if value and degrees:
                candidates=[i for i,v in enumerate(degrees) if v is not None and abs(float(v)-float(value.group(1)))<1e-6]
                # Join a displayed known measure to the same owner's declared
                # fact. Unique mathematical identity resolves a stale index;
                # equal measures remain ambiguous and retain an explicit index.
                if len(candidates)==1:
                    i=candidates[0];indexes=[(i+1)%3,i,(i+2)%3]
                    if named_index is not None and named_index!=i:
                        raise ValueError('named angle disagrees with its declared measure')
                    n.set('data-label-vertices',' '.join(map(str,indexes)))
                elif not candidates or len(indexes)!=3 or indexes[1] not in candidates:
                    raise ValueError('angle label disagrees with its declared measure')
        if kind=='edge' and tag(owner)=='line' and len(indexes)==2 and set(indexes)=={0,1}:
            # A freestanding dimension line identifies a segment, not the
            # oriented boundary of a closed shape. Use the existing segment
            # callout relation so clearance cannot strand it on a wrong side.
            # Polygon/rectangle edges retain their edge topology unchanged.
            kind='segment';indexes=[]
        if kind=='segment' and not indexes and tag(owner) in {'rect','circle','ellipse','polygon'}:
            # A callout to a closed region identifies that whole region. It
            # cannot select an edge without vertex incidence. Keep its actual
            # owner and use the existing region-clearance relation.
            kind='outside';n.set('data-label-kind',kind)
        if kind=='segment':
            curve=tag(owner)=='path' and owner.get('data-axis-from') is not None
            if (tag(owner)!='line' and not curve) or indexes:
                raise ValueError('segment callout needs one line owner and no vertex indices')
            # A line annotation identifies the segment through its midpoint.
            # The browser's existing point-leader behavior makes that ownership
            # visible even when clearance requires the text to move far away.
            anchor=ET.Element(NS+'circle',{'r':'0','fill':'none','stroke':'none'})
            if owner.get('transform'):anchor.set('transform',owner.get('transform'))
            ends=([axis_path(owner)[0][1][0],axis_path(owner)[-1][1][-1]] if curve else
                  [(float(owner.get('x1',0)),float(owner.get('y1',0))),(float(owner.get('x2',0)),float(owner.get('y2',0)))])
            midpoint=axis_path_midpoint(owner) if curve else tuple((ends[0][i]+ends[1][i])/2 for i in (0,1))
            for out,v in zip(('cx','cy'),midpoint):anchor.set(out,str(v))
            parent=parents[owner];parent.append(anchor);parents[anchor]=parent
            specs.append({'kind':'scene_midpoint','target_id':identity(anchor),'_read_ids':[owner_id]})
            kind='point';owner_id=identity(anchor);indexes=[0]
            n.set('data-label-kind',kind);n.set('data-label-owner',owner_id);n.set('data-label-vertices','0')
        labels.append({'target_id':identity(n),'owner_id':owner_id,'kind':kind,'vertices':indexes})
        covered.update(texts)
    # A fraction-valued label attached to a partitioned area must be covered
    # by the same mathematical owner as that area, including example regions.
    # SVG paint and a plausible caption are not substitutes for a relation.
    # Read only an explicit numeric fraction on its structural owner; never
    # infer values from a question, subject noun, color, or nearby geometry.
    from fractions import Fraction
    # Bar rows, rectangular grids and sectors describe the same part/whole
    # relation. Index that relation independently of its constructor's shape.
    # Keep duplicate declarations visible so ambiguity is never overwritten.
    fraction_scopes={}
    for descriptor in specs:
        kind=descriptor.get('kind')
        if kind not in {'fraction_bars','fraction_grid','fraction_circle'}:continue
        parts=descriptor.get('bars',[]) if kind=='fraction_bars' else [descriptor]
        fraction_scopes.setdefault(descriptor['target_id'],[]).extend(parts)
    for relation in labels:
        if relation['kind'] not in {'inside','outside','fixed'}:continue
        label=ids[relation['target_id']]
        values=re.findall(r'(?<![\w./])(\d+)\s*/\s*(\d+)(?![\w./])',''.join(label.itertext()))
        if len(values)!=1:continue
        owner=ids.get(relation['owner_id'])
        if owner is None or tag(owner)!='g':continue
        cell_groups=[n for n in owner.iter() if tag(n)=='g' and len([c for c in n if tag(c)=='rect'])>=2
                     and all(tag(c) in {'rect','line','title','desc'} for c in n)]
        if not cell_groups:continue
        owned=[part for n in owner.iter() for part in fraction_scopes.get(n.get('id'),[])]
        if len(owned)!=1:
            raise ValueError('fraction-valued area has no unique mathematical owner')
        numerator,denominator=map(int,values[0]);bar=owned[0]
        try: agrees=Fraction(numerator,denominator)==Fraction(bar['numerator'],bar['denominator'])
        except (ValueError,TypeError,ZeroDivisionError): agrees=False
        if not agrees:raise ValueError('fraction label disagrees with its mathematical owner')
    # Constructors and the browser receive this same normalized graph. There is
    # no separately generated label inventory to disagree with the actual SVG.
    visible={'text','path','line','polyline','polygon','rect','circle','ellipse','image','use'}
    objects=[o for o in objects if any(tag(n) in visible for n in ids[o['target_id']].iter())]
    live_ids={o['target_id'] for o in objects}
    for o in objects:o['overlap_with']=[other for other in o['overlap_with'] if other in live_ids]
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


def _angle_frame(node,references,ids,parents,require_perpendicular=True):
    from ai.visuals.scene_layout import vertices, _matrix
    inverse=_inverse(_matrix(node,parents))
    def local(p):
        x,y=p;a,b,c,d,e,f=inverse
        return a*x+c*y+e,b*x+d*y+f
    rays=[[local(p) for p in vertices(ids[key],parents)] for key in references]
    (a,b),(c,d)=rays
    u=(b[0]-a[0],b[1]-a[1]);v=(d[0]-c[0],d[1]-c[1]);cross=u[0]*v[1]-u[1]*v[0]
    lengths=math.hypot(*u)*math.hypot(*v)
    if lengths<=0 or abs(cross)<1e-12 or (require_perpendicular and abs(u[0]*v[0]+u[1]*v[1])/lengths>1e-5):
        raise ValueError('right angle references nonperpendicular rays')
    t=((c[0]-a[0])*v[1]-(c[1]-a[1])*v[0])/cross
    return rays,(a[0]+t*u[0],a[1]+t*u[1])


def complete_relation(svg,spec):
    """Realize explicitly declared relations in the owners' coordinate frames."""
    from ai.visuals.scene_layout import vertices, _matrix
    root=ET.fromstring(svg);parents={n:p for p in root.iter() for n in p}
    ids={n.get('id'):n for n in root.iter() if n.get('id')};node=ids[spec['target_id']]
    if spec['kind'] in {'scene_axis_member','scene_midpoint','scene_boundary_trace','scene_endpoint_glyph'}:
        inverse=_inverse(_matrix(node,parents))
        def local(p):
            x,y=p;a,b,c,d,e,f=inverse
            return a*x+c*y+e,b*x+d*y+f
        source=ids[spec['_read_ids'][0]]
        points=vertices(source,parents)
        if spec['kind']=='scene_endpoint_glyph':
            a,b=[local(p) for p in points];length=math.dist(a,b)
            if length<=1e-9:raise ValueError('arrowhead needs a nonzero shaft')
            u=((b[0]-a[0])/length,(b[1]-a[1])/length);normal=(-u[1],u[0]);p=[a,b][spec['end']]
            node.set('points',' '.join(f'{p[0]+s*u[0]+t*normal[0]:.12g},{p[1]+s*u[1]+t*normal[1]:.12g}' for s,t in spec['offsets']))
        elif spec['kind']=='scene_boundary_trace':
            commands=[]
            for command in spec['commands']:
                if command[0]=='Z':commands.append('Z');continue
                x,y=local(points[command[1]])
                commands.append(f'{command[0]} {x:.12g} {y:.12g}')
            node.set('d',' '.join(commands))
        elif spec['kind']=='scene_midpoint':
            if tag(source)=='path':
                x,y=axis_path_midpoint(source);m=_matrix(source,parents)
                midpoint=(m[0]*x+m[2]*y+m[4],m[1]*x+m[3]*y+m[5])
            else:midpoint=tuple(sum(p[k] for p in points)/len(points) for k in (0,1))
            x,y=local(midpoint)
            node.set('cx',f'{x:.12g}');node.set('cy',f'{y:.12g}')
        else:
            a,b=points;dx,dy=b[0]-a[0],b[1]-a[1];length=math.hypot(dx,dy)
            if length<=1e-9:raise ValueError('zero length affine axis')
            lo,hi=map(float,source.get('data-axis-range').split())
            u=(dx/length,dy/length);normal=(-u[1],u[0]);current=vertices(node,parents)
            offsets=[(p[0]-a[0])*normal[0]+(p[1]-a[1])*normal[1] for p in current]
            if spec['value'] is not None:values=[spec['value']]*len(current)
            else:
                origin=ids[spec['_read_ids'][1]]
                if origin.get('data-axis-value') is not None:
                    value=float(origin.get('data-axis-value'))
                else:
                    # A displacement exports its terminal value. Its two
                    # endpoints never export an invented midpoint value.
                    p=vertices(origin,parents)[-1]
                    projected=(p[0]-a[0])*u[0]+(p[1]-a[1])*u[1]
                    value=lo+projected/length*(hi-lo)
                values=[value,value+spec['delta']]
                if abs(offsets[0]-offsets[1])>1e-6:raise ValueError('displacement must be parallel to its axis')
            if spec['value'] is not None and tag(node)=='line' and offsets[0]*offsets[1]>1e-9:
                raise ValueError('valued tick must cross its axis')
            if not all(math.isfinite(v) and lo-1e-9<=v<=hi+1e-9 for v in values):
                raise ValueError('numeric member lies outside its declared axis')
            result=[]
            for offset,v in zip(offsets,values):
                if tag(node)=='circle':offset=0
                distance=(v-lo)/(hi-lo)*length
                result.append(local((a[0]+u[0]*distance+normal[0]*offset,a[1]+u[1]*distance+normal[1]*offset)))
            attrs=[('cx','cy')] if tag(node)=='circle' else [('x1','y1'),('x2','y2')]
            if tag(node)=='path':
                # Preserve the curve's perpendicular profile while projecting
                # every control point through the same numeric axis relation.
                span=sum((current[-1][k]-current[0][k])*u[k] for k in (0,1))
                if abs(span)<=1e-9:raise ValueError('axis guide has no directed span')
                m=_matrix(node,parents);commands=[]
                for command,controls in axis_path(node):
                    mapped=[]
                    for x,y in controls:
                        p=(m[0]*x+m[2]*y+m[4],m[1]*x+m[3]*y+m[5])
                        fraction=sum((p[k]-current[0][k])*u[k] for k in (0,1))/span
                        offset=sum((p[k]-a[k])*normal[k] for k in (0,1))
                        distance=(values[0]+fraction*spec['delta']-lo)/(hi-lo)*length
                        mapped.append(local(tuple(a[k]+u[k]*distance+normal[k]*offset for k in (0,1))))
                    commands.append(command+' '+' '.join(f'{x:.12g},{y:.12g}' for x,y in mapped))
                node.set('d',' '.join(commands))
            else:
                for (xname,yname),(x,y) in zip(attrs,result):node.set(xname,f'{x:.12g}');node.set(yname,f'{y:.12g}')
    elif spec['kind']=='scene_dimension':
        source=ids[spec['_read_ids'][0]];points=vertices(source,parents)
        indexes=spec['vertices']
        if any(i<0 or i>=len(points) for i in indexes):raise ValueError('dimension edge vertex is missing')
        a,b=[points[i] for i in indexes];length=math.dist(a,b)
        if length<=1e-9:raise ValueError('dimension edge has zero length')
        normal=(-(b[1]-a[1])/length,(b[0]-a[0])/length);envelope=[]
        for shape in ids[spec['enclosure']].iter():
            if tag(shape) not in SHAPES:continue
            if tag(shape) in {'circle','ellipse'}:
                cx,cy=float(shape.get('cx','0')),float(shape.get('cy','0'))
                rx=float(shape.get('r',shape.get('rx','0')));ry=float(shape.get('r',shape.get('ry','0')))
                m=_matrix(shape,parents)
                envelope.extend((m[0]*x+m[2]*y+m[4],m[1]*x+m[3]*y+m[5]) for x,y in [(cx-rx,cy-ry),(cx+rx,cy-ry),(cx+rx,cy+ry),(cx-rx,cy+ry)])
            else:envelope.extend(vertices(shape,parents))
        if not envelope:raise ValueError('dimension enclosure is empty')
        projections=[sum((p[k]-a[k])*normal[k] for k in (0,1)) for p in envelope]
        # The nearer side of the body's projection is the exterior side of
        # this edge. The same translation applies to both endpoints, preserving
        # the physical edge's exact length and direction in world coordinates.
        offsets=[min(projections)-spec['gap'],max(projections)+spec['gap']]
        offset=min(offsets,key=abs);inverse=_inverse(_matrix(node,parents))
        for i,p in enumerate((a,b),1):
            x,y=[p[k]+offset*normal[k] for k in (0,1)]
            node.set('x'+str(i),f'{inverse[0]*x+inverse[2]*y+inverse[4]:.12g}')
            node.set('y'+str(i),f'{inverse[1]*x+inverse[3]*y+inverse[5]:.12g}')
    elif spec['kind']=='scene_grid':
        boundary=ids[spec['_boundary_id']]
        # Read the authored envelope in its own group frame, retaining its paint.
        corners=vertices(boundary,{boundary:None})
        if len(corners)!=4:raise ValueError('a planar grid needs four boundary corners')
        mesh=ET.Element(NS+'g',{'data-layer-grid':'true','stroke':boundary.get('stroke','#27364A'),
                               'stroke-width':boundary.get('stroke-width','1.5'),'fill':'none'})
        for key,offset in [('along_first_edge',0),('along_second_edge',1)]:
            count=spec['grid'].get(key)
            if type(count) is not int or not 1<=count<=200:raise ValueError('invalid shared grid count')
            a,b,c,d=corners[offset:]+corners[:offset]
            for k in range(1,count):
                t=k/count
                ET.SubElement(mesh,NS+'line',{'x1':f'{a[0]+t*(b[0]-a[0]):.12g}','y1':f'{a[1]+t*(b[1]-a[1]):.12g}',
                    'x2':f'{d[0]+t*(c[0]-d[0]):.12g}','y2':f'{d[1]+t*(c[1]-d[1]):.12g}'})
        node[:]=[boundary,mesh]
    elif spec['kind']=='scene_right_angle':
        rays,j=_angle_frame(node,spec['_read_ids'],ids,parents)
        directions=[]
        for points,end in zip(rays,spec['ray_ends']):
            x,y=points[end][0]-j[0],points[end][1]-j[1];length=math.hypot(x,y)
            if length<=1e-9:
                # An endpoint junction has exactly one nonzero direction on
                # this segment; normalize endpoint identity to that ray.
                x,y=points[1-end][0]-j[0],points[1-end][1]-j[1];length=math.hypot(x,y)
            directions.append((x/length,y/length))
        size=spec['size']
        if not math.isfinite(size) or size<=0:raise ValueError('right angle needs a positive marker size')
        u,v=directions
        node.set('points',' '.join(f'{j[0]+size*x:.12g},{j[1]+size*y:.12g}' for x,y in [u,(u[0]+v[0],u[1]+v[1]),v]))
        for key in spec.get('_write_ids',[]):
            ids[key].set('cx',f'{j[0]:.12g}');ids[key].set('cy',f'{j[1]:.12g}')
    return ET.tostring(root,encoding='unicode')


def retain_boundary_identity(before, after, descriptors):
    """Merge constructor output by identity, never replace an object container."""
    old=ET.fromstring(before);root=ET.fromstring(after)
    old_ids={n.get('id'):n for n in old.iter() if n.get('id')};ids={n.get('id'):n for n in root.iter() if n.get('id')}
    for d in descriptors:
        if d.get('_coordinate_role')=='construct_members':
            old_scope=old_ids[d['target_id']];scope=ids[d['target_id']]
            before_members=list(old_scope);after_members=list(scope)
            if len(before_members)==len(after_members) and all(tag(a)==tag(b) for a,b in zip(before_members,after_members)):
                for a,b in zip(before_members,after_members):
                    for k,v in a.attrib.items():
                        if k not in {'x','y','cx','cy','r','width','height','x1','x2','y1','y2','fill'} and not k.startswith('data-math-'):
                            b.set(k,v)
            else:
                lost={n.get('id') for n in before_members if n.get('id')} - {n.get('id') for n in scope.iter()}
                if any(n.get('data-label-owner') in lost for n in old.iter()):
                    raise ValueError('collection changed a referenced member identity')
            continue
        boundary_id=d.get('_boundary_id')
        if not boundary_id:continue
        scope=ids.get(d['target_id']);original=old_ids.get(boundary_id)
        shapes=[] if scope is None else [n for n in scope if tag(n)=='polygon']
        if len(shapes)!=1 or original is None:raise ValueError('constructor lost boundary identity')
        shape=shapes[0]
        if boundary_id not in ids:
            shape.set('id',boundary_id)
            for k,v in original.attrib.items():
                if k not in {'id','points','d'} and not k.startswith('data-math-'):shape.set(k,v)
            if d.get('_coordinate_role')=='construct':
                _restore_authored_frame(original,shape,scope,d.get('construction_frame'))
        if d.get('_angle_indicators'):
            from ai.visuals.triangle_marks import complete_triangle
            from ai.visuals.geometry_handoff import shape_vertices
            points=shape_vertices(shape);view=list(map(float,root.get('viewBox').split()))
            for mark in d['_angle_indicators']:
                temporary=ET.Element(NS+'g',{'id':'indicator'});temporary.append(copy.deepcopy(shape))
                for attrs in mark.get('_glyphs',[]):temporary.append(ET.Element(NS+'path',attrs))
                complete_triangle(temporary,{'vertices':[{'x':x,'y':y} for x,y in points],
                    'construction':'from_vertices','angle_marks':[mark]},view)
                # Each indicator identifies its own corner; only equality marks
                # are compared with one another by the unchanged constructor.
                for child in list(temporary)[1:]:scope.append(child)
    return ET.tostring(root,encoding='unicode')


def _restore_authored_frame(original, boundary, scope, frame=None):
    """Map a constructor's canonical frame into its declared authored frame.

    Vertex identities and the direction of edge 0->1 determine orientation.
    A uniform similarity preserves every constructed angle/length ratio, then
    fits the authored envelope. Labels and guides are not transformed here:
    their explicit anchors consume this final boundary in the next stage.
    """
    from ai.visuals.geometry_handoff import shape_vertices
    source=shape_vertices(boundary);target=shape_vertices(original)
    def cross(a,b,c):return (b[0]-a[0])*(c[1]-a[1])-(b[1]-a[1])*(c[0]-a[0])
    flip=1 if cross(*source)*cross(*target)>0 else -1
    sx,sy=source[1][0]-source[0][0],flip*(source[1][1]-source[0][1])
    tx,ty=target[1][0]-target[0][0],target[1][1]-target[0][1]
    norm=math.hypot(sx,sy)*math.hypot(tx,ty)
    if norm<=1e-12:raise ValueError('degenerate authored construction frame')
    c,s=(sx*tx+sy*ty)/norm,(sx*ty-sy*tx)/norm
    rotated=[(c*x-s*flip*y,s*x+c*flip*y) for x,y in source]
    minx,maxx=min(x for x,y in rotated),max(x for x,y in rotated)
    miny,maxy=min(y for x,y in rotated),max(y for x,y in rotated)
    x0,x1=min(x for x,y in target),max(x for x,y in target)
    y0,y1=min(y for x,y in target),max(y for x,y in target)
    if frame is not None:
        x0,y0,w,h=map(float,frame);x1=x0+w;y1=y0+h
    if min(maxx-minx,maxy-miny,x1-x0,y1-y0)<=0:raise ValueError('empty authored construction frame')
    scale=min((x1-x0)/(maxx-minx),(y1-y0)/(maxy-miny))
    ox=(x0+x1-scale*(minx+maxx))/2;oy=(y0+y1-scale*(miny+maxy))/2
    boundary.set('points',' '.join(f'{ox+scale*x:.12g},{oy+scale*y:.12g}' for x,y in rotated))
    # A shared transform on constructor-owned markings avoids separately
    # recalculating arcs/ticks. The boundary itself stays in authored coordinates
    # so downstream arithmetic references remain in the same coordinate frame.
    marks=[n for n in scope if n is not boundary]
    if marks:
        group=ET.Element(NS+'g',{'transform':f'matrix({scale*c:.12g} {scale*s:.12g} {-scale*s*flip:.12g} {scale*c*flip:.12g} {ox:.12g} {oy:.12g})'})
        for n in marks:scope.remove(n);group.append(n)
        scope.append(group)
