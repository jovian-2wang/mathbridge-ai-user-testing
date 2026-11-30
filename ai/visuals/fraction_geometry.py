"""Correct declared circular fractions in-place; never select a scene or palette."""
import math
import re
from copy import deepcopy
from xml.etree import ElementTree as ET

NS = '{http://www.w3.org/2000/svg}'
NUMBER = r'([-+]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][-+]?\d+)?)'
WEDGE = re.compile(r'[\s,]*'.join(['[Mm]',NUMBER,NUMBER,'[Ll]',NUMBER,NUMBER,
                                '[Aa]',NUMBER,NUMBER,NUMBER,'([01])','([01])',NUMBER,NUMBER,'[zZ]']))
EXPLICIT_CLOSED_WEDGE = re.compile(r'[\s,]*'.join(['M',NUMBER,NUMBER,'L',NUMBER,NUMBER,
                                'A',NUMBER,NUMBER,NUMBER,'([01])','([01])',NUMBER,NUMBER,
                                'L',NUMBER,NUMBER,'[zZ]']))


def repair_fraction_circle(target, spec):
    """Use angles/coverage, not a one-path-per-shaded-part assumption.

    Only a declared pure circular subgroup is edited. Its centre, radius,
    angular origin, paint, strokes, node IDs and surrounding scene stay owned
    by the author. No figure is constructed from an empty placeholder.
    """
    work = deepcopy(target)
    n, d = spec['numerator'], spec['denominator']
    if (type(n) is not int or type(d) is not int or not 0 < n < d <= 200):
        raise ValueError('fraction needs a proper declared partition')
    cx, cy, radius = (float(spec[k]) for k in ('cx','cy','r'))
    if not all(map(math.isfinite,(cx,cy,radius))) or radius <= 0:
        raise ValueError('invalid fraction circle')
    if any(e.tag.rsplit('}',1)[-1] not in {'g','path','line','circle'} or
           any(k in e.attrib for k in ('transform','style','class','clip-path','mask','filter'))
           for e in work.iter()):
        raise ValueError('fraction group has unrelated or transformed content')
    paths = [e for e in work.iter() if e.tag == NS+'path']
    if not paths:
        raise ValueError('fraction repair needs authored sectors')
    tolerance=max(.02,radius*.003)
    sectors=[]
    for e in paths:
        path=e.get('d','').strip()
        match=WEDGE.fullmatch(path)
        if not match:
            # An explicit final line to the move point is the same closure as
            # Z. Resolve that equivalence before checking the sector relation;
            # a line to any other point is still unrelated authored geometry.
            closed=EXPLICIT_CLOSED_WEDGE.fullmatch(path)
            if closed:
                values=list(map(float,closed.groups()))
                if values[-2:]==values[:2]:
                    path=re.sub(r'L[\s,]*'+NUMBER+r'[\s,]*'+NUMBER+r'[\s,]*[zZ]$', 'Z', path)
                    match=WEDGE.fullmatch(path)
        # Relative path commands need their own coordinate resolution; do not
        # reinterpret them as absolute geometry.
        if not match or re.search('[mla]',e.get('d','')):
            raise ValueError('unsupported sector path')
        ox,oy,sx,sy,rx,ry,rotation,large,sweep,ex,ey=map(float,match.groups())
        if (max(abs(ox-cx),abs(oy-cy),abs(rx-radius),abs(ry-radius))>tolerance or
                abs(rotation)>1e-9 or any(abs(math.hypot(x-cx,y-cy)-radius)>tolerance for x,y in [(sx,sy),(ex,ey)])):
            raise ValueError('sector does not share the declared circle')
        angle=math.atan2(sy-cy,sx-cx)
        span=((math.atan2(ey-cy,ex-cx)-angle)*(1 if sweep else -1))%math.tau
        sectors.append((e,angle,span,int(sweep)))
    direction=sectors[0][3]
    if any(s[3]!=direction for s in sectors):
        raise ValueError('mixed sector directions')
    sign=1 if direction else -1
    fill=str(spec['fill']).casefold()
    painted=[s for s in sectors if s[0].get('fill','').casefold()==fill]
    if not painted:
        raise ValueError('declared fraction paint is absent')
    # The selected paint belongs to the declared sectors, never to the whole
    # behind them. A same-painted full-circle underlay would visually turn any
    # proper fraction into one whole despite correct sector angles. Remove
    # only that competing fill; preserve the authored outline and palette.
    for circle in work.iter(NS+'circle'):
        if (circle.get('fill','').casefold()==fill
                and max(abs(float(circle.get(k,'0'))-v) for k,v in [('cx',cx),('cy',cy),('r',radius)])<=tolerance):
            circle.set('fill','none')
    origin=painted[0][1]
    # A diameter and two opposite radii express the same partition relation.
    # Resolve that relation before painting: the displayed partition can be a
    # refinement of the fraction's denominator (e.g. two quarters show 1/2).
    # Preserve a complete, uniform authored refinement, independent of subject.
    lines=[]
    for e in list(work.iter(NS+'line')):
        x1,y1,x2,y2=(float(e.get(k)) for k in ('x1','y1','x2','y2'))
        first=math.hypot(x1-cx,y1-cy);second=math.hypot(x2-cx,y2-cy)
        if first<=tolerance and abs(second-radius)<=tolerance:
            lines.append((e,math.atan2(y2-cy,x2-cx)))
        elif second<=tolerance and abs(first-radius)<=tolerance:
            lines.append((e,math.atan2(y1-cy,x1-cx)))
        elif (abs(first-radius)<=tolerance and abs(second-radius)<=tolerance
              and math.hypot(x1+x2-2*cx,y1+y2-2*cy)<=tolerance):
            other=deepcopy(e);other.attrib.pop('id',None)
            parent=next(p for p in work.iter() if e in list(p))
            parent.insert(list(parent).index(e)+1,other)
            lines.extend([(e,math.atan2(y1-cy,x1-cx)),(other,math.atan2(y2-cy,x2-cx))])
        else:raise ValueError('fraction owner contains a non-radial guide')
    angles=sorted({round(((a-origin)*sign)%math.tau,7) for _,a in lines})
    partition=d
    if len(angles)>1:
        gaps=[(angles[(i+1)%len(angles)]-a)%math.tau for i,a in enumerate(angles)]
        if all(abs(g-math.tau/len(angles))<=tolerance/radius for g in gaps):
            partition=math.lcm(d,len(angles))
    if partition>200:raise ValueError('fraction refinement exceeds the supported partition')
    step=math.tau/d
    planned=[]
    if len(sectors)==d:
        if len(painted)!=n:
            raise ValueError('sector colours contradict the declared numerator')
        ordered=sorted(sectors,key=lambda s:((s[1]-origin)*sign)%math.tau)
        for i,s in enumerate(ordered):planned.append((s[0],origin+sign*i*step,step))
    elif len(painted)==1 and len(sectors)<=2:
        planned.append((painted[0][0],origin,n*step))
        for s in sectors:
            if s is not painted[0]:planned.append((s[0],origin+sign*n*step,(d-n)*step))
    elif len(painted)==len(sectors)==n:
        slots=[]
        for s in painted:
            slot=round(((s[1]-origin)*sign)%math.tau/step)%d
            if slot in slots:raise ValueError('ambiguous painted sector positions')
            slots.append(slot);planned.append((s[0],origin+sign*slot*step,step))
    else:
        raise ValueError('ambiguous sector coverage')
    def set_value(e,key,value):
        e.set(key,value)
        if e.get('data-math-'+key) is not None:e.set('data-math-'+key,value)
    for e,a,span in planned:
        b=a+sign*span
        sx,sy=cx+radius*math.cos(a),cy+radius*math.sin(a)
        ex,ey=cx+radius*math.cos(b),cy+radius*math.sin(b)
        set_value(e,'d',f'M {cx:g} {cy:g} L {sx:.9g} {sy:.9g} A {radius:g} {radius:g} 0 {int(span>math.pi+1e-9)} {direction} {ex:.9g} {ey:.9g} Z')
    # Keep stroke ownership/styles while realizing the shared angular lattice.
    # No authored chord, rim or contextual contour is silently reclassified.
    step=math.tau/partition
    if lines:
        if len(lines)>partition:raise ValueError('extra radial lines have unclear ownership')
        ordered=sorted(lines,key=lambda s:((s[1]-origin)*sign)%math.tau)
        # Boundary strokes encoded by full sector paths already cover the grid.
        count=partition if len(sectors)!=partition else len(ordered)
        while len(ordered)<count:
            e=deepcopy(ordered[0][0]);e.attrib.pop('id',None);work.append(e);ordered.append((e,origin))
        for i,(e,_) in enumerate(ordered):
            a=origin+sign*i*step
            set_value(e,'x1',f'{cx:g}')
            set_value(e,'y1',f'{cy:g}')
            set_value(e,'x2',f'{cx+radius*math.cos(a):.9g}')
            set_value(e,'y2',f'{cy+radius*math.sin(a):.9g}')
    elif len(sectors)!=d:
        # A combined sector needs visible equal boundaries. Copy its actual
        # stroke instead of assigning a new palette or layout.
        donor=painted[0][0]
        if donor.get('stroke','none')=='none':raise ValueError('missing partition stroke')
        for i in range(d):
            a=origin+sign*i*step
            attrs={k:v for k,v in donor.attrib.items() if k.startswith('stroke')}
            ET.SubElement(work,NS+'line',dict(attrs,x1=f'{cx:g}',y1=f'{cy:g}',x2=f'{cx+radius*math.cos(a):.9g}',y2=f'{cy+radius*math.sin(a):.9g}'))
    changed=ET.tostring(work)!=ET.tostring(target)
    if changed:target[:]=list(work)
    return changed
