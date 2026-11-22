"""Complete one explicitly owned triangle; marks follow its actual vertices."""
import math
import re
from xml.etree import ElementTree as ET

NS = '{http://www.w3.org/2000/svg}'


def complete_triangle(group, spec, viewbox):
    if set(group.attrib) != {'id'} or (group.text or '').strip():
        raise ValueError('triangle requires a dedicated group')
    if len(group):
        # The model sometimes copies a previously completed illustrative group
        # while supplying its local owner again. Replace only that pure shape
        # and its marks, never labels, dimensions, or measured source figures.
        allowed = {NS + tag for tag in ('polygon', 'path', 'line', 'polyline')}
        if (spec.get('construction') not in ('equilateral', 'isosceles', 'right', 'angles')
                or sum(child.tag == NS+'polygon' for child in group) != 1
                or any(child.tag not in allowed or len(child)
                       or (child.text or '').strip() or (child.tail or '').strip()
                       or any(key in child.attrib for key in ('id', 'transform', 'data-measurement'))
                       for child in group)):
            raise ValueError('triangle owner contains unsupported or measured content')

    def number(value):
        if isinstance(value, bool):
            raise ValueError('boolean coordinate')
        value = float(value)
        if not math.isfinite(value):
            raise ValueError('nonfinite coordinate')
        return value

    def index(value):
        if isinstance(value, bool) or value not in (0, 1, 2):
            raise ValueError('invalid triangle index')
        return int(value)

    pts = [(number(p['x']), number(p['y'])) for p in spec['vertices']]
    if len(pts) != 3:
        raise ValueError('three vertices required')
    construction = spec.get('construction') or 'from_vertices'
    if construction != 'from_vertices':
        # Explicit schematic construction only; never guess a shape from text
        # or silently adjust vertices of a supplied measured figure.
        x0,x1=min(x for x,y in pts),max(x for x,y in pts)
        y0,y1=min(y for x,y in pts),max(y for x,y in pts)
        width,height=x1-x0,y1-y0
        if construction == 'equilateral':
            side=min(width,height*2/math.sqrt(3)); height=side*math.sqrt(3)/2
            cx=(x0+x1)/2
            pts=[(cx,y0),(cx-side/2,y0+height),(cx+side/2,y0+height)]
        elif construction == 'isosceles':
            pts=[((x0+x1)/2,y0),(x0,y1),(x1,y1)]
        elif construction == 'right':
            corners=spec.get('right_vertices') or []
            if len(corners)!=1:
                raise ValueError('right construction requires one chosen corner')
            i=index(corners[0]); pts=[None,None,None]
            pts[i]=(x0,y1); pts[(i+1)%3]=(x0,y0); pts[(i+2)%3]=(x1,y1)
        elif construction == 'angles':
            degrees=[number(a) for a in spec.get('angle_degrees') or []]
            if len(degrees)!=3 or min(degrees)<10 or abs(sum(degrees)-180)>1e-6:
                raise ValueError('three readable angles summing to 180 required')
            a,b,c=map(math.radians,degrees)
            side=math.sin(c)/math.sin(a)
            raw=[(side*math.cos(b),-side*math.sin(b)),(0,0),(1,0)]
            minx,maxx=min(x for x,y in raw),max(x for x,y in raw)
            miny,maxy=min(y for x,y in raw),max(y for x,y in raw)
            scale=min(width/(maxx-minx),height/(maxy-miny))
            left=(x0+x1-scale*(maxx-minx))/2
            pts=[(left+(x-minx)*scale,y0+(y-miny)*scale) for x,y in raw]
        else:
            raise ValueError('unsupported schematic construction')
    vx, vy, vw, vh = viewbox
    if any(not (vx + 16 <= x <= vx + vw - 16 and vy + 16 <= y <= vy + vh - 16) for x, y in pts):
        raise ValueError('triangle outside safe canvas')
    lengths = [math.dist(pts[i], pts[(i + 1) % 3]) for i in range(3)]
    area2 = abs((pts[1][0]-pts[0][0])*(pts[2][1]-pts[0][1]) -
                (pts[1][1]-pts[0][1])*(pts[2][0]-pts[0][0]))
    if min(lengths) < 40 or area2 < 400:
        raise ValueError('degenerate or unreadably small triangle')

    legs, angles = [], []
    for i, v in enumerate(pts):
        a, b = pts[(i + 1) % 3], pts[(i + 2) % 3]
        u = ((a[0]-v[0])/math.dist(a,v), (a[1]-v[1])/math.dist(a,v))
        w = ((b[0]-v[0])/math.dist(b,v), (b[1]-v[1])/math.dist(b,v))
        legs.append((u, w))
        angles.append(math.degrees(math.acos(max(-1, min(1, u[0]*w[0]+u[1]*w[1])))))

    angle_marks = spec.get('angle_marks') or []
    side_marks = spec.get('side_marks') or []
    right = [index(i) for i in spec.get('right_vertices') or []]
    for marks, key, values, tolerance in ((angle_marks,'vertex',angles,1.5),
                                         (side_marks,'side',lengths,max(lengths)*.01)):
        seen, equal = set(), {}
        for mark in marks:
            i = index(mark[key]); count = mark['count']
            if i in seen or isinstance(count, bool) or count not in (1,2,3):
                raise ValueError('invalid or duplicate equality marks')
            seen.add(i)
            equal.setdefault(count, []).append(values[i])
        if any(max(v)-min(v) > tolerance for v in equal.values()):
            raise ValueError('equal marks contradict triangle geometry')
        for i, first in enumerate(marks):
            for second in marks[i+1:]:
                if (first['count'] != second['count'] and
                        abs(values[index(first[key])]-values[index(second[key])]) <= tolerance):
                    raise ValueError('distinct marks contradict equal geometry')
    if any(abs(angles[i]-90) > 1 for i in right):
        raise ValueError('right-angle mark contradicts triangle geometry')
    if len(set(right)) != len(right) or set(right) & {index(m['vertex']) for m in angle_marks}:
        raise ValueError('duplicate angle marks')
    fill = str(spec.get('fill') or '#DBEAFE')
    if not re.fullmatch(r'#[0-9a-fA-F]{6}', fill):
        raise ValueError('invalid triangle fill')

    # Build atomically: invalid metadata never partly edits the supplied group.
    children = []
    def el(tag, **attrs):
        node = ET.Element(NS+tag, {k.replace('_','-'): str(v) for k,v in attrs.items()})
        children.append(node)
        return node
    el('polygon', points=' '.join(f'{x:g},{y:g}' for x,y in pts), fill=fill,
       stroke='#263E4B', stroke_width=2.5)
    for mark in angle_marks:
        i=index(mark['vertex']); v=pts[i]; u,w=legs[i]
        radius=min(number(mark['radius']),min(lengths[i],lengths[(i-1)%3])*.18)
        if radius < 7:
            raise ValueError('angle radius too small')
        for j in range(mark['count']):
            r=radius+j*4
            a=(v[0]+r*u[0],v[1]+r*u[1]); b=(v[0]+r*w[0],v[1]+r*w[1])
            el('path', d=f'M {a[0]:g} {a[1]:g} A {r:g} {r:g} 0 0 {int(u[0]*w[1]-u[1]*w[0]>0)} {b[0]:g} {b[1]:g}',
               fill='none', stroke='#2563EB', stroke_width=2)
    for i in right:
        v=pts[i]; u,w=legs[i]; r=min(14,min(lengths[i],lengths[(i-1)%3])*.14)
        points=[(v[0]+r*u[0],v[1]+r*u[1]),
                (v[0]+r*(u[0]+w[0]),v[1]+r*(u[1]+w[1])),
                (v[0]+r*w[0],v[1]+r*w[1])]
        el('polyline',points=' '.join(f'{x:g},{y:g}' for x,y in points),
           fill='none',stroke='#DC2626',stroke_width=2)
    for mark in side_marks:
        i=index(mark['side']); a,b=pts[i],pts[(i+1)%3]; length=lengths[i]
        u=((b[0]-a[0])/length,(b[1]-a[1])/length); n=(-u[1],u[0])
        for j in range(mark['count']):
            shift=(j-(mark['count']-1)/2)*6
            mid=((a[0]+b[0])/2+shift*u[0],(a[1]+b[1])/2+shift*u[1])
            el('line',x1=mid[0]-5*n[0],y1=mid[1]-5*n[1],
               x2=mid[0]+5*n[0],y2=mid[1]+5*n[1],stroke='#15803D',stroke_width=2.5)
    group[:] = children
