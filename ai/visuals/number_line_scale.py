"""Complete an authored numeric axis using one affine value-to-position map.

This is local SVG arithmetic, not a new renderer or an LLM repair call. Numeric
labels must have unique, crossing ticks on an isolated straight axis. Unrelated
graphics and ambiguous/transformed coordinates are left alone.
"""
import copy
import math
import re
from fractions import Fraction
from functools import reduce
from xml.etree import ElementTree as ET


def _value(text):
    text = text.strip().replace('−', '-').replace('–', '-')
    if not re.fullmatch(r'[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?:/\d+)?', text):
        raise ValueError('not a numeric label')
    return Fraction(text)


def _path(node):
    raw = node.get('d', '')
    tokens = re.findall(r'[MLQC]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?', raw)
    if re.sub(r'[MLQC]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?|[\s,]', '', raw):
        raise ValueError('unsupported guide')
    groups = []
    i = 0
    while i < len(tokens):
        cmd = tokens[i]; count = {'M': 2, 'L': 2, 'Q': 4, 'C': 6}[cmd]
        coords = list(map(float, tokens[i+1:i+1+count]))
        if len(coords) != count: raise ValueError('incomplete guide')
        groups.append((cmd, coords)); i += count+1
    if len(groups) < 2 or groups[0][0] != 'M': raise ValueError('not an open guide')
    return groups


def complete_number_line_scales(svg):
    """Return SVG and repair records; an already correct SVG stays byte-identical."""
    try:
        root = ET.fromstring(svg)
    except ET.ParseError:
        return svg, []
    parents = {child: parent for parent in root.iter() for child in parent}
    def tag(n): return n.tag.rsplit('}', 1)[-1]
    def plain(n):
        while n is not None:
            if any(n.get(k) for k in ('transform', 'class', 'style')): return False
            n = parents.get(n)
        return True
    def num(n, key):
        v = float(n.get(key, 'nan'))
        if not math.isfinite(v): raise ValueError('nonfinite coordinate')
        return v
    def close(a, b): return math.isclose(a, b, abs_tol=1e-5)
    def coords(n): return [num(n, k) for k in ('x1', 'y1', 'x2', 'y2')]
    nodes = [n for n in root.iter() if plain(n)]
    lines = []
    for n in nodes:
        if tag(n) != 'line': continue
        try: lines.append((n, coords(n)))
        except ValueError: pass
    labels = []
    for n in nodes:
        if tag(n) != 'text' or len(n): continue
        try: labels.append((n, _value(n.text or ''), num(n,'x'), num(n,'y')))
        except (ValueError, ZeroDivisionError): pass
    frames = []
    for axis, c in lines:
        # Either orientation uses the same along-axis coordinate machinery.
        orientation = 0 if close(c[1],c[3]) else 1 if close(c[0],c[2]) else None
        if orientation is None: continue
        a,b = c[orientation],c[orientation+2]; cross = c[1-orientation]
        if abs(b-a) < 1: continue
        matches = []; crossing_ticks = []
        for tick, t in lines:
            if tick is axis or not close(t[orientation],t[orientation+2]): continue
            pos=t[orientation]
            if not min(a,b) <= pos <= max(a,b): continue
            if not min(t[1-orientation],t[3-orientation]) < cross < max(t[1-orientation],t[3-orientation]): continue
            crossing_ticks.append(tick)
            nearby = []
            tick_size=abs(t[1-orientation]-t[3-orientation])
            for label,value,x,y in labels:
                along,perp=(x,y) if orientation==0 else (y,x)
                if close(along,pos) and 0 < abs(perp-cross) <= max(24,tick_size*3):
                    nearby.append((label,value,perp))
            if len(nearby)==1:
                label,value,perp=nearby[0];matches.append((pos,value,tick,label,perp))
        matches.sort(key=lambda r:r[0])
        if len(matches)<3 or len({m[0] for m in matches})!=len(matches): continue
        # A blank tick can be a deliberately withheld answer. Never fill that
        # label or reinterpret its value from neighboring text.
        if len(crossing_ticks)!=len(matches): continue
        if any(not close(m[4],matches[0][4]) for m in matches): continue
        gaps=[matches[i+1][1]-matches[i][1] for i in range(len(matches)-1)]
        if not (all(g>0 for g in gaps) or all(g<0 for g in gaps)): continue
        # A coordinate-plane axis has another long axis crossing its interior.
        if any(n is not axis and close(t[orientation],t[orientation+2])
               and min(a,b)<t[orientation]<max(a,b)
               and min(t[1-orientation],t[3-orientation])<=cross<=max(t[1-orientation],t[3-orientation])
               and abs(t[1-orientation]-t[3-orientation])>abs(b-a)*.4 for n,t in lines): continue
        frames.append((axis,orientation,matches))
    records=[];claimed=set()
    for axis,dim,matches in frames:
        if any(m[2] in claimed for m in matches): continue
        claimed.update(m[2] for m in matches)
        first,last=matches[0],matches[-1]
        slope=(last[0]-first[0])/float(last[1]-first[1])
        project=lambda value:first[0]+float(value-first[1])*slope
        denominators=[m[1].denominator for m in matches]
        denominator=reduce(math.lcm,denominators)
        steps=[abs(int((matches[i+1][1]-matches[i][1])*denominator)) for i in range(len(matches)-1)]
        step=Fraction(reduce(math.gcd,steps),denominator)
        intervals=abs((last[1]-first[1])/step)
        if intervals.denominator!=1 or intervals>100: continue
        direction=1 if last[1]>first[1] else -1
        values=[first[1]+direction*step*i for i in range(int(intervals)+1)]
        existing={m[1] for m in matches};missing=[v for v in values if v not in existing]
        if not missing and all(close(m[0],project(m[1])) for m in matches): continue
        mapping={m[0]:project(m[1]) for m in matches}
        def mapped(pos):
            hits=[new for old,new in mapping.items() if close(pos,old)]
            return hits[0] if len(hits)==1 else None
        along='x' if dim==0 else 'y'; perp='y' if dim==0 else 'x'
        baseline=num(axis,perp+'1'); edits=[];endpoint_moves=[]
        for pos,value,tick,label,_ in matches:
            new=project(value)
            edits.extend([(tick,along+'1',new),(tick,along+'2',new),(label,along,new)])
        for node in nodes:
            if tag(node)=='circle':
                try:
                    old=num(node,'c'+along);cross=num(node,'c'+perp);new=mapped(old)
                    if new is not None and close(cross,baseline): edits.append((node,'c'+along,new))
                except ValueError: pass
            elif tag(node) in ('path','line') and node is not axis and node not in claimed:
                try:
                    if tag(node)=='path':
                        groups=_path(node);p=groups[0][1][:2];q=groups[-1][1][-2:]
                    else:
                        xy=coords(node);p,q=xy[:2],xy[2:]
                    start,end=p[dim],q[dim];new_start,new_end=mapped(start),mapped(end)
                    if new_start is None or new_end is None or close(start,end): continue
                    # Only a parallel guide spanning two valued ticks is owned.
                    if not close(p[1-dim],q[1-dim]) or abs(p[1-dim]-baseline)>abs(last[0]-first[0])*.25: continue
                    remap=lambda old:new_start+(old-start)*(new_end-new_start)/(end-start)
                    if tag(node)=='path':
                        parts=[]
                        for command,xy in groups:
                            for i in range(dim,len(xy),2): xy[i]=remap(xy[i])
                            parts.append(command+' '+' '.join(f'{v:.12g}' for v in xy))
                        edits.append((node,'d',' '.join(parts)))
                    else: edits.extend([(node,along+'1',new_start),(node,along+'2',new_end)])
                    endpoint_moves.extend([(p,new_start-start),(q,new_end-end)])
                except (ValueError,KeyError): pass
        # Keep separately authored triangular arrowheads attached to their tip.
        for node in nodes:
            if tag(node)!='polygon': continue
            try:
                points=[list(map(float,p.split(','))) for p in node.get('points','').split()]
                if len(points)!=3 or any(len(p)!=2 for p in points): continue
                shifts=[delta for endpoint,delta in endpoint_moves if any(all(close(p[i],endpoint[i]) for i in (0,1)) for p in points)]
                if len(shifts)==1:
                    for p in points:p[dim]+=shifts[0]
                    edits.append((node,'points',' '.join(','.join(f'{v:.12g}' for v in p) for p in points)))
            except ValueError: pass
        for node,attr,value in edits:node.set(attr,value if isinstance(value,str) else f'{value:.12g}')
        # Copy the nearest ordinary tick style, retaining all authored colors.
        template=min(matches,key=lambda m:abs(num(m[2],perp+'2')-num(m[2],perp+'1')))
        for value in missing:
            tick=copy.deepcopy(template[2]);label=copy.deepcopy(template[3])
            for n in (tick,label):
                for attr in list(n.attrib):
                    if attr=='id' or attr.startswith('data-'):del n.attrib[attr]
            tick.set(along+'1',f'{project(value):.12g}');tick.set(along+'2',f'{project(value):.12g}')
            label.set(along,f'{project(value):.12g}')
            label.text=str(value.numerator) if value.denominator==1 else f'{float(value):.12g}'
            if value<0 and any('−' in (m[3].text or '') for m in matches):label.text=label.text.replace('-','−')
            parents[template[2]].append(tick);parents[template[3]].append(label)
        records.append({'kind':'number_line_scale','status':'applied','ticks':len(values),
                        'added_values':[str(v) for v in missing], 'reason':'one_affine_scale_for_ticks_points_and_guides'})
    if not records:return svg,[]
    ET.register_namespace('','http://www.w3.org/2000/svg')
    return ET.tostring(root,encoding='unicode'),records
