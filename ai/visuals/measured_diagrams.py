"""Render an explicitly requested, numerically grounded part of the tutor's SVG."""
from fractions import Fraction
from math import isfinite, lcm
import re
from xml.etree import ElementTree as ET

from PIL import ImageColor

KINDS = {"ratio_units", "fraction_addends", "axis_marks", "rate_segment"}
NS = "{http://www.w3.org/2000/svg}"
# Chinese prose has no word spaces. Protect numeric/ASCII identifier boundaries
# without treating adjacent Han characters as part of a numeric literal.
LITERAL = re.compile(r"(?<![A-Za-z0-9_./])[-+−]?(?:\d+\s*/\s*\d+|\d+(?:\.\d+)?|\.\d+)(?![A-Za-z0-9_/]|\.\d)")
INK = "#263E4B"


def _values(text):
    return [Fraction(''.join(m.group().split()).replace("−", "-")) for m in LITERAL.finditer(text)]


def _element(parent, tag, **attrs):
    clean = {k.replace("_", "-"): (f"{v:.6f}".rstrip("0").rstrip(".") if isinstance(v, float)
                                   else str(v)) for k, v in attrs.items()}
    return ET.SubElement(parent, NS + tag, clean)


def _text(parent, x, y, value, *, anchor="middle", size=16, fill=INK):
    node = _element(parent, "text", x=x, y=y, font_size=size, font_family="sans-serif",
                    text_anchor=anchor, fill=fill)
    node.text = value


def _paint(value):
    rgb = ImageColor.getrgb(value)
    if len(rgb) != 3 or min(rgb) > 225:
        raise ValueError("an opaque, distinguishable ink is required")
    return "#%02x%02x%02x" % rgb


def _number_label(value):
    return str(value.numerator) if value.denominator == 1 else str(value)


def _strips(group, box, items, kind, vertical, guides):
    x, y, w, h = box
    rows = []
    for value, label, fill, literal in items:
        if kind == "ratio_units":
            if value.denominator != 1 or not 0 < value <= 120:
                raise ValueError("ratio tape requires positive whole counts")
            rows.append((label, int(value), int(value), fill))
        else:
            # Preserve the denominator the student actually supplied, even for unreduced fractions.
            denominator = int(literal.split("/")[1]) if "/" in literal else value.denominator
            if not 0 <= value <= 1 or not 1 <= denominator <= 120:
                raise ValueError("fraction strip requires a drawable proper fraction")
            rows.append((literal, denominator, int(value * denominator), fill))
    if kind == "fraction_addends" and guides:
        common = lcm(*(n for _, n, _, _ in rows))
        if common <= 120:
            rows = [(name, common, shaded * (common // n), fill) for name,n,shaded,fill in rows]
    largest = max(n for _,n,_,_ in rows)
    slots = len(rows)
    length = (h - 54) if vertical else (w - 16)
    cell = length / largest
    cross = (w if vertical else h) / slots
    thick = min(46, cross * .42)
    if cell < 2.0 or thick < 8:
        raise ValueError("partitions too small for this layout")
    for i,(label,n,shaded,fill) in enumerate(rows):
        cell = length / (n if kind == "fraction_addends" else largest)
        row = _element(group, "g", data_measure_row=i)
        xx = x + (i+.5)*cross-thick/2 if vertical else x+8
        yy = y+h-17 if vertical else y+(i+.54)*cross
        if vertical:
            _text(row,xx+thick/2,y+19,label,size=15)
        else:
            _text(row,xx,yy-8,label,anchor="start",size=15)
        for j in range(n):
            _element(row,"rect",x=xx if vertical else xx+j*cell,y=yy-(j+1)*cell if vertical else yy,
                     width=thick if vertical else cell,height=cell if vertical else thick,
                     fill=fill if j<shaded else "#FFFFFF",stroke=INK,stroke_width=min(1.3,cell/4))
        if kind == "ratio_units" and guides:
            for j in range(n):
                if cell>=20:
                    cx=xx+thick/2 if vertical else xx+(j+.5)*cell
                    cy=yy-(j+.5)*cell if vertical else yy+thick/2
                    _element(row,"circle",cx=cx,cy=cy,r=min(3,thick/8),fill=INK)


class DrawingLayoutError(ValueError):
    """The numeric facts are valid, but the requested layout cannot contain them."""


class DrawingHandoffError(ValueError):
    """The SVG and its geometry ownership metadata do not agree."""


def _verify_authored_axis(root, axis, items, start, end, vertical, box):
    """Keep an already drawn axis in place, verifying its actual marks/labels.

    A line owner is a reference to existing geometry, not an empty construction
    group. Never wrap it and construct a second axis beside its original points.
    """
    x, y, w, h = box
    vx, vy, vw, vh = map(float, root.get('viewBox', '').replace(',', ' ').split())
    try:
        a, b, c, d = (float(axis.get(k)) for k in ('x1', 'y1', 'x2', 'y2'))
    except (TypeError, ValueError) as exc:
        raise DrawingHandoffError('axis owner has invalid endpoints') from exc
    if (not all(map(isfinite, (a, b, c, d))) or axis.get('transform') or
            (abs(a-c) > 1e-7 if vertical else abs(b-d) > 1e-7)):
        raise DrawingHandoffError('axis owner must have an explicit shared coordinate frame')
    if not (x <= min(a,c) <= max(a,c) <= x+w and y <= min(b,d) <= max(b,d) <= y+h):
        raise DrawingLayoutError('authored axis is outside its declared region')
    if (vertical and b < d) or (not vertical and a > c):
        a, b, c, d = c, d, a, b
    length = abs(c-a) + abs(d-b)
    if length <= 0:
        raise DrawingHandoffError('axis owner has zero extent')
    tolerance = max(1e-4, length*1e-5)
    nodes = []
    def collect(node, transformed=False):
        transformed = transformed or bool(node.get('transform'))
        if not transformed:
            nodes.append(node)
        for child in node:
            collect(child, transformed)
    collect(root)
    def marked(node, px, py):
        if node is axis:
            return False
        try:
            if node.tag == NS+'circle':
                return (float(node.get('r')) > 0 and
                        abs(float(node.get('cx'))-px) <= tolerance and
                        abs(float(node.get('cy'))-py) <= tolerance)
            if node.tag == NS+'line':
                q, r, s, t = (float(node.get(k)) for k in ('x1', 'y1', 'x2', 'y2'))
                return ((abs(r-py) <= tolerance and abs(t-py) <= tolerance and
                         min(q,s)-tolerance <= px <= max(q,s)+tolerance and abs(q-s) > tolerance)
                        if vertical else
                        (abs(q-px) <= tolerance and abs(s-px) <= tolerance and
                         min(r,t)-tolerance <= py <= max(r,t)+tolerance and abs(r-t) > tolerance))
        except (TypeError, ValueError):
            pass
        return False
    wanted = [(value, literal) for value, _, _, literal in items]
    for value in (start, end):
        if value not in {v for v, _ in wanted}:
            wanted.append((value, _number_label(value)))
    # A guide touching the expected position must not conceal a displaced dot.
    # Every explicit dot on this baseline must name one of the declared values.
    positions = [(a+float((v-start)/(end-start))*(c-a),
                  b+float((v-start)/(end-start))*(d-b)) for v, _ in wanted]
    for node in nodes:
        if node.tag != NS+'circle':
            continue
        try:
            cx, cy = float(node.get('cx')), float(node.get('cy'))
        except (TypeError, ValueError):
            continue
        on_axis = (abs(cx-a) <= tolerance and min(b,d) <= cy <= max(b,d)) if vertical else (abs(cy-b) <= tolerance and min(a,c) <= cx <= max(a,c))
        if on_axis and not any(abs(cx-px) <= tolerance and abs(cy-py) <= tolerance for px,py in positions):
            raise DrawingHandoffError('authored axis has a dot inconsistent with its declared values')
    for value, literal in wanted:
        if not start <= value <= end:
            raise ValueError('point outside the requested axis')
        ratio = float((value-start)/(end-start))
        px, py = a+ratio*(c-a), b+ratio*(d-b)
        if not any(marked(n, px, py) for n in nodes):
            raise DrawingHandoffError('authored axis is missing a declared mark at its measured position')
        # A measured label may include its unit. Match one complete numeric
        # quantity, not an arbitrary substring and not the whole prose string.
        labels = [n for n in nodes if n.tag == NS+'text'
                  and _values(''.join(n.itertext())) == [value]]
        aligned = False
        for label in labels:
            try:
                tx, ty = float(label.get('x')), float(label.get('y'))
                font = float(label.get('font-size', 16))
                width = len(''.join(label.itertext()))*font*.62
                left = tx - (width if label.get('text-anchor') == 'end' else width/2 if label.get('text-anchor') == 'middle' else 0)
                # Existing labels can sit outside the metadata's construction
                # box. Their true display boundary is the authored SVG canvas.
                if (vx <= left <= left+width <= vx+vw and vy <= ty-font <= ty+font*.25 <= vy+vh
                        and abs((ty-py) if vertical else (tx-px)) <= font):
                    aligned = True
            except (TypeError, ValueError):
                pass
        if not aligned:
            raise DrawingHandoffError('authored axis is missing an aligned label for a declared mark')


def _same_measurement(first, second):
    if not first or first[0] != second[0]:
        return False
    if first[0] == 'axis_marks':
        # Input serialization order and explicit endpoint inclusion do not
        # change a set of positions on the same interval.
        facts = lambda f: (sorted({Fraction(v) for v in f[1]} | {Fraction(f[2]), Fraction(f[3])}),
                           Fraction(f[2]), Fraction(f[3]))
        return facts(first) == facts(second)
    return first == second


def _axis_marks(group,box,items,start,end,vertical,guides,label_positions=None,authored_axis=None):
    x,y,w,h=box
    if (h <= 55 if vertical else w <= 90):
        raise DrawingLayoutError('axis endpoints have no usable separation')
    if label_positions is not None and len(label_positions) != len(items):
        raise DrawingLayoutError('label positions must correspond to every input')
    x0=x+w*.45 if vertical else x+45
    y0=y+h-25 if vertical else y+h*.55
    dx,dy=(0,-(h-55)) if vertical else (w-90,0)
    if authored_axis is not None:
        x0,y0,a,b=authored_axis
        dx,dy=a-x0,b-y0
    def position(q):
        t=float((q-start)/(end-start))
        return x0+t*dx,y0+t*dy
    a,b=position(end)
    _element(group,"line",x1=x0,y1=y0,x2=a,y2=b,stroke=INK,stroke_width=3)
    steps=lcm(*[((v-start)/(end-start)).denominator for v,_,_,_ in items])
    length=abs(dx)+abs(dy)
    steps=steps if guides and steps <= min(96,length/5) else 1
    for i in range(steps+1):
        v=start+(end-start)*Fraction(i,steps);xx,yy=position(v)
        _element(group,"line",x1=xx-5 if vertical else xx,y1=yy if vertical else yy-5,
                 x2=xx+5 if vertical else xx,y2=yy if vertical else yy+5,stroke=INK,stroke_width=1.5)
        if i in (0,steps) and v not in {item[0] for item in items}:
            _text(group,xx-13 if vertical else xx,yy+5 if vertical else yy+32,
                  _number_label(v),anchor="end" if vertical else "middle")
    # Alternate label lanes when adjacent points would otherwise collide.
    last=[-float("inf")]*3
    for index,(v,label,fill,literal) in sorted(enumerate(items),key=lambda item:item[1][0]):
        if not start <= v <= end:
            raise ValueError("point outside the requested axis")
        xx,yy=position(v)
        distance=abs(xx-x0)+abs(yy-y0)
        lane=(0 if label_positions is not None else
              next((k for k,pos in enumerate(last) if distance-pos>max(44,len(literal)*9)),None))
        if lane is None:raise ValueError("point labels too dense")
        last[lane]=distance
        offset=25+lane*21 if not vertical else 20+lane*53
        _element(group,"circle",id=group.get('id')+'_point_'+str(index),
                 cx=xx,cy=yy,r=5,fill=fill,stroke=INK,stroke_width=1)
        tx,ty= (xx+offset,yy+4) if vertical else (xx,yy-offset)
        anchor="start" if vertical else "middle"
        if label_positions is not None:
            label_spec=label_positions[index]
            tx,ty=float(label_spec['x']),float(label_spec['y'])
            anchor=label_spec['anchor']
            if not all(map(isfinite,(tx,ty))) or anchor not in {'start','middle','end'}:
                raise DrawingLayoutError('invalid label position')
            if not label_spec.get('leader'):
                # An unconnected label must align with its actual tick. Keep
                # its chosen side, font and colour; do not move the value.
                if vertical:
                    ty = yy + 4
                else:
                    tx = xx
            width=len(literal)*16*.62
            if width>w or 20>h:
                raise DrawingLayoutError('label cannot fit the reserved region')
            # Fit the authored label, retaining its chosen side/arrangement.
            # Point coordinates stay exact; leaders follow the fitted text.
            left_extent=width if anchor=='end' else width/2 if anchor=='middle' else 0
            tx=min(max(tx,x+left_extent),x+w-(width-left_extent))
            ty=min(max(ty,y+16),y+h-4)
            if label_spec.get('leader') is True:
                # End the leader at the edge of the label, never through its text.
                left=tx-(width if anchor=='end' else width/2 if anchor=='middle' else 0)
                ex=min(max(xx,left),left+width)
                ey=ty+4 if yy>ty else ty-16
                _element(group,'line',x1=xx,y1=yy,x2=ex,y2=ey,stroke=fill,stroke_width=1.5,
                         data_axis_role='label-leader')
        _text(group,tx,ty,literal,anchor=anchor,fill=fill)
    # Content-derived bounds replace the blanket 100px height cutoff. This
    # checks the actual labels/ticks in both orientations, including callouts.
    for node in group:
        tag=node.tag.rsplit('}',1)[-1]
        if tag=='text':
            tx,ty=float(node.get('x')),float(node.get('y'));size=float(node.get('font-size',16))
            width=len(node.text or '')*size*.62
            left=tx-(width if node.get('text-anchor')=='end' else width/2 if node.get('text-anchor')=='middle' else 0)
            bounds=(left,ty-size,left+width,ty+size*.25)
        elif tag=='circle':
            cx,cy,r=map(float,(node.get('cx'),node.get('cy'),node.get('r')))
            bounds=(cx-r,cy-r,cx+r,cy+r)
        elif tag=='line':
            xs=[float(node.get(k)) for k in ('x1','x2')];ys=[float(node.get(k)) for k in ('y1','y2')]
            bounds=(min(xs),min(ys),max(xs),max(ys))
        else:continue
        if bounds[0]<x or bounds[1]<y or bounds[2]>x+w or bounds[3]>y+h:
            raise DrawingLayoutError('axis marks or labels exceed the reserved region')


def _rate_segment(group,box,item,start,end,x_label,y_label,guides):
    x,y,w,h=box
    k,_,fill,_=item
    if k==0:raise ValueError("zero rate requires a separate vertical scale")
    # Include the origin on the axes, but draw only the requested domain.
    xmin,xmax=min(0,start),max(0,end)
    ymin,ymax=min(0,k*start,k*end),max(0,k*start,k*end)
    left,right,top,bottom=x+63,x+w-28,y+38,y+h-44
    def px(q):return left+float((q-xmin)/(xmax-xmin))*(right-left)
    def py(q):return bottom-float((q-ymin)/(ymax-ymin))*(bottom-top)
    def ln(x1,y1,x2,y2,stroke=INK,width=1.5):
        return _element(group,"line",x1=x1,y1=y1,x2=x2,y2=y2,stroke=stroke,stroke_width=width)
    for i in range(5):
        fraction=Fraction(i,4);vx=xmin+(xmax-xmin)*fraction;vy=ymin+(ymax-ymin)*fraction
        xx,yy=px(vx),py(vy)
        if guides:
            ln(xx,top,xx,bottom,"#CBD5DA",1)
            ln(left,yy,right,yy,"#CBD5DA",1)
        ln(xx,py(0)-4,xx,py(0)+4);ln(px(0)-4,yy,px(0)+4,yy)
        _text(group,xx,bottom+18,_number_label(vx),size=12)
        _text(group,left-9,yy+4,_number_label(vy),anchor="end",size=12)
    ln(left,py(0),right,py(0));ln(px(0),top,px(0),bottom)
    _text(group,left,top-12,y_label,anchor="start",size=15)
    _text(group,(left+right)/2,bottom+39,x_label,size=15)
    segment=ln(px(start),py(k*start),px(end),py(k*end),fill,3)
    segment.set("data-measure","rate-segment")
    for value in (start,end):
        _element(group,"circle",cx=px(value),cy=py(k*value),r=4,fill=fill)


def complete_measurement(svg,spec,problem,previous=None):
    """Keep the tutor's composition; own the contents of one declared math group."""
    kind=spec["kind"]
    inputs=spec["inputs"]
    if not isinstance(inputs,list) or not 1<=len(inputs)<=8:
        raise ValueError("unsupported number of quantities")
    literals=[''.join(m.group().split()).replace("−","-") for m in LITERAL.finditer(problem)]
    known=_values(problem)
    def source(token):
        token="".join(token.split()).replace("−","-")
        if not re.fullmatch(r"[-+]?(?:\d+/\d+|\d+(?:\.\d+)?|\.\d+)",token):
            raise ValueError("numeric literal required")
        value=Fraction(token)
        if value not in known or abs(value)>10**8:
            raise ValueError("quantity absent from the active problem")
        return value,token
    items=[]
    for item in inputs:
        v,literal=source(item["value"])
        label=(item.get("label") or literal).strip()
        if len(label)>45:raise ValueError("quantity label too long")
        if "/" in literal and literal not in literals:
            raise ValueError("fraction notation differs from the original problem")
        items.append((v,label,_paint(item["fill"]),literal))
    if kind in {"ratio_units","fraction_addends"} and len(items)<2:
        raise ValueError("a comparison needs at least two inputs")
    if kind=="rate_segment" and len(items)!=1:
        raise ValueError("one rate is required")
    if kind in {"fraction_addends", "axis_marks"}:
        given_fractions={v for v in literals if "/" in v}
        if kind == "axis_marks":
            given_fractions -= {spec["minimum"],spec["maximum"]}
        if not given_fractions.issubset({item[3] for item in items}):
            raise ValueError("a supplied fraction is missing")
    start=end=None
    if kind in {"axis_marks","rate_segment"}:
        start,_=source(spec["minimum"]);end,_=source(spec["maximum"])
        if end<=start:raise ValueError("invalid axis interval")
    fingerprint=[kind,[item[3] for item in items],str(start),str(end)]
    if previous and previous[0]==kind and not _same_measurement(previous, fingerprint):
        raise ValueError("same-problem quantities changed")
    root=ET.fromstring(svg)
    target_id=spec["target_id"]
    matches=[e for e in root.iter() if e.get("id")==target_id]
    if len(matches)!=1 or matches[0] not in list(root):
        raise DrawingHandoffError("the math owner must be a unique direct child of the SVG")
    group=matches[0]
    vx,vy,vw,vh=map(float,root.get("viewBox","").replace(","," ").split())
    box=tuple(float(spec["box"][key]) for key in ("x","y","width","height"))
    x,y,w,h=box
    minimum_ok=(w>0 and h>0) if kind=='axis_marks' else (w>=180 and h>=100)
    if (not all(map(isfinite,(*box,vx,vy,vw,vh))) or not minimum_ok or
        x<vx or y<vy or x+w>vx+vw or y+h>vy+vh):
        raise DrawingLayoutError("unusable drawing region")
    vertical=spec.get("orientation")=="vertical"
    guides=spec.get("guides") is True
    if kind == 'axis_marks' and group.tag == NS+'line':
        _verify_authored_axis(root, group, items, start, end, vertical, box)
        return svg, fingerprint
    if group.tag != NS+'g':
        raise DrawingHandoffError('construction requires a group; an existing axis may identify its line')
    if set(group.attrib)-{"id","data-mathbridge-measure"}:
        raise DrawingHandoffError("the math group must be untransformed")
    if group.get('data-mathbridge-measure',kind)!=kind:
        raise DrawingHandoffError('measurement owner kind changed')
    authored_axis=None
    extensions=[]
    if kind=='axis_marks':
        # A populated owner already has a layout. Keep its unambiguous baseline
        # instead of applying a second, inset coordinate system to its neighbors.
        candidates=[]
        for node in group:
            if node.tag!=NS+'line' or node.get('transform'):continue
            try:a,b,c,d=(float(node.get(k)) for k in ('x1','y1','x2','y2'))
            except (TypeError,ValueError):continue
            parallel=abs(a-c)<1e-7 if vertical else abs(b-d)<1e-7
            inside=x<=min(a,c)<=max(a,c)<=x+w and y<=min(b,d)<=max(b,d)<=y+h
            if parallel and inside:candidates.append((abs(a-c)+abs(b-d),(a,b,c,d)))
        candidates.sort(reverse=True)
        if candidates and candidates[0][0]>0 and (len(candidates)==1 or candidates[0][0]>candidates[1][0]*2):
            authored_axis=candidates[0][1]
            a,b,c,d=authored_axis
            if (vertical and b<d) or (not vertical and a>c):authored_axis=(c,d,a,b)
            # Cross-region connector lines are part of the surrounding scene,
            # not ticks owned by this measurement region. Keep their bindings.
            for node in group:
                if node.tag!=NS+'line':continue
                try:a,b,c,d=(float(node.get(k)) for k in ('x1','y1','x2','y2'))
                except (TypeError,ValueError):continue
                inside=lambda xx,yy:x<=xx<=x+w and y<=yy<=y+h
                if inside(a,b)!=inside(c,d):extensions.append(node)
    group[:]=[]
    if kind in {"ratio_units","fraction_addends"}:
        _strips(group,box,items,kind,vertical,guides)
    elif kind=="axis_marks":
        _axis_marks(group,box,items,start,end,vertical,guides,spec.get('label_positions'),authored_axis)
        group.extend(extensions)
    elif kind=="rate_segment":
        _rate_segment(group,box,items[0],start,end,spec["x_label"],spec["y_label"],guides)
    else:raise ValueError("unknown measurement kind")
    group.set("data-mathbridge-measure",kind)
    ET.register_namespace("","http://www.w3.org/2000/svg")
    return ET.tostring(root,encoding="unicode"),fingerprint


def verify_measurement(svg, spec, problem, previous=None):
    """Compatibility for saved descriptors, without a template renderer.

    New Tutor schemas no longer request these four construction kinds. A
    previously authored axis can still be verified in place on offline replay.
    Empty placeholders never trigger construction of a replacement scene.
    """
    kind = spec['kind']
    known = _values(problem)
    def value(token):
        number = Fraction(''.join(str(token).split()).replace('−','-'))
        if number not in known:
            raise ValueError('quantity absent from the active problem')
        return number
    items = [(value(i['value']), i.get('label',i['value']), i['fill'], i['value']) for i in spec['inputs']]
    if kind != 'axis_marks':
        raise DrawingHandoffError('legacy construction descriptor requires an authored SVG with coordinate bindings')
    start,end=value(spec['minimum']),value(spec['maximum'])
    if end<=start:raise ValueError('invalid axis interval')
    fingerprint=[kind,[i[3] for i in items],str(start),str(end)]
    if previous and previous[0]==kind and not _same_measurement(previous,fingerprint):
        raise ValueError('same-problem quantities changed')
    root=ET.fromstring(svg)
    matches=[n for n in root.iter() if n.get('id')==spec['target_id']]
    if len(matches)!=1:raise DrawingHandoffError('ambiguous authored axis owner')
    axis=matches[0]
    if axis.tag!=NS+'line':
        raise DrawingHandoffError('legacy construction is disabled; identify an authored baseline')
    box=tuple(float(spec['box'][k]) for k in ('x','y','width','height'))
    _verify_authored_axis(root,axis,items,start,end,spec.get('orientation')=='vertical',box)
    return svg,fingerprint
