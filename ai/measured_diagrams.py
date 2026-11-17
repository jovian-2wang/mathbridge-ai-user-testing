"""Render an explicitly requested, numerically grounded part of the tutor's SVG."""
from fractions import Fraction
from math import isfinite, lcm
import re
from xml.etree import ElementTree as ET

from PIL import ImageColor

KINDS = {"ratio_units", "fraction_addends", "axis_marks", "rate_segment"}
NS = "{http://www.w3.org/2000/svg}"
LITERAL = re.compile(r"(?<![\w./])[-+−]?(?:\d+\s*/\s*\d+|\d+(?:\.\d+)?|\.\d+)(?![\w/]|\.\d)")
INK = "#263E4B"


def _values(text):
    return [Fraction(m.group().replace("−", "-").replace(" ", "")) for m in LITERAL.finditer(text)]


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


def _axis_marks(group,box,items,start,end,vertical,guides):
    x,y,w,h=box
    x0=x+w*.45 if vertical else x+45
    y0=y+h-25 if vertical else y+h*.55
    dx,dy=(0,-(h-55)) if vertical else (w-90,0)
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
        if i in (0,steps):
            _text(group,xx-13 if vertical else xx,yy+5 if vertical else yy+32,
                  _number_label(v),anchor="end" if vertical else "middle")
    # Alternate label lanes when adjacent points would otherwise collide.
    last=[-float("inf")]*3
    for v,label,fill,literal in sorted(items,key=lambda item:item[0]):
        if not start <= v <= end:
            raise ValueError("point outside the requested axis")
        xx,yy=position(v)
        distance=abs(xx-x0)+abs(yy-y0)
        lane=next((k for k,pos in enumerate(last) if distance-pos>max(44,len(literal)*9)),None)
        if lane is None:raise ValueError("point labels too dense")
        last[lane]=distance
        offset=25+lane*21 if not vertical else 20+lane*53
        _element(group,"circle",cx=xx,cy=yy,r=5,fill=fill,stroke=INK,stroke_width=1)
        _text(group,xx+offset if vertical else xx,yy+4 if vertical else yy-offset,literal,
              anchor="start" if vertical else "middle",fill=fill)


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
    literals=[m.group().replace("−","-").replace(" ","") for m in LITERAL.finditer(problem)]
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
    if previous and previous[0]==kind and previous!=fingerprint:
        raise ValueError("same-problem quantities changed")
    root=ET.fromstring(svg)
    target_id=spec["target_id"]
    matches=[e for e in root.iter() if e.get("id")==target_id]
    if len(matches)!=1 or matches[0] not in list(root) or matches[0].tag!=NS+"g":
        raise ValueError("the math group must be a unique direct child of the SVG")
    group=matches[0]
    if set(group.attrib)-{"id"}:raise ValueError("the math group must be untransformed")
    vx,vy,vw,vh=map(float,root.get("viewBox","").replace(","," ").split())
    box=tuple(float(spec["box"][key]) for key in ("x","y","width","height"))
    x,y,w,h=box
    if (not all(map(isfinite,(*box,vx,vy,vw,vh))) or w<180 or h<100 or
        x<vx or y<vy or x+w>vx+vw or y+h>vy+vh):
        raise ValueError("unusable drawing region")
    group[:]=[]
    vertical=spec.get("orientation")=="vertical"
    guides=spec.get("guides") is True
    if kind in {"ratio_units","fraction_addends"}:
        _strips(group,box,items,kind,vertical,guides)
    elif kind=="axis_marks":
        _axis_marks(group,box,items,start,end,vertical,guides)
    elif kind=="rate_segment":
        _rate_segment(group,box,items[0],start,end,spec["x_label"],spec["y_label"],guides)
    else:raise ValueError("unknown measurement kind")
    group.set("data-mathbridge-measure",kind)
    ET.register_namespace("","http://www.w3.org/2000/svg")
    return ET.tostring(root,encoding="unicode"),fingerprint
