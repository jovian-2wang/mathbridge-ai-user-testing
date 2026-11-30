import math
import pytest
from xml.etree import ElementTree as ET
from ai.visuals.fraction_geometry import repair_fraction_circle,NS,WEDGE

@pytest.mark.parametrize('n,d',[(1,4),(3,4),(2,5)])
def test_explicit_center_closure_has_the_same_sector_ownership(n,d):
    source='<g xmlns="http://www.w3.org/2000/svg"><path d="M13 27 L13 7 A20 20 0 0 1 13 47{close} Z" fill="gold" stroke="brown"/></g>'
    spec=dict(numerator=n,denominator=d,cx=13,cy=27,r=20,fill='gold')
    implicit=ET.fromstring(source.format(close=''))
    explicit=ET.fromstring(source.format(close=' L13 27'))
    repair_fraction_circle(implicit,spec);repair_fraction_circle(explicit,spec)
    assert ET.tostring(explicit)==ET.tostring(implicit)
    bad=ET.fromstring(source.format(close=' L14 27'));before=ET.tostring(bad)
    with pytest.raises(ValueError,match='unsupported sector'):
        repair_fraction_circle(bad,spec)
    assert ET.tostring(bad)==before

@pytest.mark.parametrize('n,d',[(1,3),(2,3),(2,7),(5,7),(7,11),(11,13)])
@pytest.mark.parametrize('direction',[0,1])
def test_combined_arc_uses_actual_fraction_and_preserves_scene(n,d,direction):
    g=ET.fromstring(f'<g xmlns="http://www.w3.org/2000/svg" id="portion"><circle cx="180" cy="170" r="82" fill="white" stroke="navy"/><path id="fill" d="M 180 170 L 180 88 A 82 82 0 0 {direction} 180 252 Z" fill="#f59e0b" stroke="navy" stroke-width="3"/></g>')
    spec=dict(numerator=n,denominator=d,cx=180,cy=170,r=82,fill='#f59e0b')
    repair_fraction_circle(g,spec)
    path=g.find(NS+'path'); values=list(map(float,WEDGE.fullmatch(path.get('d')).groups()))
    _,_,sx,sy,rx,ry,rot,large,sweep,ex,ey=values
    span=((math.atan2(ey-170,ex-180)-math.atan2(sy-170,sx-180))*(1 if direction else -1))%math.tau
    assert span/math.tau==pytest.approx(n/d,abs=1e-8)
    assert int(large)==int(n/d>.5)
    assert path.get('fill')=='#f59e0b' and path.get('stroke')=='navy' and path.get('id')=='fill'
    assert len(g.findall(NS+'line'))==d
    before=ET.tostring(g);repair_fraction_circle(g,spec);assert ET.tostring(g)==before


def test_unowned_content_is_never_erased_on_a_failed_repair():
    g=ET.fromstring('<g xmlns="http://www.w3.org/2000/svg"><text>Keep me</text></g>')
    before=ET.tostring(g)
    with pytest.raises(ValueError):repair_fraction_circle(g,dict(numerator=2,denominator=3,cx=20,cy=20,r=10,fill='red'))
    assert ET.tostring(g)==before


@pytest.mark.parametrize('n,d',[(1,2),(3,4),(2,5)])
def test_selected_paint_cannot_cover_the_unselected_whole(n,d):
    g=ET.fromstring('''<g xmlns="http://www.w3.org/2000/svg">
      <circle id="whole" cx="0" cy="0" r="40" fill="#F6B44B" stroke="brown"/>
      <circle id="rim" cx="0" cy="0" r="45" fill="none" stroke="brown"/>
      <path id="part" d="M0 0 L0 -40 A40 40 0 0 1 0 40 Z" fill="#F6B44B" stroke="brown"/>
    </g>''')
    spec=dict(numerator=n,denominator=d,cx=0,cy=0,r=40,fill='#f6b44b')
    repair_fraction_circle(g,spec)
    assert g.find('.//*[@id="whole"]').get('fill')=='none'
    assert g.find('.//*[@id="whole"]').get('stroke')=='brown'
    assert g.find('.//*[@id="part"]').get('fill')=='#F6B44B'
    before=ET.tostring(g);repair_fraction_circle(g,spec);assert ET.tostring(g)==before


@pytest.mark.parametrize('n,d',[(1,2),(1,4),(3,4),(1,3)])
def test_diameter_partition_is_a_refinement_not_an_invalid_chord(n,d):
    g=ET.fromstring('''<g xmlns="http://www.w3.org/2000/svg">
      <path id="portion" d="M170 190 L170 112 A78 78 0 0 0 170 268 Z" fill="gold" stroke="brown"/>
      <line id="vertical" x1="170" y1="112" x2="170" y2="268" stroke="brown"/>
      <line id="horizontal" x1="92" y1="190" x2="248" y2="190" stroke="brown"/>
    </g>''')
    spec=dict(numerator=n,denominator=d,cx=170,cy=190,r=78,fill='gold')
    repair_fraction_circle(g,spec)
    guides=g.findall(NS+'line')
    assert len(guides)==math.lcm(4,d)
    assert {e.get('id') for e in guides}>={'horizontal','vertical'}
    angles=[]
    for line in guides:
        assert (float(line.get('x1')),float(line.get('y1')))==(170,190)
        x,y=float(line.get('x2'))-170,float(line.get('y2'))-190
        assert math.hypot(x,y)==pytest.approx(78,abs=1e-5)
        angles.append(math.atan2(y,x)%math.tau)
    angles.sort()
    assert all((angles[(i+1)%len(angles)]-a)%math.tau==pytest.approx(math.tau/len(angles),abs=1e-6) for i,a in enumerate(angles))
    vals=list(map(float,WEDGE.fullmatch(g.find(NS+'path').get('d')).groups()))
    _,_,sx,sy,_,_,_,_,sweep,ex,ey=vals
    span=((math.atan2(ey-190,ex-170)-math.atan2(sy-190,sx-170))*(1 if sweep else -1))%math.tau
    assert span/math.tau==pytest.approx(n/d,abs=1e-8)
    before=ET.tostring(g);repair_fraction_circle(g,spec);assert ET.tostring(g)==before


def test_off_center_chord_is_not_reinterpreted_as_a_partition():
    g=ET.fromstring('''<g xmlns="http://www.w3.org/2000/svg">
      <path d="M0 0 L0 -10 A10 10 0 0 1 0 10 Z" fill="red" stroke="black"/>
      <line x1="-8" y1="6" x2="8" y2="6"/>
    </g>''')
    before=ET.tostring(g)
    with pytest.raises(ValueError,match='non-radial'):
        repair_fraction_circle(g,dict(numerator=1,denominator=2,cx=0,cy=0,r=10,fill='red'))
    assert ET.tostring(g)==before
