import math
import pytest
from xml.etree import ElementTree as ET
from ai.visuals.fraction_geometry import repair_fraction_circle,NS,WEDGE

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
