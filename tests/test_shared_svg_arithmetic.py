import math
import unittest
from xml.etree import ElementTree as ET
from ai.visuals.svg_arithmetic import calculate
from ai.visuals.svg_arithmetic import apply_arithmetic

class ArithmeticTests(unittest.TestCase):
    def test_coordinate_references_resolve_forward_bindings_and_keep_paint(self):
        for ax,ay,bx,by in [(35,240,185,71),(-41,17,83,-93),(211,69,43,220)]:
            svg=f'<svg><path d="M0 0" data-math-d="M {{first.cx}} {{first.cy}} L {{last.cx}} {{first.cy}} L {{last.cx}} {{last.cy}}" stroke="#ba5a32" fill="none"/><circle id="first" cx="0" cy="{ay}" data-math-cx="{ax}"/><circle id="last" cx="{bx}" cy="{by}"/></svg>'
            out,diagnostics=apply_arithmetic(svg);root=ET.fromstring(out)
            self.assertEqual(root[0].get('d'),f'M {ax} {ay} L {bx} {ay} L {bx} {by}')
            self.assertEqual(root[0].get('stroke'),'#ba5a32')
            self.assertEqual(diagnostics[0]['status'],'applied')

    def test_coordinate_cycles_and_non_geometric_lookups_are_atomic(self):
        for expr in ('p.cx', 'p.fill', 'missing.cy', 'p.__class__'):
            svg=f'<svg><circle id="p" cx="7" data-math-cx="{expr}" fill="#123456"/></svg>'
            out,diagnostics=apply_arithmetic(svg)
            self.assertEqual(out,svg)
            self.assertEqual(diagnostics[0]['status'],'skipped')

    def test_bounds_depend_on_last_actual_object_not_estimated_canvas(self):
        svg='<svg><rect id="frame" height="90" data-math-height="last.y+last.height+12"/><rect id="last" x="31" y="201" width="90" height="56"/></svg>'
        out,_=apply_arithmetic(svg)
        self.assertEqual(ET.fromstring(out)[0].get('height'),'269')

    def test_arbitrary_affine_scales_share_point_tick_and_label(self):
        for lo,hi,value in [(-7,13,4),(0,3,1),(0,1,5/7),(-4,2,-3)]:
            svg=f'''<svg data-math-vars="left=83;right=619;lo={lo};hi={hi};value={value};position=left+(value-lo)/(hi-lo)*(right-left)"><line x1="99" data-math-x1="position"/><circle cx="98" data-math-cx="position" fill="#12ab34"/><text x="97" data-math-x="position+8">value</text></svg>'''
            out,diagnostics=apply_arithmetic(svg);root=ET.fromstring(out)
            expected=83+(value-lo)/(hi-lo)*536
            self.assertAlmostEqual(float(root[0].get('x1')),expected,places=8)
            self.assertAlmostEqual(float(root[1].get('cx')),expected,places=8)
            self.assertAlmostEqual(float(root[2].get('x')),expected+8,places=8)
            self.assertEqual(root[1].get('fill'),'#12ab34')
            self.assertEqual(diagnostics[0]['status'],'applied')

    def test_unsafe_or_invalid_expressions_are_atomic(self):
        for invalid in ["__import__('os')",'a.b','2**99','[1][0]','1/0','sqrt(-1)','1e99']:
            svg=f'<svg><circle cx="1" data-math-cx="2+3"/><circle cx="2" data-math-cx="{invalid}"/></svg>'
            out,d=apply_arithmetic(svg)
            self.assertEqual(out,svg);self.assertEqual(d[0]['status'],'skipped')

    def test_path_arithmetic_closes_seventh_exactly(self):
        svg='<svg data-math-vars="cx=90;cy=130;r=67;d=7;a=pi/6"><path d="M 0 0" data-math-d="M {cx} {cy} L {cx+r*cos(a)} {cy+r*sin(a)} A {r} {r} 0 0 1 {cx+r*cos(a+tau/d)} {cy+r*sin(a+tau/d)} Z" fill="#ccc"/></svg>'
        out,d=apply_arithmetic(svg)
        self.assertNotIn('{',ET.fromstring(out)[0].get('d'))
        self.assertEqual(d[0]['status'],'applied')

    def test_long_arithmetic_metadata_keeps_existing_root_attributes(self):
        from ai.visuals.visual_planner import _clean_svg
        raw = '<svg data-math-vars="' + ';'.join(f'n{i}={i}' for i in range(45)) + '" xmlns="http://www.w3.org/2000/svg" viewBox="0 0 820 460" width="820" height="460"><line x1="0" y1="0" x2="1" y2="1"/></svg>'
        root = ET.fromstring(_clean_svg(raw))
        self.assertEqual(root.get('viewBox'), '0 0 820 460')
        self.assertEqual(root.get('width'), '820')
        self.assertEqual(root.get('height'), '460')

    def test_cleanup_preserves_constraints_and_removes_event_attributes(self):
        from ai.visuals.visual_planner import _clean_svg
        raw = '<svg data-math-constraints="[]" onload="alert(1)"><line x1="0" y1="0" x2="1" y2="1" onclick="alert(2)"/></svg>'
        root = ET.fromstring(_clean_svg(raw))
        self.assertEqual(root.get('data-math-constraints'), '[]')
        self.assertNotIn('onload', root.attrib)
        self.assertNotIn('onclick', root[0].attrib)


def test_shared_line_coordinate_updates_real_endpoints_without_repainting():
    from ai.visuals.svg_arithmetic import apply_arithmetic
    from xml.etree import ElementTree as ET
    svg='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 500 300" data-math-vars="top=78;part=78/3"><line x1="220" x2="500" y1="90" y2="90" stroke="#777777" data-math-y="top+part"/></svg>'
    out,diagnostics=apply_arithmetic(svg);line=list(ET.fromstring(out))[0]
    assert line.get('y1')==line.get('y2')=='104'
    assert line.get('stroke')=='#777777' and line.get('x1')=='220'
    assert line.get('y') is None
    assert diagnostics[0]['status']=='applied'
    bad=svg.replace('y2="90"','y2="130"')
    same,diagnostics=apply_arithmetic(bad)
    assert same==bad and diagnostics[0]['status']=='skipped'
