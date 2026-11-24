import json
import math
import unittest
from xml.etree import ElementTree as ET

from ai.visuals.svg_arithmetic import apply_arithmetic
from ai.visuals.visual_planner import _clean_svg


class SegmentConstraintTests(unittest.TestCase):
    def assert_relation_skipped_atomically(self, source, out, diagnostics):
        # Ordinary bindings still run; no partial relation changes are allowed.
        plain = ET.fromstring(source);plain.attrib.pop('data-math-constraints')
        expected,_ = apply_arithmetic(ET.tostring(plain,encoding='unicode'))
        actual = ET.fromstring(out);actual.attrib.pop('data-math-constraints')
        self.assertEqual(ET.tostring(actual),ET.tostring(ET.fromstring(expected)))
        self.assertTrue(any(d['kind']=='segment_constraints' and d['status']=='skipped' for d in diagnostics))

    def fixture(self, bearing, ratio, foot_fraction, sign=1):
        ux, uy = math.cos(bearing), math.sin(bearing)
        ax, ay = 130, 240
        bx, by = ax + 210 * ux, ay + 210 * uy
        fx, fy = ax + 210 * foot_fraction * ux, ay + 210 * foot_fraction * uy
        # Start with an off-line foot and the wrong length and angle.
        px, py = fx - sign * 31 * uy + 12 * ux, fy + sign * 31 * ux + 12 * uy
        root = ET.Element('svg', {'viewBox':'-500 -500 1500 1500',
            'data-math-vars':f'ax={ax};ay={ay};bx={bx};by={by};px={px};py={py};fx={fx-uy*7};fy={fy+ux*7};given={ratio};denom=1;dx=bx-ax;dy=by-ay;size=hypot(dx,dy);ux=dx/size;uy=dy/size;mx=fx+ux*9;my=fy+uy*9',
            'data-math-constraints':json.dumps([{'kind':'perpendicular',
                'baseline':[['ax','ay'],['bx','by']], 'segment':[['px','py'],['fx','fy']],
                'length_ratio':'given/denom'}])})
        ET.SubElement(root,'polygon',{'points':'0,0 1,0 0,1','data-math-points':'{ax},{ay} {bx},{by} {px},{py}','fill':'#ebac83','stroke':'#406182'})
        ET.SubElement(root,'line',{'x1':'0','y1':'0','x2':'1','y2':'1','data-math-x1':'px','data-math-y1':'py','data-math-x2':'fx','data-math-y2':'fy','stroke':'#2b8bb0','stroke-dasharray':'7 4'})
        ET.SubElement(root,'path',{'d':'M0 0 L1 1','data-math-d':'M {mx} {my} L {fx} {fy}','stroke':'#2b8bb0','fill':'none'})
        ET.SubElement(root,'text',{'x':'0','y':'0'}).text='Given labels and colors stay intact'
        return ET.tostring(root,encoding='unicode'), (ax,ay,bx,by,fx,fy)

    def test_arbitrary_orientation_ratio_and_external_foot_keep_geometry_linked(self):
        for theta in (-2.2,0,.37,math.pi/2):
            for ratio in (.375,1.25,2.3):
                for foot_fraction in (-.4,.3,1.6):
                    for sign in (-1,1):
                        raw,coords=self.fixture(theta,ratio,foot_fraction,sign)
                        out,diag=apply_arithmetic(_clean_svg(raw));root=ET.fromstring(out)
                        self.assertEqual(diag[0]['status'],'applied',diag)
                        self.assertEqual(diag[0]['constraints'],1)
                        ax,ay,bx,by,fx,fy=coords
                        line=root[1];px,py,xx,yy=[float(line.get(k)) for k in ('x1','y1','x2','y2')]
                        self.assertAlmostEqual(xx,fx,places=8);self.assertAlmostEqual(yy,fy,places=8)
                        self.assertAlmostEqual(((bx-ax)*(px-xx)+(by-ay)*(py-yy))/210,0,places=7)
                        self.assertAlmostEqual(math.hypot(px-xx,py-yy)/210,ratio,places=9)
                        pts=list(map(float,root[0].get('points').replace(',',' ').split()))
                        self.assertEqual(pts[-2:],[px,py])
                        self.assertEqual(root[0].get('fill'),'#ebac83')
                        self.assertEqual(root[1].get('stroke-dasharray'),'7 4')
                        self.assertEqual(len(root),4)
                        self.assertEqual(root[3].text,'Given labels and colors stay intact')
                        self.assertIn(f'{fx:.12g}',root[2].get('d'))

    def test_missing_constraints_do_not_invent_relations(self):
        raw='<svg><polygon points="0,0 90,0 10,30" fill="#123456"/></svg>'
        self.assertEqual(apply_arithmetic(raw),(raw,[]))

    def test_shared_coordinate_keeps_vertical_baseline_and_changes_all_incident_edges(self):
        root=ET.Element('svg',{'data-math-vars':'u=520;v=80;w=280;t=180;p=320;b=8;h=5',
            'data-math-constraints':json.dumps([{'kind':'perpendicular',
                'baseline':[['u','v'],['u','w']], 'segment':[['p','t'],['u','t']], 'length_ratio':'h/b'}])})
        ET.SubElement(root,'polygon',{'points':'520,80 520,280 320,180','data-math-points':'{u},{v} {u},{w} {p},{t}','fill':'#abc123'})
        ET.SubElement(root,'line',{'x1':'320','y1':'180','x2':'520','y2':'180','data-math-x1':'p','data-math-y1':'t','data-math-x2':'u','data-math-y2':'t'})
        out,d=apply_arithmetic(ET.tostring(root,encoding='unicode'));result=ET.fromstring(out)
        self.assertEqual(d[0]['status'],'applied',d)
        self.assertEqual(result[1].get('x1'),'395')
        self.assertEqual(result[1].get('x2'),'520')
        self.assertEqual(result[0].get('points'),'520,80 520,280 395,180')
        self.assertEqual(result[0].get('fill'),'#abc123')

    def test_shared_variable_cannot_be_split_into_different_coordinates(self):
        raw,_=self.fixture(.6,.7,.4);root=ET.fromstring(raw)
        spec=json.loads(root.get('data-math-constraints'));spec[0]['segment'][1][1]='py'
        root.set('data-math-constraints',json.dumps(spec));source=ET.tostring(root,encoding='unicode')
        out,d=apply_arithmetic(source)
        self.assert_relation_skipped_atomically(source,out,d)

    def test_invalid_or_conflicting_relations_are_atomic(self):
        raw,_=self.fixture(.3,.75,.4)
        for bad in ('not json','{}','[{"kind":"triangle_template"}]'):
            root=ET.fromstring(raw);root.set('data-math-constraints',bad)
            source=ET.tostring(root,encoding='unicode');out,diag=apply_arithmetic(source)
            self.assert_relation_skipped_atomically(source,out,diag)
        root=ET.fromstring(raw);spec=json.loads(root.get('data-math-constraints'))[0]
        root.set('data-math-constraints',json.dumps([spec,spec]))
        source=ET.tostring(root,encoding='unicode');out,diag=apply_arithmetic(source)
        self.assert_relation_skipped_atomically(source,out,diag)

    def test_baseline_depending_on_moved_point_is_rejected_atomically(self):
        raw,_=self.fixture(.2,.6,.4);root=ET.fromstring(raw)
        root.set('data-math-vars',root.get('data-math-vars')+';dependent=px+1')
        spec=json.loads(root.get('data-math-constraints'));spec[0]['baseline'][1][0]='dependent'
        root.set('data-math-constraints',json.dumps(spec));source=ET.tostring(root,encoding='unicode')
        out,diag=apply_arithmetic(source)
        self.assert_relation_skipped_atomically(source,out,diag)


if __name__=='__main__':unittest.main()
