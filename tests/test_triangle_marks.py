import math
import unittest
from xml.etree import ElementTree as ET
from unittest.mock import patch

from ai.visuals.triangle_marks import complete_triangle
from ai.visuals.triangle_marks import NS
from ai.visuals.visual_planner import _clean_svg
from ai.visuals.visual_planner import validate_visual_candidate


class TriangleMarkTests(unittest.TestCase):
    def spec(self, **kwargs):
        return {'kind': 'triangle_marks', 'target_id': 'triangle',
                'vertices': [{'x':180,'y':70},{'x':100,'y':70+80*math.sqrt(3)},
                             {'x':260,'y':70+80*math.sqrt(3)}],
                'fill':'#DBEAFE','angle_marks':[], 'side_marks':[],
                'right_vertices':[], **kwargs}

    def test_equal_angle_arcs_are_centered_at_their_vertices(self):
        spec=self.spec(angle_marks=[{'vertex':i,'count':1,'radius':16} for i in range(3)])
        group=ET.Element(NS+'g',id='triangle')
        complete_triangle(group,spec,(0,0,720,480))
        paths=group.findall(NS+'path')
        self.assertEqual(len(paths),3)
        for i,path in enumerate(paths):
            pieces=path.get('d').split()
            start=(float(pieces[1]),float(pieces[2]))
            end=(float(pieces[-2]),float(pieces[-1]))
            v=spec['vertices'][i]; vertex=(v['x'],v['y'])
            self.assertAlmostEqual(math.dist(vertex,start),16,places=3)
            self.assertAlmostEqual(math.dist(vertex,end),16,places=3)

    def test_false_equal_angle_marks_are_rejected_atomically(self):
        group=ET.Element(NS+'g',id='triangle')
        spec=self.spec(vertices=[{'x':100,'y':80},{'x':100,'y':220},{'x':260,'y':220}],
                       angle_marks=[{'vertex':i,'count':1,'radius':16} for i in range(3)])
        with self.assertRaisesRegex(ValueError,'contradict'):
            complete_triangle(group,spec,(0,0,720,480))
        self.assertEqual(len(group),0)

    def test_different_arc_counts_cannot_claim_equal_angles_differ(self):
        group=ET.Element(NS+'g',id='triangle')
        spec=self.spec(angle_marks=[{'vertex':i,'count':i+1,'radius':16} for i in range(3)])
        with self.assertRaisesRegex(ValueError,'distinct marks'):
            complete_triangle(group,spec,(0,0,720,480))

    def test_right_marker_requires_perpendicular_actual_edges(self):
        group=ET.Element(NS+'g',id='triangle')
        with self.assertRaisesRegex(ValueError,'right-angle'):
            complete_triangle(group,self.spec(right_vertices=[0]),(0,0,720,480))
        spec=self.spec(vertices=[{'x':100,'y':80},{'x':100,'y':220},{'x':260,'y':220}],right_vertices=[1])
        complete_triangle(group,spec,(0,0,720,480))
        self.assertEqual(len(group.findall(NS+'polyline')),1)

    def test_equal_side_marks_must_match_actual_lengths(self):
        group=ET.Element(NS+'g',id='triangle')
        spec=self.spec(vertices=[{'x':200,'y':70},{'x':130,'y':200},{'x':270,'y':200}],
                       side_marks=[{'side':0,'count':1},{'side':2,'count':1}])
        complete_triangle(group,spec,(0,0,720,480))
        self.assertEqual(len(group.findall(NS+'line')),2)
        with self.assertRaisesRegex(ValueError,'contradict'):
            complete_triangle(ET.Element(NS+'g',id='triangle'),
                              {**spec,'side_marks':[{'side':0,'count':1},{'side':1,'count':1}]},(0,0,720,480))

    def test_explicit_example_construction_is_exact(self):
        for kind in ('equilateral','isosceles','right'):
            with self.subTest(kind=kind):
                group=ET.Element(NS+'g',id='triangle')
                spec=self.spec(construction=kind,
                               vertices=[{'x':180,'y':65},{'x':125,'y':165},{'x':235,'y':165}],
                               angle_marks=[{'vertex':i,'count':1,'radius':16} for i in range(3)] if kind=='equilateral' else [],
                               side_marks=[{'side':0,'count':1},{'side':2,'count':1}] if kind=='isosceles' else [],
                               right_vertices=[2] if kind=='right' else [])
                complete_triangle(group,spec,(0,0,720,480))
                pts=[tuple(map(float,p.split(','))) for p in group.find(NS+'polygon').get('points').split()]
                if kind=='equilateral':
                    sides=[math.dist(pts[i],pts[(i+1)%3]) for i in range(3)]
                    self.assertLess(max(sides)-min(sides),.001)
                if kind=='right':
                    a,b,c=pts[2],pts[0],pts[1]
                    self.assertAlmostEqual((b[0]-a[0])*(c[0]-a[0])+(b[1]-a[1])*(c[1]-a[1]),0)

    def test_supplied_side_proportions_are_checked_without_solving_unknowns(self):
        spec=self.spec(vertices=[{'x':100,'y':80},{'x':100,'y':380},{'x':290,'y':380}],
                       side_lengths=[300,190,None])
        complete_triangle(ET.Element(NS+'g',id='triangle'),spec,(0,0,720,480))
        group=ET.Element(NS+'g',id='triangle')
        with self.assertRaisesRegex(ValueError,'proportions contradict'):
            complete_triangle(group,{**spec,'side_lengths':[190,300,None]},(0,0,720,480))
        self.assertEqual(len(group),0)
        with self.assertRaisesRegex(ValueError,'positive'):
            complete_triangle(ET.Element(NS+'g',id='triangle'),{**spec,'side_lengths':[0,190,None]},(0,0,720,480))

    def test_measured_construction_fits_two_and_three_sides_exactly(self):
        for supplied in ([300,190,None],[3,2.9,5]):
            group=ET.Element(NS+'g',id='triangle')
            complete_triangle(group,self.spec(construction='sides',side_lengths=supplied),(0,0,720,480))
            pts=[tuple(map(float,p.split(','))) for p in group.find(NS+'polygon').get('points').split()]
            ratios=[math.dist(pts[i],pts[(i+1)%3])/v for i,v in enumerate(supplied) if v is not None]
            self.assertLess(max(ratios)/min(ratios),1.0001)
        with self.assertRaisesRegex(ValueError,'cannot form'):
            complete_triangle(ET.Element(NS+'g',id='triangle'),self.spec(construction='sides',side_lengths=[4,5,12]),(0,0,720,480))

    def test_two_supplied_angles_construct_geometry_without_answer_label(self):
        group=ET.Element(NS+'g',id='triangle')
        complete_triangle(group,self.spec(construction='angles',angle_degrees=[78,37,None]),(0,0,720,480))
        pts=[tuple(map(float,p.split(','))) for p in group.find(NS+'polygon').get('points').split()]
        for i,expected in enumerate([78,37,65]):
            a,b,c=pts[i],pts[(i+1)%3],pts[(i+2)%3]
            u=(b[0]-a[0],b[1]-a[1]);v=(c[0]-a[0],c[1]-a[1])
            actual=math.degrees(math.acos(sum(x*y for x,y in zip(u,v))/math.hypot(*u)/math.hypot(*v)))
            self.assertAlmostEqual(actual,expected,places=2)
        self.assertEqual(group.findall(NS+'text'),[])

    def test_text_does_not_inherit_geometry_outline(self):
        svg='<svg viewBox="0 0 720 480"><g stroke="black" stroke-width="4"><text x="100" y="40">Angle clue</text></g></svg>'
        text=ET.fromstring(_clean_svg(svg)).find('.//'+NS+'text')
        self.assertEqual(text.get('stroke'),'none')

    def test_angle_constructed_example_preserves_declared_angles(self):
        group=ET.Element(NS+'g',id='triangle')
        spec=self.spec(construction='angles',angle_degrees=[40,60,80],
                       angle_marks=[{'vertex':i,'count':i+1,'radius':12} for i in range(3)])
        complete_triangle(group,spec,(0,0,720,480))
        pts=[tuple(map(float,p.split(','))) for p in group.find(NS+'polygon').get('points').split()]
        for i,expected in enumerate([40,60,80]):
            v,a,b=pts[i],pts[(i+1)%3],pts[(i+2)%3]
            dot=(a[0]-v[0])*(b[0]-v[0])+(a[1]-v[1])*(b[1]-v[1])
            angle=math.degrees(math.acos(dot/math.dist(v,a)/math.dist(v,b)))
            self.assertAlmostEqual(angle,expected,places=3)

    def test_invalid_triangle_is_not_published_by_tutor_handoff(self):
        spec=self.spec(right_vertices=[0])
        with patch('ai.visuals.visual_planner.record_svg_stages'):
            result=validate_visual_candidate({'show_visual':True,
                'svg':'<svg viewBox="0 0 720 480"><g id="triangle"></g></svg>',
                'local_geometry':[spec]})
        self.assertFalse(result['needs_visual'])

    def test_namespaced_repair_output_stays_displayable(self):
        repaired='<ns0:svg xmlns:ns0="http://www.w3.org/2000/svg" viewBox="0 0 720 480"><ns0:polygon points="100,100 200,100 150,200"/></ns0:svg>'
        with patch('ai.visuals.visual_planner.record_svg_stages'), patch(
                'ai.visuals.visual_planner._complete_local_geometry',return_value=(repaired,['triangle_marks'])):
            result=validate_visual_candidate({'show_visual':True,
                'svg':'<svg viewBox="0 0 720 480"><g id="triangle"></g></svg>'})
        self.assertTrue(result['needs_visual'])
        root=ET.fromstring(result['visual_data']['svg'])
        self.assertIsNotNone(root.find(NS+'polygon'))

    def test_failed_normalization_never_claims_visual_success(self):
        with patch('ai.visuals.visual_planner.record_svg_stages'), patch(
                'ai.visuals.visual_planner._complete_local_geometry',return_value=('',[])):
            result=validate_visual_candidate({'show_visual':True,
                'svg':'<svg viewBox="0 0 720 480"><g id="triangle"></g></svg>'})
        self.assertFalse(result['needs_visual'])

    def test_copied_schematic_group_is_completed_without_duplicate_geometry(self):
        group=ET.fromstring('<g xmlns="http://www.w3.org/2000/svg" id="triangle">'
                            '<polygon points="180,48 105,165 255,165"/>'
                            '<path d="M 166 70 Q 180 78 194 70"/></g>')
        spec=self.spec(construction='equilateral',
                       angle_marks=[{'vertex':i,'count':1,'radius':16} for i in range(3)])
        complete_triangle(group,spec,(0,0,720,480))
        self.assertEqual(len(group.findall(NS+'polygon')),1)
        self.assertEqual(len(group.findall(NS+'path')),3)
        points=[tuple(map(float,p.split(','))) for p in group[0].get('points').split()]
        sides=[math.dist(points[i],points[(i+1)%3]) for i in range(3)]
        self.assertLess(max(sides)-min(sides),.001)

    def test_copied_owner_never_erases_labels_or_measured_content(self):
        for child,construction in (('<text>5 cm</text>','equilateral'),):
            with self.subTest(child=child):
                group=ET.fromstring('<g xmlns="http://www.w3.org/2000/svg" id="triangle">'+child+'</g>')
                before=ET.tostring(group)
                with self.assertRaises(ValueError):
                    complete_triangle(group,self.spec(construction=construction),(0,0,720,480))
                self.assertEqual(ET.tostring(group),before)

    def test_invalid_copied_schematic_is_unchanged(self):
        group=ET.fromstring('<g xmlns="http://www.w3.org/2000/svg" id="triangle">'
                            '<polygon points="100,100 100,220 260,220"/></g>')
        before=ET.tostring(group)
        with self.assertRaises(ValueError):
            complete_triangle(group,self.spec(construction='isosceles',right_vertices=[0]),(0,0,720,480))
        self.assertEqual(ET.tostring(group),before)

    def test_explicit_polygon_owner_preserves_measured_vertices(self):
        spec=self.spec(vertices=[{'x':100,'y':100},{'x':100,'y':220},{'x':260,'y':220}],right_vertices=[1])
        raw={'show_visual':True,'svg':'<svg viewBox="0 0 720 480"><polygon id="triangle" points="100,100 100,220 260,220"/></svg>','local_geometry':[spec]}
        with patch('ai.visuals.visual_planner.record_svg_stages'):
            result=validate_visual_candidate(raw)
        self.assertTrue(result['needs_visual'])
        root=ET.fromstring(result['visual_data']['svg'])
        self.assertEqual(root.find('.//'+NS+'polygon').get('points'),'100,100 100,220 260,220')
        self.assertEqual(len(root.findall('.//'+NS+'polyline')),1)
        raw['svg']=raw['svg'].replace('260,220','280,220')
        with patch('ai.visuals.visual_planner.record_svg_stages'):
            updated=validate_visual_candidate(raw)
            self.assertTrue(updated['needs_visual'])
            polygon=ET.fromstring(updated['visual_data']['svg']).find('.//'+NS+'polygon')
            self.assertEqual(polygon.get('points'),'100,100 100,220 280,220')
            self.assertEqual(polygon.get('id'),'triangle')


if __name__=='__main__':
    unittest.main()
