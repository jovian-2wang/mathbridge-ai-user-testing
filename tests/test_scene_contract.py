import copy
import math
import re
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

from ai.visuals.visual_planner import validate_visual_candidate
from ai.visuals.scene_contract import lower_scene, validate_tick_frame, point_template_pairs
from ai.visuals.scene_layout import prepare_scene, vertices

NS='{http://www.w3.org/2000/svg}'

def drawing(body, attrs=''):
    return f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 360" {attrs}>{body}</svg>'

def triangle(construction='from_vertices'):
    return {'kind':'triangle_marks','target_id':'object','vertices':[{'x':90,'y':285},{'x':530,'y':285},{'x':320,'y':70}],
            'construction':construction,'angle_degrees':[50,60,None] if construction=='angles' else None,
            'angle_marks':[],'side_marks':[],'right_vertices':[],'fill':'#e8f1ff'}

class SceneContractTests(unittest.TestCase):
    def test_scene_membership_does_not_mean_inside_an_incidental_shape(self):
        svg=drawing('<g id="object" data-scene-object="translate" transform="translate(12 8)">'
                    '<line id="guide" x1="50" y1="180" x2="550" y2="180"/>'
                    '<circle id="point" cx="150" cy="180" r="6"/>'
                    '<text id="caption" x="250" y="100" data-label-kind="inside" data-label-owner="object">shared caption</text>'
                    '<rect id="region" x="300" y="220" width="150" height="80"/>'
                    '<text id="interior" x="320" y="260" data-label-kind="inside" data-label-owner="region">region</text></g>')
        lowered,scene,_=lower_scene(svg,{'version':2},[])
        labels={l['target_id']:l for l in scene['labels']}
        self.assertEqual(labels['caption']['kind'],'fixed')
        self.assertEqual(labels['interior']['kind'],'inside')
        root=ET.fromstring(lowered);caption=root.find('.//*[@id="caption"]')
        self.assertEqual((caption.get('x'),caption.get('y')),('250','100'))
        self.assertEqual(root.find('.//*[@id="object"]').get('transform'),'translate(12 8)')

    def render(self, svg, specs=None):
        with patch('ai.visuals.visual_planner.record_svg_stages'),patch('langchain_openai.ChatOpenAI.invoke',side_effect=AssertionError('No added model call')):
            result=validate_visual_candidate({'show_visual':True,'svg':svg,'scene_layout':{'version':2},'local_geometry':specs or []})
        self.assertTrue(result['needs_visual'],result)
        return ET.fromstring(result['visual_data']['svg']),result

    def test_membership_and_annotations_are_compiled_from_svg_once(self):
        svg=drawing('<g id="object" data-scene-object="fixed"><polygon id="boundary" points="90,285 530,285 320,70"/>'
                    '<text x="320" y="35">Authored heading</text>'
                    '<text id="base" x="310" y="315" data-label-kind="edge" data-label-owner="boundary" data-label-vertices="0 1">8 m</text></g>')
        root,result=self.render(svg,[triangle()])
        self.assertEqual(len(root.findall('.//'+NS+'text')),2)
        self.assertEqual(root.find('.//*[@id="base"]').get('y'),'315')
        self.assertEqual(root.find('.//*[@id="boundary"]').get('points'),'90,285 530,285 320,70')
        self.assertNotIn('scene_layout_failure',result)

    def test_nested_groups_share_composite_object_coordinate_ownership(self):
        svg=drawing('<g id="composite" data-scene-object="fixed">'
                    '<g id="axisGroup" data-scene-object="translate" transform="translate(20 30)">'
                    '<line id="axis" x1="50" y1="100" x2="500" y2="100"/></g>'
                    '<g id="annotation" data-scene-object="fixed"><text id="label" x="100" y="160" '
                    'data-label-kind="point" data-label-owner="axis" data-label-vertices="0">start</text></g></g>')
        lowered,scene,specs=lower_scene(svg,{'version':2},[])
        self.assertEqual([o['target_id'] for o in scene['objects']],['composite'])
        prepared=prepare_scene(lowered,scene,specs)
        self.assertEqual(prepared['labels'][0]['original_anchor'],[[70.,130.]])
        self.render(svg)

    def test_decoration_consumes_final_arithmetic_boundary(self):
        svg=drawing('<g id="object" data-scene-object="fixed"><polygon id="boundary" points="90,315 530,315 320,70" data-math-points="90,315 530,315 320,{315-440*5/8}"/>'
                    '<line id="height" x1="320" y1="70" x2="320" y2="285" data-math-y1="boundary.y2"/>'
                    '<text id="value" x="337" y="180" data-label-kind="edge" data-label-owner="height" data-label-vertices="0 1">5 m</text></g>')
        root,result=self.render(svg,[triangle()]);p=root.find('.//*[@id="boundary"]');line=root.find('.//*[@id="height"]')
        self.assertEqual(float(line.get('y1')),40)
        self.assertIn('320,40',p.get('points'))
        self.assertEqual(root.find('.//*[@id="value"]').get('x'),'337')

    def test_constructor_owns_boundary_and_exports_stable_vertex_identity(self):
        svg=drawing('<g id="object" data-scene-object="fixed"><polygon id="boundary" points="90,285 530,285 320,70" data-math-points="90,285 530,285 320,70" stroke="#134577"/>'
                    '<text id="a" x="130" y="260" data-label-kind="angle" data-label-owner="boundary" data-label-vertices="1 0 2">50°</text></g>'
                    '<text id="b" x="480" y="260" data-label-kind="angle" data-label-owner="boundary" data-label-vertices="0 1 2">60°</text>')
        root,_=self.render(svg,[triangle('angles')]);p=root.find('.//*[@id="boundary"]')
        pts=vertices(p,{n:g for g in root.iter() for n in g})
        for i,expected in [(0,50),(1,60)]:
            v=pts[i];a=pts[(i+1)%3];b=pts[(i+2)%3]
            angle=math.degrees(math.acos(sum((a[k]-v[k])*(b[k]-v[k]) for k in (0,1))/(math.dist(a,v)*math.dist(b,v))))
            self.assertAlmostEqual(angle,expected,places=3)
        self.assertEqual(p.get('stroke'),'#134577')
        self.assertAlmostEqual(pts[0][1],pts[1][1],places=6)
        self.assertLess(pts[0][0],pts[1][0])
        self.assertLess(pts[2][1],pts[0][1])
        self.assertIsNone(p.get('data-math-points'))
        self.assertIsNotNone(root.find('.//*[@id="object"]/'+NS+'text[@id="b"]'))
        self.assertEqual(root.find('.//*[@id="b"]').get('x'),'480')

    def test_constructed_frame_keeps_rotated_edge_and_dependent_guide(self):
        svg=drawing('<g id="object" data-scene-object="fixed"><polygon id="boundary" points="160,80 450,280 160,280"/>'
                    '<line id="guide" x1="0" y1="0" x2="0" y2="0" data-math-x1="boundary.x0" data-math-y1="boundary.y0" data-math-x2="boundary.x1" data-math-y2="boundary.y1"/></g>')
        spec=triangle('angles');spec['angle_marks']=[{'vertex':0,'count':1,'radius':18}]
        root,_=self.render(svg,[spec]);p=root.find('.//*[@id="boundary"]')
        points=vertices(p,{n:g for g in root.iter() for n in g})
        self.assertAlmostEqual((points[1][1]-points[0][1])/(points[1][0]-points[0][0]),200/290,places=5)
        guide=root.find('.//*[@id="guide"]')
        self.assertAlmostEqual(float(guide.get('x1')),points[0][0],places=3)
        self.assertAlmostEqual(float(guide.get('y2')),points[1][1],places=3)
        self.assertIsNotNone(root.find('.//'+NS+'g[@transform]/'+NS+'path'))

    def test_corner_indicators_do_not_assert_congruence(self):
        svg=drawing('<g id="object" data-scene-object="fixed"><polygon id="boundary" points="90,285 530,285 320,70"/></g>')
        spec=triangle('angles');spec['angle_marks']=[{'vertex':v,'count':1,'radius':20,'meaning':'indicator'} for v in (0,1)]
        root,_=self.render(svg,[spec]);self.assertEqual(len(root.findall('.//'+NS+'path')),2)
        for mark in spec['angle_marks']:mark['meaning']='equality'
        with patch('ai.visuals.visual_planner.record_svg_stages'):
            result=validate_visual_candidate({'show_visual':True,'svg':svg,'scene_layout':{'version':2},'local_geometry':[spec]})
        self.assertFalse(result['needs_visual'])
        self.assertEqual(result['local_repair_diagnostics'][-1]['reason'],'equal marks contradict triangle geometry')

    def test_perpendicular_guide_does_not_make_a_triangle_corner_right(self):
        svg=drawing('<g id="object" data-scene-object="fixed"><polygon id="boundary" points="90,285 530,285 320,70"/>'
                    '<line id="altitude" x1="320" y1="70" x2="320" y2="285"/>'
                    '<text x="345" y="170" data-label-kind="edge" data-label-owner="altitude" data-label-vertices="0 1">height</text></g>')
        self.render(svg)
        incorrect=triangle();incorrect['right_vertices']=[1]
        with patch('ai.visuals.visual_planner.record_svg_stages'):
            result=validate_visual_candidate({'show_visual':True,'svg':svg,'scene_layout':{'version':2},'local_geometry':[incorrect]})
        self.assertFalse(result['needs_visual'])
        self.assertEqual(result['local_repair_diagnostics'][-1]['reason'],'right-angle mark contradicts triangle geometry')

    def test_prism_scope_preserves_every_nonconstruction_member(self):
        svg=drawing('<g id="object" data-scene-object="fixed"><polygon id="top" points="110,85 222,85 258,109 146,109" fill="#75c9f4"/>'
                    '<line id="guide" x1="90" y1="85" x2="90" y2="193"/>'
                    '<text id="caption" x="105" y="230">whole stack</text>'
                    '<text id="dimension" x="275" y="160">3 layers</text></g>')
        root,_=self.render(svg,[{'kind':'prism_layers','target_id':'object','count':3,'height':84,'top_grid':{'along_first_edge':4,'along_second_edge':2}}])
        self.assertEqual(len(root.findall('.//'+NS+'text')),2)
        self.assertEqual(root.find('.//*[@id="guide"]').attrib,{'id':'guide','x1':'90','y1':'85','x2':'90','y2':'193'})
        sides=root.find('.//*[@data-layer-sides="true"]')
        self.assertEqual(len(sides.findall(NS+'line')),4)
        self.assertIsNotNone(root.find('.//*[@id="top"]'))

    def test_separate_layer_inherits_source_grid_for_varied_counts(self):
        for columns,rows in [(4,2),(3,5),(7,1)]:
            with self.subTest(columns=columns,rows=rows):
                svg=drawing('<g id="object" data-scene-object="fixed"><polygon id="top" points="110,85 222,85 258,109 146,109"/></g>'
                    '<g id="detail" data-scene-object="fixed"><g id="layer" data-grid-source="top"><polygon id="layerBoundary" points="410,200 550,200 620,140 480,140"/><line x1="1" y1="1" x2="2" y2="2"/><text id="insideCaption" x="450" y="120">detail</text></g>'
                    '<text id="caption" x="450" y="260" data-label-kind="outside" data-label-owner="layer">one layer</text></g>')
                root,_=self.render(svg,[{'kind':'prism_layers','target_id':'object','count':3,'height':84,
                    'top_grid':{'along_first_edge':columns,'along_second_edge':rows}}])
                grids=root.findall('.//*[@data-layer-grid="true"]')
                self.assertEqual([len(g.findall(NS+'line')) for g in grids],[columns+rows-2]*2)
                self.assertEqual(root.find('.//*[@id="layerBoundary"]').get('points'),'410,200 550,200 620,140 480,140')
                self.assertIsNotNone(root.find('.//*[@id="caption"]'))
                self.assertEqual(root.find('.//*[@id="insideCaption"]').text,'detail')

    def test_right_angle_uses_final_lines_not_a_second_point_expression(self):
        svg=drawing('<g id="object" data-scene-object="fixed"><line id="base" x1="100" y1="280" x2="500" y2="280"/>'
                    '<line id="height" x1="260" y1="80" x2="260" y2="200" data-math-y2="base.y1"/>'
                    '<polyline id="marker" points="1,1 2,1 2,2" data-math-points="malformed duplicate" '
                    'data-right-angle="height base" data-ray-ends="0 1" data-marker-size="18"/></g>')
        root,result=self.render(svg)
        self.assertEqual(root.find('.//*[@id="marker"]').get('points'),'260,262 278,262 278,280')
        order=result['local_repair_diagnostics'][-1]['order']
        self.assertLess(order.index('height'),order.index('marker'))

    def test_number_line_domain_excludes_arrow_overhang_and_preserves_labels(self):
        body='<g id="object" data-scene-object="fixed"><line id="axis" x1="80" y1="190" x2="630" y2="190"/>'
        ticks=[]
        for i,v in enumerate([-5,-3,0,3,5]):
            x=330+50*v;body+=f'<line id="t{i}" x1="{x}" y1="178" x2="{x}" y2="202"/><text id="l{i}" x="{x}" y="228" data-label-kind="point" data-label-owner="t{i}" data-label-vertices="1">{v}</text>'
            ticks.append({'value':v,'tick_id':f't{i}','label_id':f'l{i}','connector_ids':[]})
        root,result=self.render(drawing(body+'</g>'),[{'kind':'number_line_ticks','target_id':'axis','minimum':-5,'maximum':5,'ticks':ticks}])
        self.assertEqual(root.find('.//*[@id="t4"]').get('x1'),'580')
        self.assertEqual(root.find('.//*[@id="l4"]').get('x'),'580')
        self.assertEqual(next(d['scale'] for d in result['local_repair_diagnostics'] if d['kind']=='number_line_ticks'),50)

    def test_right_angle_label_owns_ray_junction_in_shared_frame(self):
        svg=drawing('<g id="object" data-scene-object="fixed">'
                    '<line id="base" x1="100" y1="280" x2="500" y2="280"/>'
                    '<line id="height" x1="260" y1="80" x2="260" y2="200" data-math-y2="base.y1"/>'
                    '<polyline id="marker" transform="translate(10 5)" points="1,1 2,1 2,2" '
                    'data-right-angle="height base" data-ray-ends="1 1" data-marker-size="18"/>'
                    '<text id="label" x="290" y="250" data-label-kind="angle" data-label-owner="marker" data-label-vertices="0 1">right angle</text></g>')
        root,result=self.render(svg);label=root.find('.//*[@id="label"]')
        anchor=root.find('.//*[@id="'+label.get('data-label-owner')+'"]')
        self.assertEqual(label.get('data-label-kind'),'point')
        self.assertEqual(label.get('data-label-vertices'),'0')
        self.assertEqual(vertices(anchor,{n:p for p in root.iter() for n in p}),[[260.,280.]])
        self.assertEqual(root.find('.//*[@id="marker"]').get('points'),'250,257 268,257 268,275')
        self.assertEqual((label.get('x'),label.get('y')),('290','250'))
        with patch('ai.visuals.visual_planner.record_svg_stages'):
            bad=validate_visual_candidate({'show_visual':True,'svg':svg.replace('x2="260"','x2="300"'),
                'scene_layout':{'version':2}})
        self.assertFalse(bad['needs_visual'])
        self.assertIn('nonperpendicular',bad['scene_layout_failure'])

    def test_perpendicular_endpoint_order_follows_baseline_dependency(self):
        import json
        for segment in [[['fx','by'],['fx','ay']],[['fx','ay'],['fx','by']]]:
            with self.subTest(segment=segment):
                relation=[{'kind':'perpendicular','baseline':[['lx','by'],['rx','by']],
                           'segment':segment,'length_ratio':'5/8'}]
                attrs='data-math-vars="lx=100;rx=500;by=300;fx=300;ay=150" data-math-constraints="'+json.dumps(relation).replace('"','&quot;')+'"'
                svg=drawing('<g id="object" data-scene-object="fixed"><line id="height" x1="300" y1="300" x2="300" y2="150" data-math-y2="ay"/></g>',attrs)
                root,_=self.render(svg)
                self.assertEqual(root.find('.//*[@id="height"]').get('y2'),'50')

    def test_nonuniform_scale_is_rejected_instead_of_moving_unowned_points(self):
        svg=drawing('<g id="g" data-scene-object="fixed"><line id="axis" x1="80" y1="100" x2="600" y2="100"/>'+''.join(f'<line id="t{i}" x1="{x}" y1="90" x2="{x}" y2="110"/><text id="l{i}" x="{x}" y="140">{i}</text>' for i,x in enumerate([100,200,350]))+'</g>')
        spec={'kind':'number_line_ticks','target_id':'axis','minimum':0,'maximum':2,'ticks':[{'value':i,'tick_id':f't{i}','label_id':f'l{i}','connector_ids':[]} for i in range(3)]}
        with patch('ai.visuals.visual_planner.record_svg_stages'):
            result=validate_visual_candidate({'show_visual':True,'svg':svg,'scene_layout':{'version':2},'local_geometry':[spec]})
        self.assertFalse(result['needs_visual']);self.assertIn('nonuniform',result['scene_layout_failure'])

    def test_explicit_frame_is_independent_of_flat_seed_polygon(self):
        svg=drawing('<g id="object" data-scene-object="fixed"><polygon id="boundary" points="160,270 560,270 366,245"/></g>')
        spec=triangle('angles');spec['construction_frame']=[130,65,420,230]
        root,_=self.render(svg,[spec]);pts=vertices(root.find('.//*[@id="boundary"]'),{})
        self.assertGreater(max(p[1] for p in pts)-min(p[1] for p in pts),200)
        self.assertAlmostEqual(pts[0][1],pts[1][1],places=6)
        self.assertTrue(all(130<=x<=550 and 65<=y<=295 for x,y in pts))
        for i,expected in [(0,50),(1,60)]:
            a,b,c=pts[i],pts[(i+1)%3],pts[(i+2)%3]
            angle=math.degrees(math.acos(sum((b[k]-a[k])*(c[k]-a[k]) for k in (0,1))/(math.dist(a,b)*math.dist(a,c))))
            self.assertAlmostEqual(angle,expected,places=3)

    def test_axis_values_and_displacements_have_one_coordinate_provider(self):
        for start,delta in [(-3,5),(4,-6),(-1,0),(0,3)]:
            with self.subTest(start=start,delta=delta):
                svg=drawing('<g id="object" data-scene-object="fixed">'
                    '<line id="axis" x1="80" y1="240" x2="580" y2="240" data-axis-range="-5 5"/>'
                    '<line id="tick" x1="81" y1="230" x2="81" y2="250" data-axis-source="axis" data-axis-value="2"/>'
                    f'<circle id="start" cx="30" cy="240" r="7" data-axis-source="axis" data-axis-value="{start}"/>'
                    f'<line id="jump" x1="100" y1="140" x2="355" y2="140" data-math-x2="355" data-axis-source="axis" data-axis-from="start" data-axis-delta="{delta}"/>'
                    '<text id="label" x="340" y="110" data-label-kind="segment" data-label-owner="jump">change</text></g>')
                root,result=self.render(svg);jump=root.find('.//*[@id="jump"]')
                self.assertEqual(float(jump.get('x1')),330+50*start)
                self.assertEqual(float(jump.get('x2')),330+50*(start+delta))
                self.assertEqual((jump.get('y1'),jump.get('y2')),('140','140'))
                self.assertEqual(root.find('.//*[@id="tick"]').get('x1'),'430')
                label=root.find('.//*[@id="label"]');anchor=root.find('.//*[@id="'+label.get('data-label-owner')+'"]')
                self.assertEqual(float(anchor.get('cx')),330+50*(start+delta/2))
                self.assertEqual((label.get('x'),label.get('y')),('340','110'))

    def test_axis_relation_resolves_transformed_frames(self):
        svg=drawing('<g id="object" data-scene-object="fixed">'
            '<g transform="translate(100 20) rotate(90)"><line id="axis" x1="0" y1="0" x2="200" y2="0" data-axis-range="0 10"/></g>'
            '<circle id="p" cx="100" cy="30" r="4" data-axis-source="axis" data-axis-value="3"/>'
            '<line id="jump" x1="160" y1="40" x2="160" y2="60" data-axis-source="axis" data-axis-from="p" data-axis-delta="4"/></g>')
        root,_=self.render(svg);jump=root.find('.//*[@id="jump"]')
        self.assertEqual(tuple(float(jump.get(k)) for k in ('x1','y1','x2','y2')),(160,80,160,160))

    def test_linked_axes_share_calibration_before_members_and_guides(self):
        # Different units, nonzero origins and a derived axis declared first.
        for low,high,pairs,value,expected in [
            (0,3,'0 0;2 60',60,2/3),
            (-4,8,'-2 7;4 25',16,5/12),
            (0,10,'0 32;5 41',41,.5),
        ]:
            with self.subTest(pairs=pairs):
                svg=drawing('<g id="object" data-scene-object="fixed">'
                    '<line id="output" x1="80" y1="240" x2="560" y2="240" '
                    f'data-axis-range="0 1" data-axis-calibration="input" data-axis-pairs="{pairs}"/>'
                    '<line id="input" x1="80" y1="120" x2="560" y2="120" '
                    f'data-axis-range="{low} {high}"/>'
                    '<line id="mark" x1="81" y1="230" x2="81" y2="250" '
                    f'data-axis-source="output" data-axis-value="{value}"/>'
                    '<line id="connector" x1="90" y1="130" x2="90" y2="230" '
                    'data-math-x1="mark.x1" data-math-x2="mark.x1"/></g>')
                root,_=self.render(svg)
                for key in ('mark','connector'):
                    node=root.find('.//*[@id="'+key+'"]')
                    self.assertAlmostEqual(float(node.get('x1')),80+480*expected)
                    self.assertAlmostEqual(float(node.get('x2')),80+480*expected)

    def test_axis_calibration_rejects_missing_cyclic_and_degenerate_sources(self):
        for source,pairs,reverse in [('missing','0 0;2 60',False),
                                     ('a','0 0;2 60',True),
                                     ('a','1 2;1 4',False),
                                     ('a','0 0;2 nan',False)]:
            with self.subTest(source=source,pairs=pairs,reverse=reverse):
                svg=drawing('<g id="object" data-scene-object="fixed">'
                    '<line id="a" x1="80" y1="120" x2="560" y2="120" data-axis-range="0 3" '
                    +('data-axis-calibration="b" data-axis-pairs="0 0;60 2"' if reverse else '')+'/>'
                    '<line id="b" x1="80" y1="240" x2="560" y2="240" '
                    f'data-axis-calibration="{source}" data-axis-pairs="{pairs}"/></g>')
                with self.assertRaises(ValueError):lower_scene(svg,{'version':2},[])

    def test_dimension_guide_consumes_final_edge_and_complete_solid(self):
        for rotation in (0,27,90):
            with self.subTest(rotation=rotation):
                svg=drawing('<g id="object" data-scene-object="fixed">'
                    '<g id="body"><polygon id="top" points="170,90 430,90 500,130 240,130"/></g>'
                    f'<line id="guide" x1="505" y1="130" x2="575" y2="90" transform="rotate({rotation} 300 170)" '
                    'data-dimension-source="top" data-dimension-vertices="1 2" '
                    'data-dimension-enclosure="body" data-dimension-gap="15"/>'
                    '<text x="555" y="100" data-label-kind="segment" data-label-owner="guide">depth</text></g>')
                root,_=self.render(svg,[{'kind':'prism_layers','target_id':'body','count':2,'height':160}])
                parents={n:p for p in root.iter() for n in p}
                source=vertices(root.find('.//*[@id="top"]'),parents);guide=vertices(root.find('.//*[@id="guide"]'),parents)
                a,b=source[1:3];p,q=guide
                for k in (0,1):self.assertAlmostEqual(q[k]-p[k],b[k]-a[k],places=6)
                u=((b[0]-a[0])/math.dist(a,b),(b[1]-a[1])/math.dist(a,b));normal=(-u[1],u[0])
                distances=[sum((v[k]-p[k])*normal[k] for k in (0,1))
                           for shape in root.find('.//*[@id="body"]').iter()
                           if shape.tag.endswith(('polygon','line')) for v in vertices(shape,parents)]
                self.assertTrue(min(distances)>=15-1e-6 or max(distances)<=-15+1e-6)

    def test_axis_unknown_relation_is_not_guessed_from_caption(self):
        svg=drawing('<g id="object" data-scene-object="fixed"><line id="axis" x1="80" y1="240" x2="580" y2="240" data-axis-range="-5 5"/>'
                    '<line id="jump" x1="100" y1="140" x2="355" y2="140" data-axis-source="axis" data-axis-from="missing" data-axis-delta="5"/></g>')
        with patch('ai.visuals.visual_planner.record_svg_stages'):
            result=validate_visual_candidate({'show_visual':True,'svg':svg,'scene_layout':{'version':2}})
        self.assertFalse(result['needs_visual'])
        self.assertIn('start on the same axis',result['scene_layout_failure'])

    def test_constrained_junction_is_shared_by_incident_boundary_and_height(self):
        import json
        relation=[{'kind':'perpendicular','baseline':[['lx','by'],['rx','by']],
                   'segment':[['hx','hy'],['fx','fy']],'length_ratio':'5/8'}]
        attrs='data-math-vars="lx=180;rx=520;by=270;hx=330;hy=90;fx=330;fy=270;ax=330;ay=90" data-math-constraints="'+json.dumps(relation).replace('"','&quot;')+'"'
        svg=drawing('<g id="object" data-scene-object="fixed">'
            '<polygon id="triangle" points="180,270 520,270 330,90" data-math-points="{lx},{by} {rx},{by} {ax},{ay}"/>'
            '<line id="height" x1="330" y1="90" x2="330" y2="270" data-math-x1="hx" data-math-y1="hy" data-math-x2="fx" data-math-y2="fy"/>'
            '</g><g id="independent" data-scene-object="fixed"><polygon id="other" points="180,270 520,270 330,90"/></g>',attrs)
        root,_=self.render(svg);p=root.find('.//*[@id="triangle"]');height=root.find('.//*[@id="height"]')
        self.assertEqual(vertices(p,{})[2],[330.,57.5])
        self.assertEqual(float(height.get('y1')),57.5)
        self.assertEqual(root.find('.//*[@id="other"]').get('points'),'180,270 520,270 330,90')

    def test_root_metadata_relations_are_not_silently_skipped(self):
        import json
        relation=[{'kind':'perpendicular','baseline':[['lx','by'],['rx','by']],
                   'segment':[['hx','hy'],['fx','fy']],'length_ratio':'3/5'}]
        encoded=json.dumps(relation).replace('"','&quot;')
        body=('<g id="object" data-scene-object="translate">'
              '<polygon id="boundary" points="100,300 500,300 300,160" data-math-points="{lx},{by} {rx},{by} {hx},{hy}"/>'
              '<line id="height" x1="300" y1="160" x2="300" y2="300" data-math-x1="hx" data-math-y1="hy" data-math-x2="fx" data-math-y2="fy"/>'
              '</g><metadata data-math-constraints="'+encoded+'"/>')
        attrs='data-math-vars="lx=100;rx=500;by=300;hx=300;hy=160;fx=300;fy=300"'
        root,_=self.render(drawing(body,attrs));height=root.find('.//*[@id="height"]')
        self.assertAlmostEqual((float(height.get('y2'))-float(height.get('y1')))/400,3/5)
        self.assertEqual(vertices(root.find('.//*[@id="boundary"]'),{})[2],[300.,60.])
        self.assertIsNone(root.find(NS+'metadata').get('data-math-constraints'))
        duplicate=drawing(body,attrs+' data-math-constraints="'+encoded+'"')
        lowered,_,_=lower_scene(duplicate,{'version':2},[])
        self.assertEqual(len(json.loads(ET.fromstring(lowered).get('data-math-constraints'))),1)
        with self.assertRaisesRegex(ValueError,'conflicting declarations'):
            lower_scene(duplicate.replace('3/5','2/5',1),{'version':2},[])

    def test_known_angle_label_joins_the_same_owners_measure(self):
        for angles in [[50,60,None],[40,None,85]]:
            with self.subTest(angles=angles):
                svg=drawing('<g id="object" data-scene-object="fixed"><polygon id="boundary" points="90,285 530,285 320,70"/>'
                    f'<text id="measure" x="130" y="260" data-label-kind="angle" data-label-owner="boundary" data-label-vertices="0 1 2">{angles[0]}°</text></g>')
                spec=triangle('angles');spec['angle_degrees']=angles
                root,_=self.render(svg,[spec])
                self.assertEqual(root.find('.//*[@id="measure"]').get('data-label-vertices'),'1 0 2')
                self.assertEqual(root.find('.//*[@id="measure"]').get('x'),'130')

    def test_named_angle_equations_share_point_label_identity(self):
        body='<g id="object" data-scene-object="translate"><polygon id="boundary" points="90,285 530,285 320,70"/>'
        for i,symbol in enumerate(['P','Q','R']):
            body+=f'<text x="100" y="100" data-label-kind="point" data-label-owner="boundary" data-label-vertices="{i}">{symbol}</text>'
        body+='<text id="known" x="130" y="260" data-label-kind="angle" data-label-owner="boundary" data-label-vertices="0 1 2">P = 35°</text>'
        body+='<text id="unknown" x="300" y="100" data-label-kind="angle" data-label-owner="boundary" data-label-vertices="2 0 1">R = ?</text></g>'
        spec=triangle('angles');spec['angle_degrees']=[35,85,None]
        root,_=self.render(drawing(body),[spec])
        self.assertEqual(root.find('.//*[@id="known"]').get('data-label-vertices'),'1 0 2')
        self.assertEqual(root.find('.//*[@id="unknown"]').get('data-label-vertices'),'0 2 1')
        with self.assertRaisesRegex(ValueError,'named angle disagrees'):
            lower_scene(drawing(body.replace('P = 35°','P = 85°')),{'version':2},[spec])

    def test_exact_boundary_paint_consumes_constructed_vertices(self):
        svg=drawing('<g id="object" data-scene-object="translate">'
                    '<polygon id="boundary" points="90,285 530,285 320,70"/>'
                    '<path id="outline" d="M90 285 L530 285 M530 285 L320 70 M320 70 L90 285" fill="none" stroke="#123456" stroke-dasharray="4 2"/>'
                    '<path id="other" d="M90 286 L530 286 M530 286 L320 71 M320 71 L90 286"/></g>')
        spec=triangle('angles');spec['construction_frame']=[100,70,450,240]
        root,_=self.render(svg,[spec]);boundary=root.find('.//*[@id="boundary"]');outline=root.find('.//*[@id="outline"]')
        points=vertices(boundary,{})
        values=list(map(float,re.findall(r'[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?',outline.get('d'))))
        self.assertEqual([values[i:i+2] for i in range(0,len(values),2)],
                         [points[0],points[1],points[1],points[2],points[2],points[0]])
        self.assertEqual(outline.get('stroke'),'#123456');self.assertEqual(outline.get('stroke-dasharray'),'4 2')
        self.assertEqual(root.find('.//*[@id="other"]').get('d'),'M90 286 L530 286 M530 286 L320 71 M320 71 L90 286')

    def test_disconnected_fixed_annotations_keep_positions_without_owning_the_gap(self):
        svg=drawing('<g id="titles" data-scene-object="fixed" transform="translate(10 20)" fill="#123456">'
                    '<g><text id="leftTitle" x="90" y="30" data-label-owner="titles">Whole</text></g><g><text id="rightTitle" x="450" y="160">Detail</text></g></g>')
        lowered,scene,specs=lower_scene(svg,{'version':2},[])
        root=ET.fromstring(lowered);self.assertEqual(len(scene['objects']),2)
        self.assertTrue(all(o['mobility']=='fixed' for o in scene['objects']))
        from ai.visuals.scene_layout import _matrix
        parents={n:p for p in root.iter() for n in p}
        for key,x,y in [('leftTitle','90','30'),('rightTitle','450','160')]:
            node=root.find('.//*[@id="'+key+'"]')
            self.assertEqual((node.get('x'),node.get('y')),(x,y))
            self.assertEqual(_matrix(node,parents),(1.,0.,0.,1.,10.,20.))
        self.assertEqual(root.find('.//*[@id="titles"]').get('fill'),'#123456')
        self.render(svg)

    def test_numeric_origin_is_a_value_not_a_specific_glyph(self):
        svg=drawing('<g id="object" data-scene-object="fixed">'
            '<line id="axis" x1="80" y1="240" x2="580" y2="240" data-axis-range="-5 5"/>'
            '<line id="tick" x1="80" y1="230" x2="80" y2="250" data-axis-source="axis" data-axis-value="-3"/>'
            '<line id="first" x1="80" y1="180" x2="100" y2="180" data-axis-source="axis" data-axis-from="tick" data-axis-delta="2"/>'
            '<line id="second" x1="120" y1="150" x2="130" y2="150" data-axis-source="axis" data-axis-from="first" data-axis-delta="3"/></g>')
        root,_=self.render(svg)
        self.assertEqual(root.find('.//*[@id="first"]').get('x1'),'180')
        self.assertEqual(root.find('.//*[@id="first"]').get('x2'),'280')
        self.assertEqual(root.find('.//*[@id="second"]').get('x1'),'280')
        self.assertEqual(root.find('.//*[@id="second"]').get('x2'),'430')

    def test_invalid_coordinate_is_rejected_without_guessing_a_number(self):
        # Unambiguous number words already belong to the original cleaner's
        # coordinate vocabulary. Ambiguous and nonfinite values remain errors.
        for raw in ['forty-ish','NaN','Infinity','1e999']:
            with self.subTest(coordinate=raw), patch('ai.visuals.visual_planner.record_svg_stages'):
                result=validate_visual_candidate({'show_visual':True,'svg':drawing('<g id="heading" data-scene-object="fixed"><text x="100" y="'+raw+'">Title</text></g>'),'scene_layout':{'version':2}})
                self.assertFalse(result['needs_visual']);self.assertIn('invalid numeric SVG coordinate',result['scene_layout_failure'])

    def test_equivalent_straight_boundary_formats_preserve_vertex_identity(self):
        expected=[('{ax}','{ay}'),('{bx}','{by}'),('{cx}','{cy}')]
        for raw in ['{ax},{ay} {bx},{by} {cx},{cy}',
                    '{ax} {ay}, {bx} {by}, {cx} {cy}',
                    'M {ax} {ay} L {bx} {by} L {cx} {cy} Z',
                    '({ax},{ay}) ({bx}, {by}) ({cx},{cy})']:
            with self.subTest(raw=raw):self.assertEqual(point_template_pairs(raw,3,True),expected)
        with self.assertRaises(ValueError):point_template_pairs('M 0 0 Q 1 2 3 4 Z',3,True)
        with self.assertRaises(ValueError):point_template_pairs('(0,0 1,2) (3,4)',3,True)

    def test_untyped_axis_arrow_cannot_bypass_numeric_construction(self):
        svg=drawing('<defs><marker id="arrow"><path d="M0 0 L6 3 L0 6 Z"/></marker></defs>'
                    '<g id="object" data-scene-object="fixed"><line id="axis" x1="80" y1="240" x2="580" y2="240" data-axis-range="-5 5"/>'
                    '<line id="floating" x1="100" y1="140" x2="130" y2="140" marker-end="url(#arrow)"/></g>')
        with patch('ai.visuals.visual_planner.record_svg_stages'):
            result=validate_visual_candidate({'show_visual':True,'svg':svg,'scene_layout':{'version':2}})
        self.assertFalse(result['needs_visual']);self.assertIn('no numeric relationship',result['scene_layout_failure'])

    def test_explicit_expression_pairs_preserve_point_order_and_arithmetic_scope(self):
        expected=[('10','{base.y0}'),('{ox + width}','{hypot(dx, dy)}'),('{ox}','{oy + depth}')]
        for raw in ['10,base.y0; ox + width,hypot(dx, dy); ox,oy + depth',
                    '(10,base.y0); (ox + width,hypot(dx, dy)); (ox,oy + depth)',
                    '10,{base.y0}; {ox + width},{hypot(dx, dy)}; {ox},{oy + depth}']:
            with self.subTest(raw=raw):self.assertEqual(point_template_pairs(raw,3,True),expected)
        for raw in ['0,0;;1,1','0,0;1,1;', '0,0;1,1,2', '(0,0;1,1)', '0,0;1,(2']:
            with self.subTest(raw=raw),self.assertRaises(ValueError):point_template_pairs(raw,2,True)

    def test_fixed_root_annotations_keep_their_own_frame_and_membership(self):
        svg=drawing('<g id="solid" data-scene-object="fixed"><rect id="box" x="100" y="80" width="100" height="150"/></g>'
                    '<text id="legend" x="55" y="330" data-label-kind="fixed">Whole stack</text>')
        root,_=self.render(svg);node=root.find('.//*[@id="legend"]')
        self.assertEqual((node.get('x'),node.get('y')),('55','330'))
        parents={n:p for p in root.iter() for n in p}
        self.assertEqual(parents[node].get('data-scene-object'),'fixed')
        self.assertIsNot(parents[node],root.find('.//*[@id="solid"]'))

    def test_numeric_frame_compares_root_coordinates_and_correspondence_lines(self):
        svg=drawing('<g transform="translate(100 50)"><line id="axis" x1="0" y1="50" x2="300" y2="50"/>'
                    '<line id="t0" x1="20" y1="40" x2="20" y2="60"/><text id="l0">0</text></g>'
                    '<line id="t1" x1="220" y1="90" x2="220" y2="110"/><text id="l1">2</text>'
                    '<line id="guide" x1="220" y1="100" x2="220" y2="200"/>')
        spec={'target_id':'axis','minimum':0,'maximum':2,'ticks':[
            {'value':0,'tick_id':'t0','label_id':'l0'},
            {'value':2,'tick_id':'t1','label_id':'l1','connector_ids':['guide']}]}
        self.assertEqual(validate_tick_frame(svg,spec)['scale'],50)
        with self.assertRaisesRegex(ValueError,'correspondence'):
            validate_tick_frame(svg.replace('x2="220" y2="200"','x2="230" y2="200"'),spec)

    def test_invalid_wire_contract_is_rejected_without_a_model_call(self):
        with patch('ai.visuals.visual_planner.record_svg_stages'):
            result=validate_visual_candidate({'show_visual':True,'svg':drawing('<text x="50" y="50">Test</text>'),'scene_layout':[]})
        self.assertFalse(result['needs_visual'])

    def test_external_label_keeps_root_coordinate_frame(self):
        svg=drawing('<g id="object" data-scene-object="translate" transform="translate(30 20)"><line id="edge" x1="50" y1="200" x2="300" y2="200"/></g>'
                    '<text id="label" x="180" y="245" data-label-kind="edge" data-label-owner="edge" data-label-vertices="0 1">length</text>')
        lowered,scene,specs=lower_scene(svg,{'version':2},[])
        from ai.visuals.scene_layout import _matrix
        root=ET.fromstring(lowered);p={n:g for g in root.iter() for n in g};label=root.find('.//*[@id="label"]')
        self.assertEqual(_matrix(label,p),(1.,0.,0.,1.,0.,0.))
        self.assertEqual(prepare_scene(lowered,scene,specs)['labels'][0]['original_anchor'],[[205.,220.]])
        self.assertEqual(specs[-1]['kind'],'scene_midpoint')
        self.assertEqual(specs[-1]['_read_ids'],['edge'])

    def test_ambiguous_group_anchor_is_not_silently_attached_to_nearest_shape(self):
        svg=drawing('<g id="g" data-scene-object="fixed"><line id="a" x1="20" y1="20" x2="200" y2="20"/><line id="b" x1="20" y1="60" x2="200" y2="60"/><text x="50" y="35" data-label-kind="point" data-label-owner="g" data-label-vertices="0">P</text></g>')
        with patch('ai.visuals.visual_planner.record_svg_stages'):
            result=validate_visual_candidate({'show_visual':True,'svg':svg,'scene_layout':{'version':2}})
        self.assertFalse(result['needs_visual'])

if __name__=='__main__':unittest.main()
