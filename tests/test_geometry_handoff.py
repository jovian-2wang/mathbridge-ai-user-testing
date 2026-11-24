import copy
import math
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET

from ai.visuals.geometry_handoff import reference_points
from ai.visuals.geometry_handoff import apply_source_transforms
from ai.visuals.visual_planner import validate_visual_candidate
from ai.visuals.svg_arithmetic import apply_arithmetic

NS='{http://www.w3.org/2000/svg}'


class GeometryHandoffTests(unittest.TestCase):
    def render(self,payload,**kwargs):
        with patch('ai.visuals.visual_planner.record_svg_stages'):
            return validate_visual_candidate(payload,**kwargs)

    def test_reviewed_coordinates_are_generic_and_ambiguity_is_not_guessed(self):
        self.assertEqual(reference_points({'reference_constraints':['P=(13,-5), Q=(23,7.5)']}),
                         {'P':{'x':13.,'y':-5.},'Q':{'x':23.,'y':7.5}})
        self.assertEqual(reference_points({'reference_constraints':['P=(1,2)','P=(1,3)']}),{})
        self.assertEqual(reference_points({'reference_points':{'V7':{'x':-8,'y':4}}}),{'V7':{'x':-8.,'y':4.}})

    def test_source_copy_preserves_all_distance_ratios_and_styling(self):
        source={k:dict(x=x,y=y) for k,x,y in [('P',11,9),('Q',85,17),('R',91,62),('S',16,54)]}
        svg='<svg viewBox="0 0 900 700"><polygon id="copy" points="0,0 1,0 1,1 0,1" fill="#a25791" stroke="#17394b"/><text x="20" y="20">Keep</text></svg>'
        for scale in [.55,1.7,2.3]:
            for rotation in [-43,17,104]:
                spec=dict(kind='source_transform',target_id='copy',points=[dict(start=k,end=k,fraction=0) for k in source],
                          position=dict(x=400,y=350),scale=scale,rotation=rotation,reflect=True)
                out,_=apply_source_transforms(svg,[spec],source);root=ET.fromstring(out)
                pts=[tuple(map(float,s.split(','))) for s in root[0].get('points').split()]
                original=[(p['x'],p['y']) for p in source.values()]
                for i in range(4):
                    for j in range(i):self.assertAlmostEqual(math.dist(pts[i],pts[j])/math.dist(original[i],original[j]),scale,places=8)
                self.assertEqual(root[0].get('fill'),'#a25791');self.assertEqual(root[1].text,'Keep')
                self.assertEqual(len(root),2)

    def test_connected_copies_join_exact_edges_and_labels_follow_final_vertices(self):
        src={k:dict(x=x,y=y) for k,x,y in [('J',0,0),('K',180,0),('L',65,-130)]}
        def selected(a,b,c):return [dict(start=a,end=a,fraction=0),dict(start=a,end=b,fraction=.2),dict(start=a,end=c,fraction=.2)]
        specs=[dict(kind='source_transform',target_id='piece1',points=selected('J','K','L'),position=dict(x=420,y=350),scale=2,rotation=0,reflect=False),
               dict(kind='source_transform',target_id='piece2',points=selected('K','L','J'),position=dict(x=0,y=0),scale=2,rotation=0,reflect=False,
                    attach=dict(target_id='piece1',from_vertex=0,to_vertex=2)),
               dict(kind='source_transform',target_id='piece3',points=selected('L','J','K'),position=dict(x=0,y=0),scale=2,rotation=0,reflect=False,
                    attach=dict(target_id='piece2',from_vertex=0,to_vertex=2))]
        svg='<svg viewBox="0 0 900 700">'+''.join(f'<polygon id="piece{i}" points="0,0 1,0 0,1" fill="orange"/>' for i in range(1,4))+'<text id="label" x="0" y="0" data-math-x="piece3.x2" data-math-y="piece3.y2-10">L</text></svg>'
        plan=self.render({'show_visual':True,'svg':svg,'local_geometry':list(reversed(specs))},reference_context={'base':{'reference_points':src}})
        self.assertTrue(plan['needs_visual'],plan)
        root=ET.fromstring(plan['visual_data']['svg']);points=[[tuple(map(float,s.split(','))) for s in p.get('points').split()] for p in root.findall(NS+'polygon')]
        self.assertEqual([p[0] for p in points],[(420.,350.)]*3)
        self.assertAlmostEqual(points[2][2][1],350.,places=8)
        self.assertLess(points[2][2][0],420)
        label=root.find(NS+'text');self.assertAlmostEqual(float(label.get('x')),points[2][2][0],places=8)
        self.assertAlmostEqual(float(label.get('y')),points[2][2][1]-10,places=8)
        bad=copy.deepcopy(specs);bad[0]['points'][0]['start']='unknown'
        self.assertFalse(self.render({'show_visual':True,'svg':svg,'local_geometry':bad},reference_context={'base':{'reference_points':src}})['needs_visual'])

    def axis(self,height=90,labels=None):
        return dict(kind='axis_marks',target_id='axis',box=dict(x=30,y=70,width=650,height=height),
            inputs=[dict(value='2/7',label='2/7',fill='blue'),dict(value='4/5',label='4/5',fill='orange')],
            minimum='0',maximum='1',orientation='horizontal',guides=True,label_positions=labels)

    def test_compact_axis_uses_actual_content_bounds_and_explicit_label_positions(self):
        svg='<svg viewBox="0 0 720 420"><g id="axis"/></svg>'
        for labels in [None,[dict(x=220,y=180,anchor='middle',leader=True),dict(x=535,y=100,anchor='middle',leader=True)]]:
            spec=self.axis(180 if labels else 90,labels)
            plan=self.render(dict(show_visual=True,svg=svg,local_geometry=[spec]),problem_text='Place 2/7 and 4/5 from 0 to 1.')
            self.assertTrue(plan['needs_visual'],plan)
            root=ET.fromstring(plan['visual_data']['svg']);group=root.find(NS+'g')
            axis=group.find(NS+'line');a,b=float(axis.get('x1')),float(axis.get('x2'))
            dots=group.findall(NS+'circle')
            for dot,q in zip(dots,[2/7,4/5]):self.assertAlmostEqual((float(dot.get('cx'))-a)/(b-a),q,places=7)
            if labels:
                leaders=group.findall(".//*[@data-axis-role='label-leader']");self.assertEqual(len(leaders),2)
                for leader,dot in zip(leaders,dots):self.assertEqual(leader.get('x1'),dot.get('cx'))
        invalid=self.render(dict(show_visual=True,svg=svg,local_geometry=[self.axis(15)]),problem_text='Place 2/7 and 4/5 from 0 to 1.')
        self.assertEqual(invalid['failure_kind'],'layout')

    def test_measurement_does_not_drop_other_layout_descriptors_or_bindings(self):
        svg='<svg viewBox="0 0 720 420"><g id="axis"/><text id="note" x="710" y="310">Note</text><line x1="0" y1="0" x2="0" y2="0" data-math-x1="axis_point_0.cx" data-math-y1="axis_point_0.cy" data-math-x2="note.x" data-math-y2="note.y"/></svg>'
        layout=dict(kind='label_box_fit',target_id='note',label_box=dict(x=710,y=294,width=40,height=20),move_region=dict(x=500,y=275,width=170,height=60))
        plan=self.render(dict(show_visual=True,svg=svg,local_geometry=[self.axis(),layout]),problem_text='Place 2/7 and 4/5 from 0 to 1.')
        self.assertTrue(plan['needs_visual'],plan)
        root=ET.fromstring(plan['visual_data']['svg']);label=root.find(NS+'text');line=root.find(NS+'line')
        self.assertLess(float(label.get('x')),710)
        self.assertEqual(float(line.get('x2')),float(label.get('x')))
        self.assertIn('label_box_fit:note',plan['local_repair_actions'])

    def test_source_facts_reach_existing_repair_validation(self):
        from ai.visuals.tutor_visual_review import review_tutor_visual_candidate
        context={'base':{'reference_points':{'X':dict(x=1,y=1)}}}
        invalid={'show_visual':True,'svg':'invalid'}
        with patch('ai.visuals.tutor_visual_review.validate_visual_candidate',return_value={'needs_visual':False,'reason':'invalid'}) as validate, \
             patch('ai.visuals.tutor_visual_review._repair',return_value=invalid) as repair, \
             patch.dict('os.environ',{'OPENAI_API_KEY':'test'}):
            review_tutor_visual_candidate(invalid,reference_context=context)
        self.assertEqual(repair.call_count,1)
        self.assertEqual(validate.call_count,2)
        for call in validate.call_args_list:self.assertEqual(call.kwargs['reference_context'],context)

    def test_existing_repair_receives_the_completed_geometry_it_is_asked_to_fix(self):
        from ai.visuals.tutor_visual_review import review_tutor_visual_candidate
        raw=dict(show_visual=True,svg='<svg/>')
        completed=dict(needs_visual=True,visual_data={'svg':'<svg viewBox="0 0 200 100"><text x="199" y="30">Long label</text></svg>'},local_repair_diagnostics=[{'kind':'source_transform','status':'applied'}])
        with patch('ai.visuals.tutor_visual_review.validate_visual_candidate',return_value=completed),patch('ai.visuals.tutor_visual_review.presentation_issues',return_value=['text_out_of_bounds:label']),patch('ai.visuals.tutor_visual_review._repair',return_value=raw) as repair,patch.dict('os.environ',{'OPENAI_API_KEY':'test'}):
            review_tutor_visual_candidate(raw)
        self.assertEqual(repair.call_count,1)
        self.assertEqual(repair.call_args.args[0]['completed_svg'],completed['visual_data']['svg'])
        self.assertEqual(repair.call_args.args[0]['svg'],raw['svg'])

    def test_reviewed_source_copy_is_required_and_survives_wire_normalization(self):
        from ai.hints.tutor_chain import _tutor_response_format
        from ai.hints.tutor_chain import _normalize_tutor_visual_candidate
        points={'P':{'x':3,'y':9},'Q':{'x':82,'y':14},'R':{'x':31,'y':99}}
        schema=_tutor_response_format(reference_points=points)['json_schema']['schema']
        visual=schema['properties']['visual_output']['properties']
        self.assertEqual(visual['reference_transforms']['minItems'],1)
        fields=schema['$defs']['source_transform']['properties']['points']['items']['properties']
        self.assertEqual(fields['start']['enum'],['P','Q','R'])
        spec={'kind':'source_transform','target_id':'copy'}
        with patch('ai.visuals.visual_planner.record_svg_stages'):
            normalized=_normalize_tutor_visual_candidate({'show_visual':True,'svg':'<svg/>','reference_transforms':[spec],'local_geometry':[]})
        self.assertEqual(normalized['local_geometry'],[spec])

    def test_endpoint_annotations_are_not_duplicated_and_fit_without_moving_values(self):
        spec=self.axis(170)
        spec['inputs'] += [dict(value='0',label='0',fill='gray'),dict(value='1',label='1',fill='gray')]
        spec['label_positions']=[dict(x=220,y=60,anchor='middle',leader=True),dict(x=530,y=160,anchor='middle',leader=True),
                                 dict(x=20,y=90,anchor='middle',leader=False),dict(x=700,y=220,anchor='middle',leader=False)]
        plan=self.render(dict(show_visual=True,svg='<svg viewBox="0 0 720 420"><g id="axis"/></svg>',local_geometry=[spec]),
                         problem_text='Place 2/7 and 4/5 from 0 to 1.')
        self.assertTrue(plan['needs_visual'],plan)
        root=ET.fromstring(plan['visual_data']['svg']);texts=root.findall('.//'+NS+'text')
        self.assertEqual([n.text for n in texts].count('0'),1)
        self.assertEqual([n.text for n in texts].count('1'),1)
        for n in texts:self.assertGreaterEqual(float(n.get('y'))-16,70)

    def test_authored_path_layout_is_preserved_while_source_angles_are_exact(self):
        from ai.visuals.geometry_handoff import shape_vertices
        src={'P':dict(x=0,y=0),'Q':dict(x=100,y=0),'R':dict(x=20,y=-60)}
        spec=dict(kind='source_transform',target_id='piece',points=[dict(start=k,end=k,fraction=0) for k in src],attach=None)
        for outline in ['<polygon id="piece" points="200,300 280,300 250,220" fill="#d19431"/>',
                        '<path id="piece" d="M200 300 l80 0 -30 -80 z" fill="#d19431"/>']:
            svg='<svg viewBox="0 0 800 600">'+outline+'<circle cx="200" cy="300" r="3"/></svg>'
            out,_=apply_source_transforms(svg,[spec],src);root=ET.fromstring(out)
            points=shape_vertices(root[0]);original=[(p['x'],p['y']) for p in src.values()]
            ratios=[math.dist(points[i],points[(i+1)%3])/math.dist(original[i],original[(i+1)%3]) for i in range(3)]
            self.assertAlmostEqual(max(ratios),min(ratios),places=8)
            self.assertAlmostEqual(sum(p[0] for p in points)/3,730/3,places=8)
            self.assertAlmostEqual(float(root[1].get('cx')),points[0][0],places=8)
            self.assertAlmostEqual(float(root[1].get('cy')),points[0][1],places=8)
            self.assertEqual(root[0].get('fill'),'#d19431')

    def test_attached_copies_choose_opposite_sides_of_the_shared_edge(self):
        from ai.visuals.geometry_handoff import shape_vertices
        src={'P':dict(x=0,y=0),'Q':dict(x=100,y=0),'R':dict(x=30,y=60)}
        base=dict(kind='source_transform',points=[dict(start=k,end=k,fraction=0) for k in src])
        svg='<svg viewBox="0 0 800 600"><polygon id="one" points="300,300 400,300 330,360"/><polygon id="two" points="500,300 600,300 530,360"/></svg>'
        out,_=apply_source_transforms(svg,[dict(base,target_id='one',attach=None),dict(base,target_id='two',attach=dict(target_id='one',from_vertex=0,to_vertex=1))],src)
        root=ET.fromstring(out);a,b=[shape_vertices(n) for n in root]
        self.assertEqual(a[0],b[0]);self.assertEqual(a[1],b[1])
        self.assertGreater(a[2][1],300);self.assertLess(b[2][1],300)

    def test_authored_shared_corner_topology_and_interior_labels_survive_shape_correction(self):
        from ai.visuals.geometry_handoff import shape_vertices
        from ai.visuals.geometry_handoff import _interior_weights
        src={'P':dict(x=0,y=0),'Q':dict(x=200,y=0),'R':dict(x=70,y=-130)}
        def selected(a,b,c):return [dict(start=a,end=a,fraction=0),dict(start=a,end=b,fraction=.3),dict(start=a,end=c,fraction=.3)]
        specs=[dict(kind='source_transform',target_id=name,points=selected(*points),attach=None)
               for name,points in [('one','PQR'),('two','QRP'),('three','RPQ')]]
        svg='<svg viewBox="0 0 800 600"><polygon id="one" points="400,400 500,400 450,350"/><polygon id="two" points="400,400 450,350 350,350"/><polygon id="three" points="400,400 350,350 300,400"/><circle cx="400" cy="400" r="4"/><text x="445" y="390" font-size="12">p</text></svg>'
        out,_=apply_source_transforms(svg,specs,src);root=ET.fromstring(out)
        points=[shape_vertices(n) for n in list(root)[:3]]
        for p in points[1:]:self.assertLess(math.dist(p[0],points[0][0]),1e-8)
        for a,b in zip(points,points[1:]):
            v=(a[2][0]-a[0][0],a[2][1]-a[0][1]);w=(b[1][0]-b[0][0],b[1][1]-b[0][1])
            self.assertAlmostEqual(v[0]*w[1]-v[1]*w[0],0,places=6)
        v=(points[0][1][0]-points[0][0][0],points[0][1][1]-points[0][0][1])
        w=(points[2][2][0]-points[2][0][0],points[2][2][1]-points[2][0][1])
        self.assertAlmostEqual(v[0]*w[1]-v[1]*w[0],0,places=6)
        self.assertLess(v[0]*w[0]+v[1]*w[1],0)
        label=root[-1];center=(float(label.get('x'))+3.36,float(label.get('y'))-4.2)
        self.assertIsNotNone(_interior_weights(center,points[0]))
        self.assertAlmostEqual(float(root[-2].get('cx')),points[0][0][0],places=7)

    def test_populated_measurement_owner_preserves_axis_layout_and_external_connectors(self):
        spec=self.axis(170);spec['box']=dict(x=40,y=70,width=620,height=170)
        svg='<svg viewBox="0 0 720 420"><g id="axis" data-mathbridge-measure="axis_marks"><line x1="90" y1="150" x2="610" y2="150"/><line x1="238.571428571" y1="150" x2="238.571428571" y2="310" stroke="purple" id="connector"/></g><rect x="90" y="310" width="520" height="25" fill="orange"/></svg>'
        plan=self.render(dict(show_visual=True,svg=svg,local_geometry=[spec]),problem_text='Place 2/7 and 4/5 from 0 to 1.')
        self.assertTrue(plan['needs_visual'],plan)
        root=ET.fromstring(plan['visual_data']['svg']);axis=root.find(NS+'g');line=axis[0]
        self.assertEqual(float(line.get('x1')),90);self.assertEqual(float(line.get('x2')),610)
        self.assertEqual(len(root.findall(".//*[@id='connector']")),1)
        self.assertEqual(root.find(".//*[@id='connector']").get('stroke'),'purple')


if __name__=='__main__':unittest.main()
