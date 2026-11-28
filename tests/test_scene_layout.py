import copy
import json
import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET
from ai.visuals.scene_layout import prepare_scene, finish_scene, vertices, wire_schema
from ai.visuals.svg_arithmetic import apply_arithmetic
from ai.visuals.visual_planner import validate_visual_candidate
from ai.visuals.tutor_visual_review import review_tutor_visual_candidate


def scene():
    return {'version':1,'objects':[{'target_id':'construction','mobility':'translate','overlap_with':[]}],
        'labels':[{'target_id':'height','owner_id':'guide','kind':'edge','vertices':[0,1]}]}


def drawing(outline='polygon'):
    boundary = '<polygon id="shape" points="80,250 400,250 220,65" fill="#eef3ff" stroke="navy"/>' if outline=='polygon' else '<path id="shape" d="M80 250 H400 L220 65 Z" fill="#eef3ff" stroke="navy"/>'
    return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 360"><g id="construction">'+boundary+'<line id="guide" x1="220" y1="65" x2="220" y2="250" stroke="black"/><text id="height" x="233" y="160" font-size="18">5 units</text></g></svg>'


class SceneLayoutTests(unittest.TestCase):
    def render(self, svg=None, layout=None, descriptors=None):
        with patch('ai.visuals.visual_planner.record_svg_stages'),patch('langchain_openai.ChatOpenAI.invoke',side_effect=AssertionError('No extra LLM')):
            return validate_visual_candidate({'show_visual':True,'svg':svg or drawing(), 'scene_layout':layout or scene(),'local_geometry':descriptors or []})

    def test_real_pipeline_preserves_original_anchor_and_completed_geometry(self):
        svg=drawing().replace('x1="220"','x1="220" data-math-x1="240"').replace('x2="220"','x2="220" data-math-x2="240"')
        result=self.render(svg);self.assertTrue(result['needs_visual'],result)
        root=ET.fromstring(result['visual_data']['svg']);metadata=json.loads(root.get('data-scene-layout'))
        self.assertEqual(metadata['labels'][0]['original_anchor'],[[220.,65.],[220.,250.]])
        self.assertEqual(metadata['labels'][0]['anchor'],[[240.,65.],[240.,250.]])
        self.assertEqual(root.find(".//*[@id='height']").get('x'),'233')
        self.assertEqual(result['scene_layout_status'],'pending_browser_measurement')

    def test_equivalent_path_and_polygon_keep_identical_anchor_identity(self):
        spec=scene();spec['labels'][0].update(owner_id='shape',kind='angle',vertices=[0,2,1])
        a=self.render(drawing('polygon'),spec);b=self.render(drawing('path'),spec)
        self.assertTrue(a['needs_visual']);self.assertTrue(b['needs_visual'])
        ra,rb=[json.loads(ET.fromstring(p['visual_data']['svg']).get('data-scene-layout')) for p in (a,b)]
        self.assertEqual(ra,rb)

    def test_svg_group_transform_is_included_in_original_and_final_anchors(self):
        svg=drawing().replace('<g id="construction">','<g id="construction" transform="translate(17 29) rotate(90)">')
        a=self.render(svg);self.assertTrue(a['needs_visual'],a)
        s=json.loads(ET.fromstring(a['visual_data']['svg']).get('data-scene-layout'))
        self.assertAlmostEqual(s['labels'][0]['anchor'][0][0],-48)
        self.assertAlmostEqual(s['labels'][0]['anchor'][0][1],249)

    def test_two_position_writers_are_rejected_without_changing_svg(self):
        svg=drawing().replace('id="height"','id="height" data-math-x="240"')
        a=self.render(svg);self.assertFalse(a['needs_visual']);self.assertIn('two writers',a['scene_layout_failure'])
        b=self.render(descriptors=[{'kind':'label_box_fit','target_id':'height'}]);self.assertFalse(b['needs_visual']);self.assertIn('both write',b['scene_layout_failure'])

    def test_missing_owner_and_labels_do_not_fall_back_to_spatial_guess(self):
        for change in ('owner','label','nested','duplicate'):
            s=scene();svg=drawing()
            if change=='owner':s['labels'][0]['owner_id']='unknown'
            if change=='label':s['labels']=[]
            if change=='nested':s['objects'].append({'target_id':'child','mobility':'translate','overlap_with':[]});svg=svg.replace('<line','<g id="child"><line').replace('</g></svg>','</g></g></svg>')
            if change=='duplicate':svg=svg.replace('id="guide"','id="height"')
            self.assertFalse(self.render(svg,s)['needs_visual'],change)

    def test_math_cannot_reference_movable_text_or_another_object(self):
        svg=drawing().replace('x1="220"','x1="220" data-math-x1="height.x"')
        a=self.render(svg);self.assertFalse(a['needs_visual']);self.assertIn('movable text',a['scene_layout_failure'])
        svg=drawing().replace('</svg>','<g id="other"><circle id="point" cx="400" cy="250" r="5"/></g></svg>').replace('x1="220"','x1="220" data-math-x1="point.cx"')
        s=scene();s['objects'].append({'target_id':'other','mobility':'translate','overlap_with':[]})
        self.assertFalse(self.render(svg,s)['needs_visual'])

    def test_annotation_no_longer_disables_geometric_binding(self):
        svg=drawing().replace('<svg ','<svg data-math-title="Example" ').replace('x1="220"','x1="220" data-math-x1="200+40"')
        fixed,diag=apply_arithmetic(svg);self.assertEqual(ET.fromstring(fixed).find(".//*[@id='guide']").get('x1'),'240')
        self.assertEqual(diag[0]['status'],'applied')

    def test_invalid_declared_math_is_not_reported_as_verified_layout(self):
        svg=drawing().replace('x1="220"','x1="220" data-math-x1="missing+1"')
        result=self.render(svg);self.assertFalse(result['needs_visual'])
        self.assertEqual(result['local_repair_diagnostics'][0]['status'],'skipped')

    def test_review_never_retries_scene_layout_with_a_model(self):
        with patch.dict('os.environ',{'OPENAI_API_KEY':'unused'}),patch('ai.visuals.tutor_visual_review._repair',side_effect=AssertionError('No second writer')) as retry,patch('ai.visuals.visual_planner.record_svg_stages'):
            for svg in (drawing(),drawing().replace('id="height"','id="unowned"')):
                r=review_tutor_visual_candidate({'show_visual':True,'svg':svg,'scene_layout':scene()})
                self.assertEqual(r['visual_review']['repair_attempts'],0)
            retry.assert_not_called()

    def test_single_response_schema_and_normalization_carry_ownership(self):
        from ai.hints.tutor_chain import _tutor_response_format,_normalize_tutor_visual_candidate
        fmt=_tutor_response_format();schema=fmt['json_schema']['schema'];visual=schema['properties']['visual_output']
        self.assertEqual(visual['properties']['scene_layout'],wire_schema());self.assertIn('scene_layout',visual['required'])
        n=_normalize_tutor_visual_candidate({'show_visual':True,'svg':drawing(),'scene_layout':scene()});self.assertEqual(n['scene_layout'],scene())
        types={x['$ref'].rsplit('/',1)[-1] for x in visual['properties']['local_geometry']['items']['anyOf']}
        self.assertNotIn('label_box_fit',types);self.assertNotIn('object_slot_layout',types)

    def test_dependency_order_uses_final_shape_then_guide_then_consumer(self):
        svg=drawing().replace('id="shape"','id="shape" data-math-points="80,250 400,250 {180+60},65"')
        svg=svg.replace('</g></svg>','<line id="consumer" x1="0" y1="0" x2="30" y2="30" data-math-x1="guide.x2" data-math-y1="guide.y2"/></g></svg>')
        spec={'kind':'edge_alignment','target_id':'guide','polygon_id':'shape','edge_index':1}
        result=self.render(svg,descriptors=[spec]);self.assertTrue(result['needs_visual'],result)
        root=ET.fromstring(result['visual_data']['svg']);guide=root.find(".//*[@id='guide']");consumer=root.find(".//*[@id='consumer']")
        self.assertEqual(float(guide.get('x2')),240);self.assertEqual(float(consumer.get('x1')),240)
        self.assertEqual(float(consumer.get('y1')),65)
        order=next(d['order'] for d in result['local_repair_diagnostics'] if d['kind']=='scene_dependency_order')
        self.assertEqual(order,['shape','guide','consumer'])

    def test_cross_executor_cycle_and_duplicate_writer_are_rejected(self):
        spec={'kind':'edge_alignment','target_id':'guide','polygon_id':'shape','edge_index':1}
        for fragment in ['id="shape" data-math-points="80,250 400,250 {guide.x2},65"','id="shape"']:
            svg=drawing().replace('id="shape"',fragment)
            if fragment=='id="shape"':svg=svg.replace('id="guide"','id="guide" data-math-x2="300"')
            result=self.render(svg,descriptors=[spec]);self.assertFalse(result['needs_visual'],result)
            self.assertRegex(result['scene_layout_failure'],'cyclic|competing')

    def test_comparison_owners_share_one_completion(self):
        svg='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 360"><g id="construction">'
        specs=[]
        for name,cx,r in [('a',180,70),('b',480,70)]:
            svg+=f'<g id="{name}"><circle cx="{cx}" cy="160" r="{r}" fill="white" stroke="navy"/><path d="M {cx} 160 L {cx} {160-r} A {r} {r} 0 0 1 {cx} {160+r} Z" fill="orange" stroke="navy"/></g>'
            specs.append(dict(kind='fraction_circle',target_id=name,numerator=2,denominator=3,cx=cx,cy=160,r=r,fill='orange',comparison_id='same-whole'))
        svg+='</g></svg>';s=scene();s['labels']=[]
        result=self.render(svg,s,specs);self.assertTrue(result['needs_visual'],result)
        root=ET.fromstring(result['visual_data']['svg']);circles=root.findall('.//{http://www.w3.org/2000/svg}circle')
        self.assertEqual([float(c.get('r')) for c in circles],[70,70])

    def test_value_and_unit_can_remain_one_owned_annotation(self):
        svg=drawing().replace('<text id="height"','<g id="annotation"><text id="height"').replace('</text>','</text><text x="233" y="183">height</text></g>')
        s=scene();s['labels'][0].update(target_id='annotation',kind='outside',owner_id='shape',vertices=[])
        result=self.render(svg,s);self.assertTrue(result['needs_visual'],result)

    def test_legacy_svg_is_explicitly_unverified_and_preserved(self):
        with patch('ai.visuals.visual_planner.record_svg_stages'):
            r=validate_visual_candidate({'show_visual':True,'svg':drawing()})
        self.assertTrue(r['needs_visual']);self.assertEqual(r['scene_layout_status'],'unverified_legacy')
        self.assertNotIn('data-scene-layout',r['visual_data']['svg'])

if __name__=='__main__':unittest.main()
