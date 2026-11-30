import contextlib
import copy
import io
import json
import math
from pathlib import Path
import unittest
from unittest.mock import Mock, patch
from xml.etree import ElementTree as ET

from ai.evidence_contract import free_attempt_state, free_retry_focus
from ai.hints.tutor_chain import get_tutor_response_payload_with_context, _tutor_response_format
from ai.visuals.visual_planner import validate_visual_candidate
from memory.student_memory import get_context_profile, update_context_profile


FIXTURES = {r['case']: r['payload'] for r in json.loads(
    (Path(__file__).parent / 'fixtures/contexture_handoff_live.json').read_text())}


class PreferenceTests(unittest.TestCase):
    def test_missing_legacy_profile_and_explicit_empty_are_distinct(self):
        default = get_context_profile({})
        self.assertTrue(default['interests'])
        self.assertEqual(default['personalization_mode'], 'use_interests')
        for mode in [None, 'original']:
            raw = {'interests': []}
            if mode: raw['personalization_mode'] = mode
            profile = get_context_profile({'context_profile': raw})
            self.assertEqual(profile['interests'], [])
            self.assertEqual(profile['personalization_mode'], 'original')
            self.assertEqual(profile, get_context_profile({'context_profile': profile}))

    def test_save_clear_reload_and_restore_preserve_language(self):
        student = {'context_profile': {'interests': ['Music'],
                                      'learner': {'language_preference': 'English/Chinese'}}}
        desired = get_context_profile(student)
        desired.update(interests=[], personalization_mode='original')
        with patch('memory.student_memory.load_student', return_value=student), patch('memory.student_memory._write') as write:
            cleared = update_context_profile('test-only', desired)
        write.assert_called_once()
        reloaded = get_context_profile(cleared)
        self.assertEqual(reloaded['interests'], [])
        self.assertEqual(reloaded['personalization_mode'], 'original')
        self.assertEqual(reloaded['learner']['language_preference'], 'English/Chinese')
        reloaded.update(interests=['Shopping'], personalization_mode='use_interests')
        with patch('memory.student_memory.load_student', return_value=cleared), patch('memory.student_memory._write'):
            restored = update_context_profile('test-only', reloaded)
        self.assertEqual(get_context_profile(restored)['interests'], ['Shopping'])


class GeometryOwnershipTests(unittest.TestCase):
    def render(self, payload):
        with patch('ai.visuals.visual_planner.record_svg_stages'), \
             patch('langchain_openai.ChatOpenAI.invoke', side_effect=AssertionError('No new model call')), \
             contextlib.redirect_stdout(io.StringIO()):
            return validate_visual_candidate(payload)

    def root(self, payload):
        result = self.render(payload)
        self.assertTrue(result['needs_visual'], result)
        return ET.fromstring(result['visual_data']['svg'])

    def test_original_count_and_labels_survive_single_coordinate_owner(self):
        root = self.root(FIXTURES['C1'])
        self.assertEqual(len(root.findall('.//{*}circle')), 24)
        self.assertEqual(root.find('.//*[@id="c24"]').get('cx'), '240')
        self.assertEqual(len(root.findall('.//{*}text')), 9)
        self.assertIsNone(root.find('.//*[@id="c24"]').get('data-math-cx'))

    def test_fraction_rows_require_complete_scope_and_keep_cell_ids(self):
        bad = self.render(FIXTURES['C2'])
        self.assertFalse(bad['needs_visual'])
        self.assertIn('rows exceed', bad['reason'])
        supplied = copy.deepcopy(FIXTURES['C2'])
        supplied['local_geometry'][0]['row_target_ids'] = ['barA', 'barB']
        root = self.root(supplied)
        for group, count, filled in [('barA', 5, 3), ('barB', 3, 2)]:
            cells = root.find('.//*[@id="'+group+'"]').findall('.//{*}rect')
            self.assertEqual(len(cells), count)
            self.assertEqual(sum(c.get('fill') != '#FFFFFF' for c in cells), filled)
            self.assertAlmostEqual(sum(float(c.get('width')) for c in cells), 420)
        self.assertIsNotNone(root.find('.//*[@id="a1"]'))
        self.assertIsNotNone(root.find('.//*[@id="b1"]'))

    def test_merged_fraction_paint_can_change_topology_without_losing_row_labels(self):
        root = self.root(FIXTURES['C8'])
        for row,count in [('fraction8',8),('fraction4',4)]:
            group = root.find('.//*[@id="'+row+'"]')
            self.assertEqual(len(group.findall('.//{*}rect')), count)
            self.assertEqual(len(group.findall('.//{*}text')), 2)

    def test_nested_collection_caption_is_not_inside_an_individual_cell(self):
        root=self.root(FIXTURES['C8_collection_caption'])
        for text,y in [('5 of 8 equal parts',176),('3 of 4 equal parts',304)]:
            label=next(n for n in root.findall('.//{*}text') if n.text==text)
            self.assertEqual(label.get('data-label-kind'),'fixed')
            self.assertEqual(float(label.get('x')),390)
            self.assertEqual(float(label.get('y')),y)

    def test_single_edge_identity_is_intrinsic_but_polygon_edge_is_ambiguous(self):
        payload=copy.deepcopy(FIXTURES['C9_single_edge'])
        root=self.root(payload)
        label=next(n for n in root.findall('.//{*}text') if n.text=='90 kilometers total')
        self.assertEqual(label.get('data-label-vertices'),'0')
        owner=root.find('.//*[@id="'+label.get('data-label-owner')+'"]')
        self.assertEqual((float(owner.get('cx')),float(owner.get('cy'))),(360,235))
        payload['svg']=payload['svg'].replace('<line id="total_line" x1="150" y1="235" x2="570" y2="235"',
            '<rect id="total_line" x="150" y="235" width="420" height="20"')
        self.assertFalse(self.render(payload)['needs_visual'])

    def test_explicit_rows_do_not_require_a_redundant_aggregate_svg_owner(self):
        payload=copy.deepcopy(FIXTURES['C2_explicit_rows'])
        root=self.root(payload)
        for name,count in [('barA',5),('barB',3)]:
            self.assertEqual(len(root.find('.//*[@id="'+name+'"]').findall('.//{*}rect')),count)
        payload['local_geometry'][0]['row_target_ids'][1]='missing_row'
        self.assertFalse(self.render(payload)['needs_visual'])

    def test_countable_marker_does_not_infer_a_second_writer_for_owned_rows(self):
        result=self.render(FIXTURES['C2_grid_marker'])
        self.assertTrue(result['needs_visual'],result)
        root=ET.fromstring(result['visual_data']['svg'])
        for name,count,fill in [('leftBar',5,'#55b7e8'),('rightBar',3,'#f39c6b')]:
            cells=root.find('.//*[@id="'+name+'"]').findall('.//{*}rect')
            self.assertEqual(len(cells),count)
            self.assertAlmostEqual(sum(float(n.get('width')) for n in cells),300)
            self.assertEqual(sum(n.get('fill')==fill for n in cells),3 if count==5 else 2)

    def test_ratio_parts_keep_horizontal_or_gapped_arrangement_and_identity(self):
        for name in ['C7', 'C10']:
            with self.subTest(case=name):
                original = ET.fromstring(FIXTURES[name]['svg'])
                root = self.root(FIXTURES[name])
                for cell in original.findall('.//{*}rect[@id]'):
                    after = root.find('.//*[@id="'+cell.get('id')+'"]')
                    for attr in ['x','y','width','height','fill','rx','stroke']:
                        self.assertEqual(after.get(attr),cell.get(attr))

    def test_dimension_group_label_reads_the_unique_incident_segment(self):
        payload=copy.deepcopy(FIXTURES['C7_dimension_group'])
        root=self.root(payload)
        label=next(n for n in root.findall('.//{*}text') if n.text=='one repeat = 5 beats')
        anchor=root.find('.//*[@id="'+label.get('data-label-owner')+'"]')
        self.assertEqual((float(anchor.get('cx')),float(anchor.get('cy'))),(225,210))
        for group,count in [('lowRow',3),('highRow',2)]:
            cells=root.find('.//*[@id="'+group+'"]').findall('.//{*}rect')
            self.assertEqual(len(cells),1)
            self.assertAlmostEqual(float(cells[0].get('width')),count*42)
        malformed=ET.fromstring(payload['svg'])
        lines=malformed.find('.//*[@id="totalBand"]').findall('{*}line')
        lines[-1].set('x1','400');lines[-1].set('x2','400')
        payload['svg']=ET.tostring(malformed,encoding='unicode')
        self.assertFalse(self.render(payload)['needs_visual'])

    def test_original_coordinate_normalization_precedes_scene_validation(self):
        payload=copy.deepcopy(FIXTURES['C7_coordinate_words'])
        root=self.root(payload)
        total=next(n for n in root.findall('.//{*}text') if n.text=='Total beats in the problem: 20')
        self.assertEqual(float(total.get('y')),70)
        payload['svg']=payload['svg'].replace(' seventy','seventy-ish')
        self.assertFalse(self.render(payload)['needs_visual'])

    def test_independently_named_foot_is_oriented_before_constraint_solving(self):
        root = self.root(FIXTURES['C4'])
        line = root.find('.//*[@id="height_guide"]')
        base = root.find('.//*[@id="base_edge"]')
        height = abs(float(line.get('y2'))-float(line.get('y1')))
        length = abs(float(base.get('x2'))-float(base.get('x1')))
        self.assertAlmostEqual(height/length,7/12)
        self.assertEqual(line.get('y2'),base.get('y1'))
        points = root.find('.//*[@id="flag_triangle"]').get('points')
        self.assertIn(line.get('x1')+','+line.get('y1'),points)

    def test_angle_glyphs_are_unique_and_consume_final_vertices(self):
        root = self.root(FIXTURES['C5'])
        marks = root.findall('.//{*}path')
        self.assertEqual(len(marks),2)
        self.assertEqual({n.get('stroke') for n in marks},{'#E67E22','#27AE60'})
        points=[tuple(map(float,p.split(','))) for p in root.find('.//*[@id="pqr_shape"]').get('points').split()]
        for i,mark in enumerate(marks):
            start=tuple(map(float,mark.get('d').split()[1:3]))
            self.assertLessEqual(math.dist(start,points[i]),30.001)

    def test_untyped_polygon_arrow_is_rejected_and_typed_delta_owns_both_ends(self):
        bad = self.render(FIXTURES['C3'])
        self.assertFalse(bad['needs_visual'])
        self.assertIn('no numeric relationship',bad['reason'])
        for delta in [6,4,-1]:
            with self.subTest(delta=delta):
                supplied=copy.deepcopy(FIXTURES['C3'])
                supplied['local_geometry']=[{'kind':'axis_displacement','target_id':'moveArrow',
                    'axis_id':'axis','start_id':'startPoint','delta':delta}]
                root=self.root(supplied)
                line=root.find('.//*[@id="moveArrow"]')
                self.assertEqual(float(line.get('x1')),150)
                self.assertEqual(float(line.get('x2')),150+70*delta)
                head=root.find('.//*[@id="moveGuide"]/{*}polygon')
                self.assertEqual(tuple(map(float,head.get('points').split()[0].split(','))),
                                 (150+70*delta,125))

    def test_same_response_schema_exposes_identity_and_numeric_relations(self):
        schema=_tutor_response_format()['json_schema']['schema']
        defs=schema['$defs']
        self.assertIn('row_target_ids',defs['fraction_bars']['required'])
        self.assertIn('row_target_ids',defs['ratio_tape']['required'])
        self.assertIn('delta',defs['axis_displacement']['required'])
        visual=schema['properties']['visual_output']
        example=visual['properties']['example']['anyOf'][1]
        self.assertIn('local_geometry',example['required'])
        self.assertEqual(example['properties']['local_geometry'],visual['properties']['local_geometry'])
        def validate_refs(node):
            if isinstance(node,dict):
                if '$ref' in node:self.assertEqual(set(node),{'$ref'})
                for child in node.values():validate_refs(child)
            elif isinstance(node,list):
                for child in node:validate_refs(child)
        validate_refs(schema)

    def test_curved_displacement_consumes_the_same_numeric_relation(self):
        from ai.visuals.scene_contract import axis_path
        payload=copy.deepcopy(FIXTURES['C3_curve'])
        self.assertFalse(self.render(payload)['needs_visual'])
        for delta in [6,4,-1]:
            supplied=copy.deepcopy(payload)
            supplied['local_geometry'].append({'kind':'axis_displacement','target_id':'movementGuide',
                'axis_id':'axis','start_id':'startPoint','delta':delta})
            root=self.root(supplied);guide=root.find('.//*[@id="movementGuide"]')
            commands=axis_path(guide);start=commands[0][1][0];end=commands[-1][1][-1]
            self.assertAlmostEqual(start[0],150)
            self.assertAlmostEqual(end[0],150+70*delta)
            self.assertEqual(start[1],135);self.assertEqual(end[1],135)
            self.assertEqual(commands[1][1][0][1],105)
            self.assertEqual(guide.get('stroke-dasharray'),'8 6')
            label=next(n for n in root.findall('.//{*}text') if n.text=='move up 6 floors')
            anchor=root.find('.//*[@id="'+label.get('data-label-owner')+'"]')
            self.assertAlmostEqual(float(anchor.get('cy')),112.5)
            self.assertAlmostEqual(float(anchor.get('cx')),150+35*delta)

    def test_numeric_marker_tip_is_the_attachment_without_mutating_shared_definition(self):
        for tip in [(10,4),(18,7)]:
            payload=copy.deepcopy(FIXTURES['C3_curve'])
            root=ET.fromstring(payload['svg']);ns='{http://www.w3.org/2000/svg}'
            defs=ET.SubElement(root,ns+'defs')
            marker=ET.SubElement(defs,ns+'marker',{'id':'sharedArrow','refX':'8','refY':'4',
                'markerWidth':'20','markerHeight':'14','orient':'auto'})
            ET.SubElement(marker,ns+'path',{'d':f'M 0,0 L {tip[0]},{tip[1]} L 0,{2*tip[1]} Z','fill':'#2864bb'})
            root.find('.//*[@id="movementGuide"]').set('marker-end','url(#sharedArrow)')
            payload['svg']=ET.tostring(root,encoding='unicode')
            payload['local_geometry'].append({'kind':'axis_displacement','target_id':'movementGuide',
                'axis_id':'axis','start_id':'startPoint','delta':6})
            result=self.root(payload)
            owned_id=result.find('.//*[@id="movementGuide"]').get('marker-end')[5:-1]
            owned=result.find('.//*[@id="'+owned_id+'"]')
            self.assertEqual((float(owned.get('refX')),float(owned.get('refY'))),tip)
            self.assertEqual(result.find('.//*[@id="sharedArrow"]').get('refX'),'8')
            self.assertEqual(owned.find('.//{*}path').get('fill'),'#2864bb')


class FollowupTests(unittest.TestCase):
    def test_original_task_identity_exists_before_generation_and_survives_paraphrase(self):
        problem='A ratio is 4 to 3 with 35 objects in total. Find both quantities.'
        wire=json.dumps({'free_turn':{'action':'help','parts':['Find the two amounts'],
             'updates':[],'next_focus':{'kind':'step','part':1}},'answer':{'question':{'en':'How many units are there?'}},
             'visual_output':{},'student_intent':'request_hint','subject_domain':'math'})
        with patch('ai.hints.tutor_chain.ChatOpenAI') as model, patch('ai.hints.tutor_chain.textbook_hint_references',return_value=[]):
            model.return_value.invoke.return_value=Mock(content=wire,response_metadata={})
            payload,_=get_tutor_response_payload_with_context(problem,[],response_language='English',
                current_problem_text=problem,support_request_context={'free_grading':{'opening':True}})
            invocation=model.return_value.invoke.call_args
        self.assertEqual([p['prompt'] for p in payload['free_grade_state']['parts']],[problem])
        props=invocation.kwargs['response_format']['json_schema']['schema']['properties']['free_turn']['anyOf'][0]['properties']
        self.assertEqual(props['updates']['items']['properties']['part']['enum'],[1])
        self.assertEqual(props['updates']['maxItems'],1)
        self.assertEqual(props['parts']['maxItems'],0)
        state,_=free_attempt_state('1. Find the first quantity. 2. Find the second quantity.',{}, {},'',opening=True)
        self.assertEqual(len(state['parts']),2)

    def test_scaffold_number_does_not_override_an_explicit_original_answer(self):
        problem='A ratio is 4 to 3 and the total is 35. Find both quantities.'
        previous={'problem':problem,'parts':[{'prompt':problem,'status':'missing','literal_task':False}],
                  'focus':{'kind':'step','part':1}}
        text='4 + 3 = 7 units. The first quantity is 20 and the second is 15.'
        report={'action':'answer',
                'updates':[{'part':1,'quote':'The first quantity is 20 and the second is 15.','verdict':'correct'}]}
        local={'handled':True,'correct':False,'student_value':4,'expected_value':7}
        wire=json.dumps({'free_turn':report,'answer':{'explanation':{'en':'Both quantities satisfy the original ratio and total.'}},
                         'visual_output':{},'student_intent':'answer_attempt','subject_domain':'math'})
        with patch('ai.hints.tutor_chain.ChatOpenAI') as model, patch('ai.hints.tutor_chain.textbook_hint_references',return_value=[]):
            model.return_value.invoke.return_value=Mock(content=wire,response_metadata={})
            payload,_=get_tutor_response_payload_with_context(text,[],response_language='English',
                current_problem_text=problem,support_request_context={'free_grading':{'previous':previous}},
                scaffold_validation=local)
            model.return_value.invoke.assert_called_once()
        self.assertEqual(payload['free_grade_outcome'],'complete')
        self.assertTrue(payload['turn_complete'])
        ungrounded={**report,'updates':[{'part':1,'quote':'invented answer','verdict':'correct'}]}
        _,outcome=free_attempt_state(problem,previous,ungrounded,text,step_validation=local)
        self.assertEqual(outcome,'clarify')
        report={'action':'step','step_verdict':'correct'}
        state,outcome=free_attempt_state(problem,previous,report,'4 plus 3 gives 7 units.',step_validation=local)
        self.assertEqual(outcome,'step');self.assertEqual(state['step_status'],'correct')
        state,outcome=free_attempt_state(problem,previous,report,'4',step_validation=local)
        self.assertEqual(outcome,'step');self.assertEqual(state['step_status'],'incorrect')

    def test_correct_intermediate_step_keeps_next_teaching_and_then_completes(self):
        problem='A pattern has 4 low beats for every 3 high beats and 35 beats altogether. Find the low beats.'
        previous={'problem':problem,'parts':[{'prompt':problem,'status':'missing','literal_task':False}],
                  'focus':{'kind':'step','part':1}}
        report={'action':'step','parts':[problem],'step_verdict':'correct','updates':[],
                'next_focus':{'kind':'step','part':1,'asked_calculation':'35/7'}}
        sections={'explanation':{'en':'Seven beats per group is correct. Use the original total of 35 beats to count groups.'},
                  'question':{'en':'What is 35 divided by 7?'}}
        wire=json.dumps({'free_turn':report,'answer':sections,'visual_output':{},
                         'student_intent':'answer_attempt','subject_domain':'math'})
        with patch('ai.hints.tutor_chain.ChatOpenAI') as model, patch('ai.hints.tutor_chain.textbook_hint_references',return_value=[]):
            model.return_value.invoke.return_value=Mock(content=wire,response_metadata={})
            payload,_=get_tutor_response_payload_with_context('One group has 7 beats. What next?',[],
                response_language='English',current_problem_text=problem,
                support_request_context={'free_grading':{'previous':previous}})
            model.return_value.invoke.assert_called_once()
        self.assertEqual(payload['free_grade_outcome'],'step')
        self.assertIn('35 divided by 7',payload['answer'])
        self.assertFalse(payload['turn_complete'])
        self.assertEqual(payload['free_grade_state']['parts'][0]['status'],'missing')
        state,outcome=free_attempt_state(problem,payload['free_grade_state'],{
            'action':'answer','final_target_quote':'low beats','updates':[{'part':1,'quote':'20','verdict':'correct'}]},
            'There are 20 low beats.')
        self.assertEqual(outcome,'complete')

    def test_step_help_is_usable_but_a_conflicting_verdict_is_not(self):
        state={'parts':[{'status':'missing'}],'focus':{'kind':'part','part':1},'step_status':'correct'}
        report={'action':'help','next_focus':{'kind':'step','part':1},'retry_text':'Use the remaining given total.'}
        self.assertEqual(free_retry_focus(state,'step',report,'What next?'),report['next_focus'])
        report.update(action='step',step_verdict='incorrect')
        self.assertFalse(free_retry_focus(state,'step',report,'What next?'))


if __name__ == '__main__':
    unittest.main()
