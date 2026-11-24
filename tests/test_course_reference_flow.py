import base64
import unittest
from unittest.mock import patch
from ai.visuals.course_reference_flow import FLOW
from ai.visuals.course_reference_flow import course_reference_flow_enabled
from ai.visuals.course_reference_flow import course_original_reference
from ai.visuals.course_reference_flow import original_was_shown
from ai.visuals.course_reference_flow import course_reference_plan
from ai.visuals.course_reference_flow import raster_reference_images
from ai.hints.tutor_chain import _build_messages

SVG='<svg viewBox="0 0 760 420"><polygon points="100,300 600,300 400,90"/></svg>'
ORIGINAL={'needs_visual':True,'visual_type':'llm_svg','visual_id':'course-original',
          'source_resolver':'task_asset','visual_data':{'svg':SVG,'caption':'Original'},
          'quality_gate':{'passed':True}}
TASK={'source_task_id':'same-task','task_spec':{'visual_flow':FLOW}}
HISTORY=[{'svg':SVG,'visual_id':'course-original','source_resolver':'task_asset'}]

class CourseReferenceFlowTests(unittest.TestCase):
    def test_flow_is_explicitly_opted_in_and_first_image_is_never_model_svg(self):
        self.assertFalse(course_reference_flow_enabled({'source_task_id':'topic1'}))
        self.assertTrue(course_reference_flow_enabled(TASK))
        with patch('ai.visuals.tutor_visual_review.review_tutor_visual_candidate') as model:
            result=course_reference_plan(TASK,ORIGINAL,[],{'show_visual':True,'svg':'invented'})
        self.assertEqual(result['visual_data'],ORIGINAL['visual_data']);model.assert_not_called()

    def test_missing_original_does_not_create_a_new_first_image(self):
        with patch('ai.visuals.tutor_visual_review.review_tutor_visual_candidate') as model:
            result=course_reference_plan(TASK,{},HISTORY,{'show_visual':True,'svg':SVG})
        self.assertFalse(result['needs_visual']);model.assert_not_called()
        self.assertFalse(original_was_shown(ORIGINAL,[{**HISTORY[0],'visual_id':'other-task'}]))

    def test_third_drawing_keeps_original_base_and_current_variant_separate(self):
        history=HISTORY+[{'svg':'<svg><circle/></svg>','visual_summary':'Second view'}]
        context,images=course_original_reference(TASK,ORIGINAL,history)
        self.assertEqual(context['base']['svg'],SVG)
        self.assertEqual(context['current']['svg'],history[-1]['svg'])
        self.assertEqual(context['base']['source_task_id'],'same-task')
        with patch('ai.visuals.tutor_visual_review.review_tutor_visual_candidate',return_value={
            'needs_visual':True,'visual_type':'llm_svg','visual_data':{'svg':'third'}}) as review:
            result=course_reference_plan(TASK,ORIGINAL,history,{'show_visual':True,'svg':'third'})
        self.assertEqual(result['course_reference_visual_id'],'course-original')
        self.assertEqual(review.call_args.kwargs['reference_context']['base']['svg'],SVG)

    def test_reviewed_source_facts_stay_pinned_when_a_later_variant_has_different_facts(self):
        constraints=['Source set 1 keeps c longer than b, and b longer than a.']
        original={**ORIGINAL,'contract':{'metadata':{'reference_constraints':constraints}}}
        context,_=course_original_reference(TASK,original,HISTORY+[{'reference_constraints':['wrong replacement']}])
        self.assertEqual(context['base']['reference_constraints'],constraints)
        self.assertEqual(context['base']['visual_id'],'course-original')

    def test_rejected_variant_returns_original_without_free_drawing_fallback(self):
        with patch('ai.visuals.tutor_visual_review.review_tutor_visual_candidate',return_value={'needs_visual':False}):
            result=course_reference_plan(TASK,ORIGINAL,HISTORY,{})
        self.assertEqual(result['visual_data']['svg'],SVG)
        self.assertTrue(result['visual_contract_attached'])

    def test_duplicate_model_polygon_cannot_overlay_the_locally_built_triangle(self):
        from ai.visuals.course_reference_flow import triangle_handoff_issues
        raw={'svg':'<svg><polygon points="100,100 200,100 150,200"/><g id="owned"/></svg>',
             'local_geometry':[{'kind':'triangle_marks','target_id':'owned',
              'vertices':[{'x':100,'y':100},{'x':200,'y':100},{'x':150,'y':200}]}]}
        self.assertTrue(triangle_handoff_issues(raw))
        raw['svg']='<svg><g id="owned"/></svg>'
        self.assertEqual(triangle_handoff_issues(raw),[])

    def test_embedded_raster_is_sent_as_an_actual_image_not_dropped_by_text_limit(self):
        url='data:image/png;base64,'+base64.b64encode(b'png bytes'*10000).decode()
        original={**ORIGINAL,'visual_data':{'svg':'<svg><image href="'+url+'"/></svg>'}}
        context,images=course_original_reference(TASK,original,HISTORY)
        self.assertEqual(images,[url]);self.assertNotIn('svg',context['base'])
        self.assertEqual(raster_reference_images('<svg><image href="https://example.com/a.png"/></svg>'),[])
        messages=_build_messages(user_message='Show another way',history=[],curriculum_context='',
            hint_level=0,contextualization_context='',response_language='English',runtime_mode='course_task',
            support_request_context={'course_reference_visual_flow':True,
                'course_reference_variant_enabled':True,'course_mode_visual_svg_enabled':True,
                'free_mode_visual_svg_requested':True,'free_mode_visual_reference':context,
                'course_reference_images':images})
        self.assertEqual(messages[-1].content[1]['image_url']['url'],url)
        self.assertNotIn(url,messages[0].content)
        self.assertIn('pinned course original',messages[0].content)

    def test_conflicting_edge_overlay_is_rejected_but_separate_legend_is_allowed(self):
        from ai.visuals.course_reference_flow import triangle_handoff_issues
        spec={'kind':'triangle_marks','target_id':'owned',
              'vertices':[{'x':270,'y':105},{'x':150,'y':260},{'x':390,'y':260}]}
        raw={'svg':'<svg><g id="owned"/><line x1="150" y1="125" x2="150" y2="245"/>'
                    '<line x1="385" y1="245" x2="175" y2="125"/></svg>',
             'local_geometry':[spec]}
        self.assertTrue(triangle_handoff_issues(raw))
        raw['svg']='<svg><g id="owned"/><line x1="495" y1="143" x2="525" y2="143"/></svg>'
        self.assertEqual(triangle_handoff_issues(raw),[])

    def test_overlapping_course_variant_retains_original_even_after_partial_improvement(self):
        reviewed={'needs_visual':True,'visual_data':{'svg':'bad-layout'},
                  'visual_review':{'remaining_issues':['text_overlap:C|via C']}}
        with patch('ai.visuals.tutor_visual_review.review_tutor_visual_candidate',return_value=reviewed):
            result=course_reference_plan(TASK,ORIGINAL,HISTORY,{})
        self.assertEqual(result['visual_data']['svg'],SVG)

    def test_semantically_wrong_variant_retains_original(self):
        with patch('ai.visuals.tutor_visual_review.review_tutor_visual_candidate',return_value={
                'needs_visual':True,'visual_data':{'svg':'missing-edge'}}), \
             patch('ai.visuals.course_reference_flow.reference_variant_semantic_issues',return_value=['Missing source edge.']):
            result=course_reference_plan(TASK,ORIGINAL,HISTORY,{})
        self.assertEqual(result['visual_data']['svg'],SVG)
        self.assertEqual(result['reference_semantic_issues'],['Missing source edge.'])
        from ui.student import _hint_for_selected_visual
        self.assertNotIn('new red edge',_hint_for_selected_visual('The new red edge...',{},result))
        self.assertEqual(_hint_for_selected_visual('Validated answer feedback',{'is_answer_attempt':True},result),
                         'Validated answer feedback')

    def test_raster_reading_is_explicit_and_does_not_modify_source_svg(self):
        from ui.student import _render_svg
        with patch('ui.student.components.html') as html,patch('ai.visuals.visual_planner.record_svg_stages'):
            _render_svg(SVG)
            self.assertNotIn('data-mathbridge-raster-reading="true"',html.call_args.args[0])
            _render_svg(SVG,raster_reading=True)
            self.assertIn('data-mathbridge-raster-reading="true"',html.call_args.args[0])
        self.assertNotIn('data-mathbridge-raster-reading',SVG)

class CourseReferenceIntegrationTests(unittest.TestCase):
    def test_two_course_requests_show_original_then_referenced_tutor_variant(self):
        from streamlit.testing.v1 import AppTest
        task={**TASK,'micro_skill_id':'unit-skill','canonical_title':'Triangle reference',
              'task_spec':{**TASK['task_spec'],'student_prompt':'Describe a triangle.'},
              'visuals':[{'visual_id':'course-original'}]}
        script="""
import streamlit as st
from ui import student as s
s._init_state()
st.session_state.active_student_id='unit-test'
st.session_state.course_mode=True
st.session_state.active_source_task_payload=TASK
st.session_state.active_source_task_id=TASK['source_task_id']
st.session_state.active_source_task_micro_skill_id=TASK['micro_skill_id']
st.session_state.current_problem_text='Describe a triangle.'
if not st.session_state.get('ran'):
 st.session_state.ran=True
 s._reply('Please show a picture.',student_record={'name':'Test','grade_level':'6'})
if st.button('Next'):
 s._reply('Please draw another picture.',student_record={'name':'Test','grade_level':'6'})
""".replace('TASK',repr(task))
        contexts=[]
        variant='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 760 420"><polygon points="160,300 500,300 300,80"/></svg>'
        def tutor(user_message,history,support_request_context=None):
            contexts.append(support_request_context)
            return {'answer':'Use the diagram to describe the triangle.','is_answer_attempt':False,
                    'student_intent':'visual_support','tutor_visual_output':{'show_visual':True,'svg':variant}},{}
        with patch('ui.student.get_tutor_response_payload_with_context',side_effect=tutor) as model, \
             patch('ui.student._task_presentation_visual_plan',return_value=ORIGINAL), \
             patch('ui.student.plan_visual') as extra, \
             patch('ui.student.load_student',return_value={'name':'Test','grade_level':'6'}), \
             patch('ui.student.extract_signals',return_value={}), \
             patch('ui.student.update_signals'), \
             patch('ui.student._auto_update_learning_record'), \
             patch('ui.student._save_student_session_state'), \
             patch('ui.student.record_source_task_answer_evidence'), \
             patch('ui.student.course_tutor_svg_allowed',return_value=False), \
             patch('ai.visuals.visual_planner.record_svg_stages'):
            model.__signature__=__import__('inspect').signature(tutor)
            app=AppTest.from_string(script).run(timeout=20)
            app.button[0].click().run(timeout=20)
            with patch('ai.visuals.course_reference_flow.reference_variant_semantic_issues',return_value=['Wrong source geometry.']):
                app.button[0].click().run(timeout=20)
        self.assertFalse(app.exception)
        replies=[m for m in app.session_state['chat_history'] if m.get('role')=='assistant']
        self.assertEqual(replies[0]['visual_data']['svg'],SVG)
        self.assertIn('160,300 500,300 300,80',replies[1]['visual_data']['svg'])
        self.assertEqual(replies[-1]['visual_data']['svg'],SVG)
        self.assertEqual(replies[-1]['content'],
                         'Here is the course diagram. Use its given labels and relationships to explore the activity.')
        self.assertFalse(contexts[0]['course_reference_variant_enabled'])
        self.assertTrue(contexts[1]['course_reference_variant_enabled'])
        self.assertEqual(contexts[1]['free_mode_visual_reference']['base']['visual_id'],'course-original')
        extra.assert_not_called()

if __name__=='__main__':unittest.main()
