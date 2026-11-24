import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest
from ai.visuals.student_visual_bridge_v1_1 import course_tutor_svg_allowed
from ai.visuals.student_visual_bridge_v1_1 import reusable_course_visual
from ai.hints.tutor_chain import _build_messages


class CourseTutorSvgTests(unittest.TestCase):
    def test_only_courses_without_authored_visual_use_tutor_svg(self):
        self.assertFalse(course_tutor_svg_allowed(None))
        self.assertTrue(course_tutor_svg_allowed({'visuals': []}))
        self.assertFalse(course_tutor_svg_allowed({'visuals': [{
            'visual_id': 'approved', 'visual_contract': {
                'visual_id': 'approved',
                'representation': {'renderer': 'fraction_bar', 'parameters': {}},
            },
        }]}))

    def test_course_prompt_enables_same_response_svg_only_when_allowed(self):
        def prompt(context):
            messages = _build_messages(
                user_message='Can you give me a picture?', history=[],
                curriculum_context='', hint_level=0, contextualization_context='',
                response_language='English', runtime_mode='course_task',
                support_request_context=context,
            )
            return '\n'.join(str(m.content) for m in messages)
        self.assertIn('Keep visual_output.show_visual=false', prompt({}))
        allowed = prompt({'course_mode_visual_svg_enabled': True,
                          'free_mode_visual_svg_requested': True})
        self.assertNotIn('Keep visual_output.show_visual=false', allowed)
        self.assertIn('LOCAL GEOMETRY HANDOFF', allowed)
        self.assertIn('COURSE TASK RESPONSE COMPOSITION', allowed)

    def test_course_followup_commits_new_svg_instead_of_history_metadata(self):
        task = {'source_task_id': 'test-course', 'micro_skill_id': 'test-skill',
                'canonical_title': 'Triangle angles', 'visuals': [],
                'task_spec': {'student_prompt': 'Compare the interior angles of a triangle.'}}
        script = '''
import streamlit as st
from ui import student as s
s._init_state()
st.session_state.active_student_id='unit-test'
st.session_state.course_mode=True
st.session_state.active_source_task_payload=TASK
st.session_state.active_source_task_id=TASK['source_task_id']
st.session_state.active_source_task_micro_skill_id=TASK['micro_skill_id']
st.session_state.current_problem_text=TASK['task_spec']['student_prompt']
if not st.session_state.get('ran'):
 st.session_state.ran=True
 st.session_state.chat_history=[{'role':'assistant','content':'Earlier diagram',
  'needs_visual':True,'visual_type':'llm_svg','representation_type':'earlier_triangle',
  'visual_problem_text':TASK['task_spec']['student_prompt'],
  'visual_data':{'svg':'<svg viewBox="0 0 720 360"><circle cx="100" cy="100" r="20"/></svg>'}}]
 s._reply('Can you give me a picture?',student_record={'name':'Test','grade_level':'6'})
'''.replace('TASK', repr(task))
        captured = []
        svg = '<svg xmlns="http://www.w3.org/2000/svg" width="720" height="360" viewBox="0 0 720 360"><polygon points="150,280 360,70 560,280" fill="#dbeafe" stroke="#2563eb"/></svg>'

        def tutor(user_message, history, support_request_context=None):
            captured.append(support_request_context)
            return {'answer': 'Compare the angles.', 'is_answer_attempt': False,
                    'tutor_visual_output': {'show_visual': True, 'svg': svg,
                                           'representation_type': 'triangle_angles'}}, {}

        with patch('ui.student.get_tutor_response_payload_with_context', side_effect=tutor) as model, \
             patch('ui.student.plan_visual') as extra_draw, \
             patch('ui.student.load_student', return_value={'name': 'Test', 'grade_level': '6'}), \
             patch('ui.student.extract_signals', return_value={}), \
             patch('ui.student.update_signals'), \
             patch('ui.student._auto_update_learning_record'), \
             patch('ui.student._save_student_session_state'), \
             patch('ui.student.record_source_task_answer_evidence'), \
             patch('ai.visuals.visual_planner.record_svg_stages'):
            # Preserve the callable signature used by the runtime's compatibility adapter.
            model.__signature__ = __import__('inspect').signature(tutor)
            app = AppTest.from_string(script).run(timeout=20)
        self.assertFalse(app.exception)
        self.assertTrue(captured[0]['course_mode_visual_svg_enabled'])
        extra_draw.assert_not_called()
        reply = app.session_state['chat_history'][-1]
        self.assertTrue(reply['needs_visual'], reply.get('reason'))
        self.assertEqual(reply['visual_type'], 'llm_svg')
        self.assertEqual(reply['visual_data']['svg'], svg)

    def test_approved_course_reuse_restores_complete_image_only(self):
        task={'visuals':[{'visual_id':'approved','visual_contract':{
            'visual_id':'approved','representation':{'renderer':'fraction_bar','parameters':{}}}}]}
        message={'needs_visual':True,'visual_id':'approved','visual_type':'llm_svg',
                 'visual_data':{'svg':'<svg><rect width="10" height="10"/></svg>'}}
        result=reusable_course_visual(task,{'history_index':0},[message])
        self.assertEqual(result['visual_data'],message['visual_data'])
        self.assertTrue(result['visual_contract_attached'])
        self.assertEqual(reusable_course_visual({'visuals':[]},{'history_index':0},[message]),{})
        self.assertEqual(reusable_course_visual(task,{'history_index':0},[
            {**message,'visual_data':{'svg':''}}]),{})


if __name__ == '__main__':
    unittest.main()
