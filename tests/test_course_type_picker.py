import unittest
from unittest.mock import patch
from streamlit.testing.v1 import AppTest
from ai.source_task_repository import get_runtime_course_types

class CourseTypePickerTests(unittest.TestCase):
    def test_labels_use_database_metadata_only_for_released_lessons(self):
        with patch('ai.source_task_repository._read_rows',return_value=[
            {'lesson_id':'M1.T2.L1','payload':{'topic_title':'Shapes and Solids','lesson_title':'Triangles'}}
        ]) as read:
            labels=get_runtime_course_types([{'lesson_id':'M1.T2.L1'}])
            self.assertEqual(labels,{'M1.T2.L1':'Shapes and Solids · Triangles'})
            self.assertEqual(read.call_args.kwargs['ids'],['M1.T2.L1'])

    def test_empty_runtime_catalog_does_not_read_candidate_tables(self):
        with patch('ai.source_task_repository._read_rows') as read:
            self.assertEqual(get_runtime_course_types([]),{})
            read.assert_not_called()

    def test_agent_activates_only_unseen_question_from_selected_type(self):
        catalog=[{'source_task_id':'old','lesson_id':'M2.L1','micro_skill_id':'old-skill'},
                 {'source_task_id':'triangle-1','lesson_id':'M1.T2.L1','micro_skill_id':'triangle-skill'},
                 {'source_task_id':'triangle-2','lesson_id':'M1.T2.L1','micro_skill_id':'triangle-skill'}]
        task={'source_task_id':'triangle-2','lesson_id':'M1.T2.L1','micro_skill_id':'triangle-skill'}
        script='''
import streamlit as st
from ui.student import _render_source_task_picker
st.session_state.seen_source_task_ids=['triangle-1']
_render_source_task_picker()
'''
        with patch('ui.student.get_runtime_source_task_catalog',return_value=catalog), patch('ui.student.get_runtime_course_types',return_value={'M1.T2.L1':'Triangles','M2.L1':'Ratios'}), patch('ui.student.get_runtime_source_task_graph',return_value=[task]) as graph, patch('ui.student._active_source_task',return_value=None), patch('ui.student._activate_source_task') as activate:
            at=AppTest.from_string(script).run()
            self.assertFalse(at.exception)
            at.button[0].click().run()
            self.assertFalse(at.exception)
            graph.assert_called_once_with('triangle-skill')
            activate.assert_called_once_with(task)

if __name__=='__main__':unittest.main()
