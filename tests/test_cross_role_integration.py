from unittest.mock import patch
from xml.etree import ElementTree as ET
import pytest
from ai import curriculum_labels as labels
from ui import parent, class_overview as cls
from ai.visuals.visual_planner import validate_visual_candidate


def test_new_topic_names_use_approved_records_and_hide_unknown_ids():
    assert labels.readable_topic('New math topic')=='Recent math practice'
    records={'M1.T2.L1.E01':{'lesson_title':'Constructing Triangles Given Sides'}}
    with patch.object(labels,'approved_skill_records',return_value=records):
        assert parent._expand_parent_topic_name('M1.T2.L1.E01')=='Constructing Triangles Given Sides'
        assert labels.readable_topic('New math topic',micro_skill_id='M1.T2.L1.E01')=='Constructing Triangles Given Sides'
        assert labels.readable_topic('M1.T2.L9.E99')=='Recent math practice'
        assert parent._expand_parent_topic_name('G6.M2.R1')=='Compare the intended quantities and express a ratio'
    with patch.object(labels,'approved_skill_records',side_effect=RuntimeError('offline')):
        assert 'M1.T2' not in labels.readable_topic('M1.T2.L1.E01')


def test_class_groups_deduplicate_identity_but_keep_distinct_students_with_same_name():
    rows=[{'Student ID':sid,'Student':'Sam','Current topic':'Area'} for sid in ['a','a','b']]
    profiles={sid:{'preferred_contexts':['sports']} for sid in ['a','b']}
    # Isolate the existing profile normalizer from this identity regression.
    with patch.object(cls,'_saved_profile_context_items',return_value={'contexts':['sports','Sports','sports']}):
        groups=cls._preference_first_group_suggestions(rows,profiles,{})
    assert len(groups)==1
    assert groups[0]['students']==['Sam (a)','Sam (b)']


@pytest.mark.parametrize('columns,rows',[(8,3),(4,2),(7,5),(1,6)])
def test_area_grid_is_square_and_matches_every_supplied_dimension(columns,rows):
    payload={'show_visual':True,'svg':'<svg viewBox="0 0 720 600"><g id="grid"/><text x="20" y="20">Length and width</text></svg>',
             'local_geometry':[dict(kind='area_grid',target_id='grid',x=40,y=80,width=560,height=420,
                                    columns=columns,rows=rows,fill='#e0efff')]}
    with patch('ai.visuals.visual_planner.record_svg_stages'):
        result=validate_visual_candidate(payload)
    assert result['needs_visual']
    root=ET.fromstring(result['visual_data']['svg']);cells=root.findall('.//{*}rect')
    assert len(cells)==columns*rows
    assert len({n.get('x') for n in cells})==columns
    assert len({n.get('y') for n in cells})==rows
    assert all(n.get('width')==n.get('height') for n in cells)
    assert root.find('{*}text').text=='Length and width'


def test_invalid_area_grid_is_not_published_as_an_empty_picture():
    with patch('ai.visuals.visual_planner.record_svg_stages'):
        result=validate_visual_candidate({'show_visual':True,'svg':'<svg viewBox="0 0 720 360"><g id="grid"/></svg>',
          'local_geometry':[dict(kind='area_grid',target_id='grid',x=20,y=60,width=100,height=10,columns=8,rows=3,fill='#e0efff')]})
    assert not result['needs_visual']


def test_bridge_catalog_contains_approved_targets_without_hydrating_all_graphs():
    from ai import free_mode_curriculum_bridge_v1 as bridge
    rows=[dict(micro_skill_id='skill',source_task_id='task',canonical_title='In the 20s')]
    with patch.object(bridge,'_runtime_catalog_rows',return_value=rows), \
         patch.object(bridge,'_cached_matching_skills',return_value={'skill':{'lesson_title':'Area of Triangles and Quadrilaterals','micro_skill_label':'Use perpendicular base and height'}}), \
         patch.object(bridge,'_cached_runtime_graph',side_effect=AssertionError('No full graph')):
        catalog,_=bridge._runtime_bridge_catalog_with_timings()
    assert catalog[0]['learning_target']['lesson_title']=='Area of Triangles and Quadrilaterals'
    assert catalog[0]['tasks'][0]['source_task_id']=='task'


def test_explicit_similar_request_resolves_missing_bridge_and_activates_only_reviewed_task():
    from ui import student
    class State(dict):
        __getattr__=dict.get
        __setattr__=dict.__setitem__
    state=State(active_student_id='test',current_problem_text='A rectangle area problem',random_curriculum_bridge={})
    bridge={'matched':True,'match_type':'micro_skill','micro_skill_id':'area'}
    task={'source_task_id':'approved-area','micro_skill_id':'area','task_spec':{'student_prompt':'Reviewed rectangle problem'}}
    with patch.object(student.st,'session_state',state), \
         patch.object(student,'_active_source_task',return_value=None), \
         patch.object(student,'match_free_mode_problem_to_curriculum',return_value=bridge) as match, \
         patch.object(student,'get_runtime_source_task_graph',return_value=[task]), \
         patch.object(student,'_source_task_student_prompt',return_value='Reviewed rectangle problem'), \
         patch.object(student,'load_student',return_value={}), \
         patch.object(student,'get_context_profile',return_value={}), \
         patch.object(student,'_get_active_language_preference',return_value='English'), \
         patch.object(student,'personalize_problem_context',return_value={'problem':'Reviewed rectangle problem','personalized':False}), \
         patch.object(student,'_activate_source_task') as activate:
        result=student._similar_practice_response()
    match.assert_called_once_with('A rectangle area problem')
    assert activate.call_args.args[0]['source_task_id']=='approved-area'
    assert state['current_problem_text']=='Reviewed rectangle problem'
    assert 'Reviewed rectangle problem' in result


def test_teacher_roster_excludes_internal_visual_probe_and_duplicate_ids():
    from ui import teacher
    with patch.object(teacher,'list_student_ids',return_value=['student01','student01','visual-test','student02']):
        rows=teacher._cached_teacher_student_directory.__wrapped__()
    assert [r['student_id'] for r in rows]==['student01','student02']


def test_recent_parent_topics_do_not_hide_new_learning_behind_frequent_old_topics():
    old=[{'concept':f'Old topic {n}','timestamp':'2026-11-01T12:00:00'} for n in range(8)]*10
    new={'micro_skill_id':'M1.T2.L3.E01','concept':'New math topic','timestamp':'2026-12-08T12:00:00'}
    with patch.object(labels,'approved_skill_records',return_value={'M1.T2.L3.E01':{'lesson_title':'Area of Triangles and Quadrilaterals'}}):
        summary=parent._build_learning_history_summary({'signals_history':old+[new]})
    assert summary['coverage'][0]['topic']=='Area of Triangles and Quadrilaterals'
    assert summary['coverage'][0]['turn_count']==1
    assert summary['coverage'][1]['turn_count']==10
    assert summary['end_timestamp']=='2026-12-08T12:00:00'
