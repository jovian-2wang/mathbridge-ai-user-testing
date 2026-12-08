"""Fresh Topic 2 calls preserve source authority without literal-text enums."""
import copy
import json
from unittest.mock import patch

from ai.hints import tutor_chain
from ai.hints.clarification import (
    grounding_wire_sources, meaning_grounding_schema, restore_grounding_source_quotes,
)


def test_source_selection_tokens_round_trip_quotes_newlines_and_chinese_exactly():
    sources={'course':'Triangle "ABC"\n三角形 ABC', 'current':'Explain "angle A".\nPlease draw.'}
    wire=grounding_wire_sources(sources)
    schema=meaning_grounding_schema(wire,'confirmed')['anyOf'][0]['properties']
    assert schema['resolution_quote']['enum']==['',wire['current']]
    assert all('"' not in value and '\n' not in value for value in wire.values())
    payload={'problem_understanding':{'meaning_grounding':{
        'evidence':[{'source_id':'course','quote':wire['course']}],
        'resolution_quote':wire['current'],
        'referent_scope':{'objects':[{'source_id':'course','quote':'ABC'}]},
    }}}
    out=restore_grounding_source_quotes(payload,sources,wire)['problem_understanding']['meaning_grounding']
    assert out['evidence']==[{'source_id':'course','quote':sources['course']}]
    assert out['resolution_quote']==sources['current']
    assert out['referent_scope']['objects'][0]['quote']=='ABC'


def test_mismatched_or_invented_source_token_cannot_acquire_another_source_quote():
    sources={'course':'Triangle ABC', 'current':'Draw a triangle'};wire=grounding_wire_sources(sources)
    payload={'problem_understanding':{'meaning_grounding':{
        'evidence':[{'source_id':'course','quote':wire['current']},
                    {'source_id':'invented','quote':wire['course']}],
        'resolution_quote':'invented',
    }}}
    assert restore_grounding_source_quotes(copy.deepcopy(payload),sources,wire)==payload


def test_topic2_uses_student_prompt_as_authority_but_retains_private_grading_context():
    task={'source_task_id':'G6.M1.T2.TASK.L1.GS','micro_skill_id':'M1.T2.L1.E01',
          'canonical_student_prompt':'Describe triangle ABC.',
          'task_spec':{'student_prompt':'Describe triangle ABC.', 'action_contract':{
              'schema_version':1,'actions':[{'action_id':'1','label':'Explain','kind':'explanation','required':True,
                                          'rubric':{'c1':'private rubric'}}]}}}
    with patch.object(tutor_chain,'get_runtime_learning_workflow',return_value={}), \
         patch.object(tutor_chain,'get_runtime_prerequisite_diagnostics',return_value=[]), \
         patch.object(tutor_chain,'get_runtime_micro_skill',return_value={}), \
         patch.object(tutor_chain,'_call_tutor',return_value=({'answer':'Help','subject_domain':'math'},0)) as call:
        tutor_chain.get_tutor_response_payload_with_context('Draw it.',[],source_task=task,response_language='English')
    args=call.call_args.kwargs
    assert args['support_request_context']['course_understanding_source']=='Describe triangle ABC.'
    assert 'private rubric' in args['curriculum_context']
    assert json.loads(args['curriculum_context'].split('\nAssess ONLY')[0])['task_contract']['actions']


def test_legacy_course_call_does_not_enable_topic2_wire_path():
    task={'source_task_id':'G6.M2.TASK.R1A','micro_skill_id':'G6.M2.R1',
          'task_spec':{'student_prompt':'Compare paint.'}}
    with patch.object(tutor_chain,'get_runtime_learning_workflow',return_value={}), \
         patch.object(tutor_chain,'get_runtime_prerequisite_diagnostics',return_value=[]), \
         patch.object(tutor_chain,'get_runtime_micro_skill',return_value={}), \
         patch.object(tutor_chain,'_call_tutor',return_value=({'answer':'Help','subject_domain':'math'},0)) as call:
        tutor_chain.get_tutor_response_payload_with_context('Draw it.',[],source_task=task,response_language='English')
    assert 'course_understanding_source' not in call.call_args.kwargs['support_request_context']


def test_topic2_keeps_original_when_browser_diagnostics_already_detect_label_over_line():
    from ai.visuals.course_reference_flow import course_reference_plan
    original={'needs_visual':True,'visual_id':'checked','source_resolver':'task_asset',
              'visual_data':{'svg':'<svg/>','caption':'Original'}}
    history=[{'visual_id':'checked','source_resolver':'task_asset'}]
    candidate={'needs_visual':True,'visual_data':{'svg':'<svg/>'},
               'visual_review':{'remaining_issues':[],
                                'browser_layout_checks':['text_over_geometry:line:5 in.']}}
    with patch('ai.visuals.tutor_visual_review.review_tutor_visual_candidate',return_value=candidate), \
         patch('ai.visuals.course_reference_flow.reference_variant_semantic_issues') as semantic:
        plan=course_reference_plan({'source_task_id':'G6.M1.T2.TASK.L1.TTT'},original,history,{})
    assert plan['reference_variant_rejected']
    assert plan['visual_data']['svg']==original['visual_data']['svg']
    assert plan['reference_variant_review']['browser_layout_checks']==['text_over_geometry:line:5 in.']
    semantic.assert_not_called()
