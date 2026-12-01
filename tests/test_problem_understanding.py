"""Conversation contracts: three routes, scoped memory, no extra Tutor call."""
import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from ai.hints import tutor_chain
from ai.hints.clarification import normalize_understanding, understanding_from_history, merge_understanding_support
from ai.problem_relationship import classify_problem_relationship


def understanding(route='confirmed', **changes):
    return dict(route=route, topic='comparison of lengths', goal='Find the difference',
                known_facts=['Length 17 m', 'Length 9 m'], basis='Learner asks how much longer',
                missing_information=[], assumption='',
                request='How much longer is 17 m than 9 m?', **changes)


def response(state, **changes):
    result = dict(problem_understanding=state, clarification=None, clarified_request='stale request',
                  answer='Compare the two known lengths.', subject_domain='math',
                  student_intent='request_hint', visual_support_recommended=True,
                  visual_output={'show_visual': True, 'svg': '<svg><path d="M0 0L1 1"/></svg>'})
    result.update(changes)
    return result


def call(raw, support=None, **kwargs):
    with patch.object(tutor_chain, 'ChatOpenAI') as model, \
            patch.object(tutor_chain, 'textbook_hint_references', return_value=[]):
        model.return_value.invoke.return_value = SimpleNamespace(content=json.dumps(raw), response_metadata={})
        payload, _ = tutor_chain.get_tutor_response_payload_with_context(
            'My next reply', [], response_language='English', support_request_context=support, **kwargs)
        model.return_value.invoke.assert_called_once()
        messages = model.return_value.invoke.call_args.args[0]
    return payload, messages


@pytest.mark.parametrize('route', ['confirmed', 'provisional'])
def test_ready_routes_share_the_canonical_request_and_preserve_svg(route):
    state = understanding(route)
    if route == 'provisional':
        state['assumption'] = 'I will take this as a question about how much longer.'
    raw = response(state, clarification={'question': 'Stale menu?', 'options': ['A', 'B']})
    payload, _ = call(raw)
    assert payload['clarification'] is None
    assert payload['clarified_request'] == state['request']
    assert payload['problem_understanding']['route'] == route
    assert payload['tutor_visual_output']['svg'] == raw['visual_output']['svg']


def test_missing_fact_asks_one_question_without_forcing_menu_or_grading():
    state = understanding('clarify')
    state['missing_information'] = ['The second length']
    question = 'What is the second length?'
    payload, _ = call(response(state, clarification={'question': question, 'options': []},
        free_turn={'action': 'answer', 'updates': [{'part': 1, 'quote': '9', 'verdict': 'incorrect'}]}),
        {'free_grading': {'previous': {}}})
    assert payload['answer'] == question
    assert payload['clarified_request'] is None
    assert payload['tutor_visual_output'] == {'show_visual': False, 'svg': ''}
    assert not payload['is_answer_attempt']
    assert 'free_grade_state' not in payload


def test_clarification_cannot_silently_fall_through_when_question_is_missing():
    with pytest.raises(ValueError, match='targeted question'):
        tutor_chain._parse_json_response(json.dumps(response(understanding('clarify'))), 'English')


@pytest.mark.parametrize('changes', [
    {'route': 'provisional', 'assumption': ''},
    {'route': 'confirmed', 'missing_information': ['required height']},
    {'route': 'provisional', 'assumption': 'Maybe area', 'missing_information': ['required height']},
])
def test_invalid_contract_does_not_authorize_unsupported_drawing(changes):
    state = understanding()
    state.update(changes)
    with pytest.raises(ValueError):
        normalize_understanding(state)


def test_understanding_survives_serialization_but_expires_at_task_boundaries():
    state = understanding('provisional')
    state['assumption'] = 'A length comparison'
    message = dict(role='assistant', problem_understanding=state,
                   understanding_problem='original', understanding_source_task_id='task-a')
    history = json.loads(json.dumps([message]))
    assert understanding_from_history(history, 'original', 'task-a') == state
    assert understanding_from_history(history, 'other', 'task-a') is None
    assert understanding_from_history(history, 'original', 'task-b') is None
    assert understanding_from_history(history + [dict(role='user', turn_type='new_problem')],
                                      'original', 'task-a') is None


def test_followup_carries_prior_assumption_and_replaces_it_in_same_tutor_call():
    previous = understanding('provisional')
    previous['assumption'] = 'A length comparison'
    corrected = understanding()
    corrected.update(topic='ratio', goal='Compare the quantities as a ratio',
                     request='Represent 17 to 9 as a ratio.', basis='Learner corrected the goal')
    payload, messages = call(response(corrected), {'previous_problem_understanding': previous})
    assert 'previous_problem_understanding' in messages[0].content
    assert 'A length comparison' in messages[0].content
    assert payload['problem_understanding'] == corrected
    assert payload['clarified_request'] == corrected['request']


def test_existing_relationship_call_receives_tentative_context_once():
    state = understanding('provisional')
    state['assumption'] = 'A length comparison'
    with patch('ai.problem_relationship._invoke_existing_tutor_llm') as invoke:
        invoke.return_value = json.dumps(dict(relationship_type='same_problem', confidence=1,
                                            reason='Corrected intention', bridge_text=''))
        result = classify_problem_relationship(current_problem=state['request'],
            latest_student_message='No, I meant a ratio.', previous_problem_understanding=state)
        invoke.assert_called_once()
        assert invoke.call_args.args[0]['previous_problem_understanding'] == state
    assert result['relationship_type'] == 'same_problem'


def test_topic_is_open_text_and_understanding_precedes_existing_visual_contract():
    props = tutor_chain._tutor_response_format()['json_schema']['schema']['properties']
    assert next(iter(props)) == 'problem_understanding'
    variants = props['problem_understanding']['anyOf'][:3]
    for variant, route in zip(variants, ['confirmed', 'provisional', 'clarify']):
        schema = variant['properties']
        assert schema['topic'] == ({'type': 'string', 'enum': ['']} if route == 'clarify' else {'type': 'string'})
        assert list(schema)[:5] == ['meaning_grounding', 'learner_request', 'learner_contribution', 'known_facts', 'goal_evidence']
        assert schema['route']['enum'] == [route]
        if route != 'clarify':
            assert schema['missing_information']['maxItems'] == 0
            assert schema['clarification'] == {'type': 'null'}


def test_clarification_question_and_route_have_a_single_owner():
    state = understanding('clarify')
    state['missing_information'] = ['The second length']
    state['clarification'] = {'question': 'What is the other length?', 'options': [], 'draft_options': []}
    payload, _ = call(response(state, clarification={'question': 'Stale question?', 'options': []}))
    assert payload['answer'] == 'What is the other length?'
    assert not payload['tutor_visual_output']['show_visual']


def test_supplied_condition_keeps_tutoring_and_svg_without_grading_the_number():
    state = understanding()
    state['turn_role'] = 'task_update'
    raw = response(state, free_turn={'action': 'step', 'step_verdict': 'uncertain'})
    with patch.object(tutor_chain, 'free_attempt_state', wraps=tutor_chain.free_attempt_state) as grade:
        payload, _ = call(raw, {'free_grading': {'previous': {}, 'opening': False},
                               'clarification_followup': {'question': 'What is the other length?'}},
                          current_problem_text='Compare the two lengths.')
    assert not payload['is_answer_attempt']
    assert payload['answer_status'] == 'understanding_updated'
    assert 'free_grade_state' not in payload
    assert payload['answer'] == raw['answer']
    assert payload['tutor_visual_output']['svg'] == raw['visual_output']['svg']
    assert payload['curriculum_evidence_signal'] == 'unknown'
    # Initial task identity may be seeded, but this reply must never be graded.
    assert grade.call_count == 1
    assert grade.call_args.kwargs['opening'] is True


def test_visual_request_survives_clarification_until_withdrawn_or_new_task():
    state = understanding('clarify')
    state['visual_request'] = 'request'
    previous = merge_understanding_support(state)
    state['visual_request'] = 'unchanged'
    for _ in range(2):
        previous = merge_understanding_support(state, previous)
        assert previous['visual_requested']
    assert not merge_understanding_support(state)['visual_requested']
    state['visual_request'] = 'withdraw'
    assert not merge_understanding_support(state, previous)['visual_requested']


def test_followup_uses_saved_picture_request_in_existing_tutor_input():
    state = understanding()
    state['visual_request'] = 'unchanged'
    previous = {**state, 'visual_requested': True}
    payload, messages = call(response(state), {
        'previous_problem_understanding': previous, 'free_mode_visual_svg_enabled': True})
    assert payload['problem_understanding']['visual_requested']
    assert 'A visual is explicitly requested or automatically due now: true' in messages[0].content


def test_unresolved_goal_cannot_silently_select_a_topic_before_questioning():
    state = understanding('clarify')
    state['clarification'] = {'kind': 'goal', 'question': 'What quantity do you want?', 'alternatives': []}
    with pytest.raises(ValueError, match='Unresolved intent'):
        normalize_understanding(state)
    state.update(topic='', goal='', goal_evidence=[])
    payload, _ = call(response(state))
    assert payload['answer_status'] == 'clarification_needed'
    assert payload['problem_understanding']['goal'] == ''
    assert not payload['is_answer_attempt']
    assert not payload['tutor_visual_output']['show_visual']


def test_missing_condition_requires_established_goal_evidence():
    state = understanding('clarify')
    state['clarification'] = {'kind': 'condition', 'question': 'What is the second length?'}
    unresolved = normalize_understanding(state)
    assert unresolved['clarification']['kind'] == 'goal'
    assert unresolved['goal'] == unresolved['topic'] == ''
    state['goal_evidence'] = ['How much longer is one length than the other?']
    payload, _ = call(response(state))
    assert payload['clarification']['kind'] == 'condition'
    assert payload['clarification']['options'] == []
    assert payload['problem_understanding']['goal_evidence'] == state['goal_evidence']


def test_wire_cannot_ask_for_branch_conditions_under_an_unresolved_goal():
    variants = tutor_chain._tutor_response_format()['json_schema']['schema']['properties']['problem_understanding']['anyOf']
    goal, condition = [v['properties'] for v in variants[2:4]]
    assert goal['topic']['enum'] == goal['goal']['enum'] == ['']
    assert goal['clarification']['properties']['kind']['enum'] == ['goal']
    assert condition['goal_evidence']['minItems'] == 1
    assert condition['goal']['minLength'] == 1
    assert 'alternatives' not in condition['clarification']['properties']
    assert 'question' not in goal['clarification']['properties']
    assert goal['request']['enum'] == ['']
    assert goal['missing_information']['maxItems'] == goal['goal_evidence']['maxItems'] == 0


def test_unresolved_request_cannot_reintroduce_an_independently_guessed_goal():
    state = understanding('clarify')
    state.update(topic='', goal='', request='Calculate an invented area',
                 missing_information=['The height'], goal_evidence=['A length'],
                 visual_request='unchanged',
                 clarification={'kind': 'goal', 'context': {'en': 'Two lengths are given.', 'es': '', 'zh': ''},
                                'alternatives': [], 'question': 'What is the height?'})
    payload, _ = call(response(state), {'previous_problem_understanding': {'visual_requested': True}})
    current = payload['problem_understanding']
    assert current['request'] == 'Length 17 m Length 9 m Two lengths are given. What would you like to find or understand?'
    assert current['missing_information'] == [payload['answer']]
    assert current['goal_evidence'] == []
    assert current['visual_requested']
    assert normalize_understanding(current) == current
    assert not payload['tutor_visual_output']['show_visual']
    assert not payload['is_answer_attempt']


def test_goal_wire_accepts_empty_request_and_derives_handoff_from_same_question():
    state = understanding('clarify')
    state.update(topic='', goal='', request='',
                 clarification={'kind': 'goal', 'context': {'en': 'Two lengths are given.', 'es': '', 'zh': ''},
                                'alternatives': []})
    payload, _ = call(response(state))
    assert payload['problem_understanding']['request'].endswith(payload['answer'])
    assert payload['clarified_request'] is None


@pytest.mark.parametrize('evidence', [[], [''], ['   ']])
def test_missing_goal_evidence_returns_open_clarification_instead_of_generation_failure(evidence):
    state = understanding('clarify')
    state.update(goal_evidence=evidence, visual_request='unchanged',
                 clarification={'kind': 'condition', 'question': 'What is the other length?'})
    payload, _ = call(response(state), {'previous_problem_understanding': {'visual_requested': True}})
    current = payload['problem_understanding']
    assert payload['clarification'] == current['clarification']
    assert payload['answer'] == 'What would you like to find or understand?'
    assert current['topic'] == current['goal'] == ''
    assert current['known_facts'] == state['known_facts']
    assert current['visual_requested']
    assert current['missing_information'] == [payload['answer']]
    assert payload['answer_status'] == 'clarification_needed'
    assert not payload['is_answer_attempt']
    assert not payload['tutor_visual_output']['show_visual']
