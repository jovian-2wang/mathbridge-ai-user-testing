"""Conversation boundaries, complete support history and pre-tutoring checks."""
import ast
from pathlib import Path
from types import SimpleNamespace
import re

import pytest

from ai.hints.clarification import normalize_understanding, understanding_from_history
from test_problem_understanding import call, response, understanding


STUDENT = Path(__file__).resolve().parents[1] / 'ui/student.py'
TREE = ast.parse(STUDENT.read_text())


def routed_turn(relationship, *, previous='A current task', support=False, source=None):
    # Execute the application's real routing block without starting Streamlit.
    block = next(n for n in ast.walk(TREE) if isinstance(n, ast.If)
                 and isinstance(n.test, ast.Name) and n.test.id == 'active_source_task'
                 and any(isinstance(x, ast.Assign) and any(isinstance(t, ast.Name) and t.id == 'turn_type'
                                                         for t in x.targets) for x in n.body))
    context = dict(active_source_task=source, relationship_type=relationship,
                   previous_problem_text=previous, is_support_only_turn=support,
                   user_text='Can you explain that another way?',
                   _looks_like_explicit_new_problem_prompt=lambda _: False,
                   _is_new_problem_turn=lambda *_: True)
    exec(compile(ast.Module(body=[block], type_ignores=[]), str(STUDENT), 'exec'), context)
    return context['turn_type']


@pytest.mark.parametrize('relationship', ['same_problem', 'related_extension'])
@pytest.mark.parametrize('support', [False, True])
def test_classified_continuations_override_question_and_similarity_heuristics(relationship, support):
    assert routed_turn(relationship, support=support) == ('support' if support else 'response_to_current_problem')


@pytest.mark.parametrize('relationship', ['related_new_problem', 'unrelated_new_problem'])
def test_actual_new_instances_still_open_new_task_boundaries(relationship):
    assert routed_turn(relationship) == 'new_problem'


def test_source_task_support_retains_its_existing_boundary():
    assert routed_turn('related_extension', source={'source_task_id': 'task'}) == 'source_task_turn'


def test_latest_explanation_keeps_its_question_and_new_task_excludes_it():
    last_reply = 'A longer conceptual explanation. ' * 70 + 'Which two quantities stay equal?'
    old_plan = {'approach': 'Compare by subtracting', 'next_step': 'Find the difference'}
    old_plan['mathematical_basis'] = {
        'relationship': 'The unmatched amount is the difference after equal portions are removed.',
        'required_conditions': ['The quantities use the same unit.'],
        'support': ['The supplied quantities share a unit.'],
    }
    latest_plan = {'approach': 'Match equal portions', 'next_step': 'Identify the equal portions'}
    history = [dict(role='user', content='Current task', turn_type='new_problem'),
               dict(role='assistant', content='Earlier difference method.',
                    problem_understanding={'teaching_plan': old_plan}),
               dict(role='assistant', content=last_reply,
                    problem_understanding={'teaching_plan': latest_plan})]
    funcs = [n for n in TREE.body if isinstance(n, ast.FunctionDef)
             and n.name in {'_teaching_approach_history', '_normalize_for_problem_tracking'}]
    context = {'re': re, 'st': SimpleNamespace(session_state={'chat_history': history})}
    exec(compile(ast.Module(body=funcs, type_ignores=[]), str(STUDENT), 'exec'), context)
    followup = context['_teaching_approach_history']()
    assert followup['same_problem_tutor_replies'] == [last_reply, 'Earlier difference method.']
    assert followup['same_problem_teaching_plans'] == [latest_plan, old_plan]
    fresh = context['_teaching_approach_history'](new_problem_turn=True)
    assert fresh['same_problem_tutor_replies'] == []
    assert fresh['same_problem_teaching_plans'] == []
    assert len(fresh['previous_problem_replies_without_approach'][0]) <= 1200


def test_absent_referent_requests_the_actual_missing_work_without_generic_goal_menu():
    question = 'Please share the original problem and the answer or step you want me to check.'
    state = understanding('clarify')
    state.update(topic='', goal='', request='', goal_evidence=[],
                 learner_request={'purpose': 'Understand the error', 'referent': None, 'evidence': ['why is it wrong']},
                 known_facts=['The learner asks why their work is wrong.'],
                 premise_check={'status': 'incomplete', 'evidence': [], 'reason': 'No task or work was supplied.'},
                 clarification={'kind': 'referent', 'question': question}, teaching_plan=None)
    payload, _ = call(response(state))
    assert payload['answer'] == question
    assert payload['clarification']['kind'] == 'referent'
    assert payload['clarification']['options'] == []
    assert not payload['is_answer_attempt']
    assert not payload['tutor_visual_output']['show_visual']
    assert normalize_understanding(payload['problem_understanding']) == payload['problem_understanding']


def test_missing_object_cannot_be_treated_as_unknown_goal():
    state = understanding('clarify')
    state.update(topic='', goal='', request='', goal_evidence=[],
                 learner_request={'purpose': 'Check my work', 'referent': None, 'evidence': ['check my work']},
                 clarification={'kind': 'goal', 'context': {}, 'alternatives': []})
    with pytest.raises(ValueError, match='Resolve the referent'):
        normalize_understanding(state)


def test_wire_requires_a_real_referent_for_goal_selection():
    from ai.hints import tutor_chain
    variants = tutor_chain._tutor_response_format()['json_schema']['schema']['properties']['problem_understanding']['anyOf']
    for v in variants:
        if 'properties' not in v:
            continue
        props = v['properties']
        clarification = props['clarification']
        missing = clarification.get('properties', {}).get('kind', {}).get('enum') == ['referent']
        reference = props['learner_request']['properties']['referent']
        assert reference == ({'type':'null'} if missing else {'type':'string','minLength':1})


@pytest.mark.parametrize('facts,reason,question', [
    (['There are 6 groups of 4.', 'There are 19 objects in total.'],
     '6 × 4 = 24, which conflicts with the stated total 19.',
     'Six groups of four contain 24 objects, not 19. Which given should be corrected?'),
    (['The total is 11.', 'One nonnegative part is 14.'],
     'A nonnegative part cannot exceed its total.',
     'The part 14 exceeds the total 11. Which quantity should be corrected?'),
])
def test_premise_conflict_blocks_grading_and_image_even_if_model_drafted_them(facts, reason, question):
    state = understanding('clarify')
    state.update(known_facts=facts, goal_evidence=['Find the remaining amount.'],
                 premise_check={'status': 'conflict', 'evidence': facts, 'reason': reason},
                 clarification={'kind': 'conflict', 'question': question}, teaching_plan=None)
    payload, _ = call(response(state,
        free_turn={'action': 'answer', 'updates': [{'part': 1, 'quote': '0', 'verdict': 'correct'}]}),
        {'free_grading': {'previous': {}}})
    assert payload['answer'] == question
    assert payload['answer_status'] == 'clarification_needed'
    assert payload['tutor_visual_output'] == {'show_visual': False, 'svg': ''}
    assert not payload['is_answer_attempt']
    assert not payload['should_stop_hinting']
    assert 'free_grade_state' not in payload


def test_corrected_premises_resume_existing_flow_and_replace_conflict():
    previous = understanding('clarify')
    previous['premise_check'] = {'status': 'conflict', 'reason': 'Conflicting total.', 'evidence': ['19']}
    state = understanding()
    state.update(known_facts=['6 groups of 4', 'Corrected total 24'],
                 turn_role='task_update', premise_check={'status': 'ready', 'evidence': ['24'], 'reason': '6 × 4 = 24.'})
    payload, _ = call(response(state), {'previous_problem_understanding': previous})
    assert payload['clarification'] is None
    assert payload['problem_understanding']['premise_check']['status'] == 'ready'
    assert payload['tutor_visual_output']['show_visual']
    assert not payload['is_answer_attempt']


@pytest.mark.parametrize('route', ['confirmed', 'provisional'])
def test_unresolved_premises_cannot_reenter_ready_route(route):
    state = understanding(route)
    state.update(assumption='One interpretation', premise_check={'status': 'conflict', 'evidence': ['givens'], 'reason': 'Contradiction.'})
    with pytest.raises(ValueError, match='Unresolved premises'):
        normalize_understanding(state)


def test_teaching_plan_persists_with_task_and_reaches_same_call():
    prior = understanding()
    prior['teaching_plan'] = dict(learner_need='Understand a comparison', prior_approach='',
                                  approach='Subtract the magnitudes', next_step='Write the subtraction')
    prior['teaching_plan']['mathematical_basis'] = {
        'relationship': 'Subtracting the common amount leaves the unmatched amount.',
        'required_conditions': ['A shared unit'], 'support': ['The problem uses one unit'],
    }
    history = [dict(role='assistant', problem_understanding=prior, understanding_problem='task')]
    saved = understanding_from_history(history, 'task')
    current = understanding()
    current['teaching_plan'] = dict(learner_need='Still confused', prior_approach='Subtract the magnitudes',
                                    approach='Match equal portions and inspect what remains', next_step='Identify the matching portions')
    current['teaching_plan']['adaptation'] = {
        'mode': 'change_method', 'previous_step': prior['teaching_plan']['next_step'],
        'mathematical_change': 'Use a one-to-one correspondence instead of a numerical difference.',
    }
    payload, messages = call(response(current), {'previous_problem_understanding': saved, 'same_problem_followup': True})
    assert prior['teaching_plan']['next_step'] in messages[0].content
    assert prior['teaching_plan']['mathematical_basis']['relationship'] in messages[0].content
    assert payload['problem_understanding']['teaching_plan'] == current['teaching_plan']
    assert understanding_from_history(history + [dict(role='user', turn_type='new_problem')], 'task') is None


def test_incomplete_teaching_transition_is_not_silently_accepted():
    state = understanding()
    state['teaching_plan'] = dict(learner_need='Help', prior_approach='A prior argument',
                                  approach='A new argument', next_step='A smaller action',
                                  adaptation={'mode': 'reduce_step', 'previous_step': 'A larger action'})
    with pytest.raises(ValueError, match='Invalid teaching adaptation'):
        normalize_understanding(state)


def test_task_update_keeps_next_question_without_accepting_model_verdicts():
    from ai.evidence_contract import free_attempt_state
    task = 'Find the total and then the mean of the given measurements.'
    state = understanding()
    state['turn_role'] = 'task_update'
    state['teaching_plan'] = dict(learner_need='Find two related results', prior_approach='',
        approach='Find the total first', next_step='Calculate the total',
        next_focus={'part': 1, 'kind': 'step', 'asked_calculation': None})
    payload, _ = call(response(state, free_turn={
        'action': 'answer', 'updates': [{'part': 1, 'quote': '7', 'verdict': 'correct'}],
        'next_focus': None,
    }), {'free_grading': {'opening': True, 'previous': {}}}, current_problem_text=task)
    saved = payload['free_grade_state']
    assert saved['focus'] == {'part': 1, 'kind': 'step'}
    assert saved['parts'][0]['status'] == 'missing'
    assert 'quote' not in saved['parts'][0]
    assert not payload['is_answer_attempt']
    next_state, outcome = free_attempt_state(task, saved,
        {'action': 'step', 'step_verdict': 'correct'}, 'The intermediate total is 7.')
    assert outcome == 'step'
    assert next_state['step_status'] == 'correct'
    assert next_state['parts'][0]['status'] == 'missing'


def test_request_refinement_moves_saved_and_inflight_question_ownership_together():
    block = next(n for n in ast.walk(TREE) if isinstance(n, ast.If)
                 and isinstance(n.test, ast.BoolOp)
                 and 'clarified_request.strip()' in ast.unparse(n.test)
                 and 'not active_source_task' in ast.unparse(n.test))
    old, new = 'The original wording', 'The clarified wording'
    saved = {'free_grade_state': {'problem': old, 'focus': {'part': 1, 'kind': 'step'}}}
    unrelated = {'free_grade_state': {'problem': 'Another task', 'focus': {'part': 2, 'kind': 'part'}}}
    pending = {'free_grade_state': {'problem': old, 'focus': {'part': 1, 'kind': 'step'}}}
    class Session(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__
    context = dict(clarified_request=new, active_source_task=None, current_problem_text=old,
                   response_payload=pending, turn_task_state=None,
                   st=SimpleNamespace(session_state=Session(chat_history=[saved, unrelated])))
    exec(compile(ast.Module(body=[block], type_ignores=[]), str(STUDENT), 'exec'), context)
    assert saved['free_grade_state']['problem'] == pending['free_grade_state']['problem'] == new
    assert pending['free_grade_state']['focus'] == {'part': 1, 'kind': 'step'}
    assert unrelated['free_grade_state']['problem'] == 'Another task'


def test_first_turn_can_check_a_supplied_argument_without_forcing_an_extra_step():
    task = 'Can the proposed conditions all hold? Check the supplied explanation.'
    quote = 'The nonnegative part exceeds the whole, so those conditions cannot all hold.'
    state = understanding()
    state.update(turn_role='solution_attempt', teaching_plan=None)
    payload, _ = call(response(state, student_intent='answer_check_question', free_turn={
        'action': 'answer', 'updates': [{'part': 1, 'quote': quote, 'verdict': 'correct'}],
        'next_focus': None,
    }), {'free_grading': {'opening': True, 'previous': {}}},
        current_problem_text=task, curriculum_answer_text=quote)
    assert payload['free_grade_outcome'] == 'complete'
    assert payload['is_correct_answer']
    assert payload['free_grade_state']['focus'] == {}


def test_corrected_result_given_does_not_become_student_solution_evidence():
    task = 'Find the total from equal groups.'
    state = understanding()
    state.update(turn_role='solution_attempt', learner_contribution={
        'role': 'task_update', 'task_updates': ['The stated total was copied incorrectly.'],
        'solution_evidence': [],
    })
    payload, _ = call(response(state, free_turn={
        'action': 'answer', 'updates': [{'part': 1, 'quote': 'A corrected total', 'verdict': 'correct'}],
        'next_focus': None,
    }), {'free_grading': {'opening': False, 'previous': {}}}, current_problem_text=task)
    assert payload['problem_understanding']['turn_role'] == 'task_update'
    assert not payload['is_answer_attempt']
    assert not payload['is_correct_answer']
    assert payload['answer_status'] == 'understanding_updated'


@pytest.mark.parametrize('contribution', [
    {'role': 'solution_attempt', 'task_updates': ['Correct the given'], 'solution_evidence': []},
    {'role': 'task_update', 'task_updates': [], 'solution_evidence': ['An answer']},
    {'role': 'solution_attempt', 'task_updates': ['The total is corrected'],
     'solution_evidence': ['The total is corrected']},
])
def test_contribution_ownership_rejects_missing_or_reused_solution_evidence(contribution):
    state = understanding()
    state['learner_contribution'] = contribution
    with pytest.raises(ValueError):
        normalize_understanding(state)


def test_mixed_correction_keeps_independent_work_eligible_for_grading():
    state = understanding()
    state['learner_contribution'] = {
        'role': 'solution_attempt', 'task_updates': ['Use the corrected length.'],
        'solution_evidence': ['I multiplied the corrected dimensions to find the area.'],
    }
    assert normalize_understanding(state)['turn_role'] == 'solution_attempt'


@pytest.mark.parametrize('focus,can_grade_step', [(None, False), ('step', True), ('part', True)])
def test_schema_only_offers_step_grading_when_previous_question_has_an_owner(focus, can_grade_step):
    from ai.hints import tutor_chain
    schema = tutor_chain._tutor_response_format(free_focus_kind=focus)['json_schema']['schema']
    actions = schema['properties']['free_turn']['anyOf'][0]['properties']['action']['enum']
    assert ('step' in actions) == can_grade_step


def test_first_work_after_referent_clarification_keeps_specific_error_feedback():
    state = understanding()
    state['learner_contribution'] = {
        'role': 'solution_attempt', 'task_updates': ['Here is the original task.'],
        'solution_evidence': ['My calculation is wrong.'],
    }
    payload, _ = call(response(state,
        answer={'explanation': {'en': 'The denominator describes the part size.'},
                'question': {'en': 'Which part size do the addends share?'}},
        free_turn={'action': 'answer',
            'updates': [{'part': 1, 'quote': 'My calculation is wrong.', 'verdict': 'incorrect'}],
            'next_focus': {'part': 1, 'kind': 'step', 'asked_calculation': None}}),
        {'free_grading': {'opening': False, 'previous': {}}},
        current_problem_text='Explain the error in the supplied calculation.',
        curriculum_answer_text='My calculation is wrong.')
    assert payload['free_grade_outcome'] != 'clarify'
    assert 'part size' in payload['answer']


@pytest.mark.parametrize('basis', [
    {'relationship': '', 'required_conditions': [], 'support': []},
    {'relationship': 'A mathematical relation', 'required_conditions': None, 'support': []},
    {'relationship': 'A mathematical relation', 'required_conditions': [], 'support': ['']},
])
def test_teaching_basis_is_structured_evidence_not_an_approach_label(basis):
    state = understanding()
    state['teaching_plan'] = dict(learner_need='Help', prior_approach='', approach='Explain',
                                  next_step='Identify a quantity', mathematical_basis=basis)
    with pytest.raises(ValueError, match='mathematical teaching basis'):
        normalize_understanding(state)
