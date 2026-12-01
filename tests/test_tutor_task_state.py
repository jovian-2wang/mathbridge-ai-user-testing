"""End-to-end state ownership across the existing single Tutor invocation."""

def test_boundary_uses_complete_utterance_before_reason_or_problem_extraction():
    from ai.problem_relationship import _relationship_response_format
    utterance = 'Leave that task. I do not understand this next question.'
    schema = _relationship_response_format(free_mode=True, active_task_id='active',
                                           learner_message=utterance)['json_schema']['schema']
    assert next(iter(schema['properties'])) == 'task_boundary'
    for variant in schema['properties']['task_boundary']['anyOf']:
        fields = variant['properties']
        assert next(iter(fields)) == 'evidence'
        assert fields['evidence']['enum'] == [utterance]

import json
from copy import deepcopy
import pytest
from ai.hints.task_state import new_task, support_for_task, accept_understanding, finish_turn
from ai.hints.clarification import valid_choice
from ai.hints import tutor_chain
from test_problem_understanding import call, response, understanding

BASIS = {'relationship': 'The whole is the sum of non-overlapping parts.',
         'required_conditions': ['The parts do not overlap.'],
         'support': ['Disjoint parts are supplied.']}


def test_false_arithmetic_cannot_complete_shared_task_even_with_model_correct_verdict():
    s, _ = turn(new_task('Find both requested quantities.'), meaning('task_update'))
    original_id = s['id']
    work = 'The second quantity is 8 + 5 + 8 + 5 = 24.'
    m = meaning('solution_attempt', learner_contribution={
        'role':'solution_attempt', 'task_updates':[], 'solution_evidence':[work]})
    s, p = turn(s, m, {'action':'answer', 'updates':[
        {'part':1, 'quote':'24', 'verdict':'correct'}]}, raw=work)
    assert s['id'] == original_id and not s['completed']
    assert p['free_grade_outcome'] == 'incomplete'
    assert not p['is_correct_answer'] and not p['should_stop_hinting'] and not p['turn_complete']
    assert s['grade']['parts'][0]['status'] == 'incorrect'
    assert '8 + 5 + 8 + 5 = 24' in p['answer']

def meaning(role='support_request', **changes):
    x=understanding()
    x.update(goal='Find both the total and the mean.', known_facts=['The measurements share a unit.'],
             turn_role=role, learner_contribution={
                 'role':role,'task_updates':['Original measurements and goals.'] if role=='task_update' else [],
                 'solution_evidence':['My computed total.'] if role=='solution_attempt' else []},
             teaching_plan={'learner_need':'A next step','prior_approach':'','approach':'Combine quantities',
                 'next_step':'Find the total','basis_reference':None,'mathematical_basis':deepcopy(BASIS),
                 'next_focus':{'kind':'step','part':1,'asked_calculation':None}})
    x.update(changes)
    return x


def turn(state, m, report=None, raw='My computed total.'):
    payload,_=call(response(m, free_turn=report or {'action':'help','next_focus':None}),
                   support_for_task(state), current_problem_text=state['problem'],curriculum_answer_text=raw)
    committed=finish_turn(state,payload,payload['answer'])
    # State survives persistence; no chat-text matching is involved.
    return json.loads(json.dumps(committed)),payload


def test_same_task_preserves_full_goal_and_work_through_a_pronoun_followup():
    s,_=turn(new_task('Find both the total and the mean.'),meaning('task_update'))
    original_id=s['id']
    s,p=turn(s,meaning('solution_attempt',goal='Find the total.'),
             {'action':'step','step_verdict':'correct','updates':[], 'next_focus':None})
    assert p['free_grade_outcome']=='step'
    s,p=turn(s,meaning(goal='What about the other one?',known_facts=[]),
             {'action':'answer','updates':[{'part':1,'quote':'My computed total.','verdict':'correct'}]})
    assert s['id']==original_id and s['revision']==3
    assert s['understanding']['goal']=='Find both the total and the mean.'
    assert s['understanding']['known_facts']==['The measurements share a unit.']
    assert s['work'][0]['evidence']==['My computed total.']
    assert not p['is_answer_attempt'] and not s['completed']
    assert support_for_task(s)['free_grading']['previous']==s['grade']


def test_conflict_correction_changes_conditions_without_grading_or_stale_answers():
    s,_=turn(new_task('Original task.'),meaning('task_update'))
    s,_=turn(s,meaning('solution_attempt'),{'action':'answer','updates':[
        {'part':1,'quote':'My computed total.','verdict':'correct'}],'next_focus':None})
    assert s['completed']
    fixed=meaning('task_update',known_facts=['Corrected measurements use a different value.'])
    original=deepcopy(s)
    s,p=turn(s,fixed,{'action':'answer','updates':[{'part':1,'quote':'My computed total.','verdict':'correct'}]})
    assert s['id']==original['id'] and not s['completed']
    assert not p['is_answer_attempt']
    assert all(part['status']=='missing' for part in s['grade']['parts'])
    assert not s['work'][0]['valid_for_current_conditions']
    assert original['completed'] and original['work'][0]['valid_for_current_conditions']
    assert 'Corrected measurements' in s['problem']


def test_missing_referent_and_answer_use_one_pending_question_and_grade_scope():
    s=new_task('Why is this wrong?')
    missing=meaning('support_request',route='clarify',goal='',topic='',request='',goal_evidence=[],
        learner_request={'purpose':'Explain an error','referent':None,'evidence':['Why is this wrong?']},
        known_facts=[],missing_information=['The original task and work'],
        premise_check={'status':'incomplete','reason':'The work is absent.','evidence':[]},
        clarification={'kind':'referent','question':'Please share the original task and your work.'},teaching_plan=None)
    s,p=turn(s,missing)
    assert s['pending']['kind']=='referent' and not p['is_answer_attempt']
    old_pending=deepcopy(s['pending'])
    supplied=meaning('solution_attempt',goal='Explain the error in the supplied addition.',
                     known_facts=['The original addends have the same denominator.'])
    s,p=turn(s,supplied,{'action':'answer','updates':[{'part':1,'quote':'My computed total.','verdict':'incorrect'}],
                       'next_focus':{'kind':'step','part':1,'asked_calculation':None}})
    assert s['pending'] is None and p['free_grade_outcome']!='clarify'
    assert s['id'] in old_pending['message_id']
    assert not valid_choice(s['pending'],{'message_id':old_pending['message_id'],'text':'Anything'})


def test_used_teaching_basis_has_an_owner_and_cannot_be_rebranded_as_a_new_method():
    s,_=turn(new_task('A task.'),meaning('task_update'))
    reused=meaning(teaching_plan={**meaning()['teaching_plan'], 'basis_reference':1,'mathematical_basis':None,
        'adaptation':{'mode':'change_representation','previous_step':'Find the total',
                      'mathematical_change':'Match corresponding parts before adding.'}})
    s,p=turn(s,reused)
    assert s['teaching'][1]['plan']['mathematical_basis']==BASIS
    assert support_for_task(s)['teaching_basis_registry'][0]['revision']==2
    reused['teaching_plan']['adaptation']['mode']='change_method'
    with pytest.raises(ValueError,match='cannot claim a new method'):
        accept_understanding(s,response(reused))
    fresh=new_task('A different task.')
    assert fresh['id']!=s['id'] and support_for_task(fresh)['teaching_basis_registry']==[]


def test_reused_basis_wire_excludes_change_method_and_invented_references():
    schema=tutor_chain._tutor_response_format(used_basis_revisions=[2,5])['json_schema']['schema']
    plans=schema['properties']['problem_understanding']['anyOf'][0]['properties']['teaching_plan']['anyOf']
    reuse=next(p['properties'] for p in plans if p.get('properties',{}).get('basis_reference',{}).get('type')=='integer')
    assert reuse['basis_reference']['enum']==[2,5]
    assert 'change_method' not in reuse['adaptation']['properties']['mode']['enum']
    assert reuse['mathematical_basis']=={'type':'null'}


def test_stale_result_cannot_update_the_new_task():
    original=new_task('Old task.'); current=new_task('New task.')
    _,p=accept_understanding(original,response(meaning('task_update')))
    with pytest.raises(ValueError,match='stale Tutor response'):
        finish_turn(current,p,'A reply for the old task')


def test_ui_commit_and_recovery_use_the_live_revision_once():
    import ast
    from pathlib import Path
    from types import SimpleNamespace
    class Session(dict):
        __getattr__ = dict.__getitem__
        __setattr__ = dict.__setitem__
    source = Path(__file__).resolve().parents[1] / 'ui/student.py'
    function = next(n for n in ast.parse(source.read_text()).body
                    if isinstance(n, ast.FunctionDef) and n.name == '_commit_free_task')
    original = new_task('A task.')
    session = Session(active_tutor_task=original)
    scope = dict(st=SimpleNamespace(session_state=session), finish_turn=finish_turn, json=json)
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), 'exec'), scope)
    _, payload = accept_understanding(original, response(meaning('task_update')))
    scope['_commit_free_task'](original, payload, 'Visible next step')
    committed = deepcopy(session['active_tutor_task'])
    scope['_commit_free_task'](original, payload, 'Recovered next step')
    assert session['active_tutor_task'] == committed
    assert session['current_problem_text'] == committed['problem']
    session['active_tutor_task'] = new_task('A newer task.')
    with pytest.raises(ValueError, match='stale Tutor response'):
        scope['_commit_free_task'](original, payload, 'Old response')


@pytest.mark.parametrize('kind,relation', [('correct','same_problem'),
                                          ('continue','related_extension'),
                                          ('new','related_new_problem')])
def test_task_boundary_projects_one_owner_into_the_existing_router(kind, relation):
    from unittest.mock import patch
    from ai.problem_relationship import classify_problem_relationship, _relationship_response_format
    s = new_task('Original task.'); s['completed'] = True; s['revision'] = 3
    decision = {'kind':kind, 'task_id':None if kind=='new' else s['id'],
                'relationship_type':relation, 'evidence':'learner task operation'}
    with patch('ai.problem_relationship._invoke_existing_tutor_llm', return_value=json.dumps({
            'task_boundary':decision,'confidence':1,'reason':'task ownership','bridge_text':'',
            'skip_only':False, 'new_problem_text':None})) as invoke:
        routed = classify_problem_relationship(current_problem=s['problem'],
            latest_student_message='learner task operation',active_task_state=s)
        invoke.assert_called_once()
        assert invoke.call_args.args[0]['active_task_identity'] == {
            'id':s['id'],'revision':3,'completed':True}
    assert routed['relationship_type']==relation and routed['task_boundary']==decision
    schema = _relationship_response_format(free_mode=True,active_task_id=s['id'])['json_schema']['schema']
    assert 'relationship_type' not in schema['properties']
    correction = schema['properties']['task_boundary']['anyOf'][0]['properties']
    assert correction['relationship_type']['enum']==['same_problem']
    assert correction['task_id']['enum']==[s['id']]


def test_boundary_for_another_task_is_not_silently_applied():
    from unittest.mock import patch
    from ai.problem_relationship import classify_problem_relationship
    state = new_task('Current task.')
    with patch('ai.problem_relationship._invoke_existing_tutor_llm',return_value=json.dumps({
        'task_boundary':{'kind':'correct','task_id':'stale-owner','relationship_type':'same_problem'}})) as invoke:
        result=classify_problem_relationship(current_problem=state['problem'],
            latest_student_message='Correct the original conditions.',active_task_state=state)
    invoke.assert_called_once()
    assert result['classifier_status']=='fallback' and not result['relationship_type']


def test_clarification_to_wrong_work_keeps_one_normalized_instruction_and_focus():
    s = new_task('Please check my work.')
    s['understanding'] = meaning(route='clarify', known_facts=[], goal='', teaching_plan=None)
    s['revision'] = 1
    s['pending'] = {'kind':'referent','question':'Share the problem and work.'}
    m = meaning('solution_attempt', known_facts=['All addends use the same unit.'])
    # A valid instruction can end with an imperative, not a question mark.
    instruction = 'The submitted operation combines different quantities. Use the common unit and combine only the counts.'
    payload,_ = call(response(m, answer=instruction, free_turn={'action':'revise',
        'updates':[{'part':1,'quote':' My computed total. ','verdict':'incorrect'}]}),
        support_for_task(s),current_problem_text=s['problem'],
        curriculum_answer_text=' My computed total. ')
    assert payload['free_grade_outcome']=='incomplete'
    assert payload['answer']==instruction
    assert payload['free_grade_state']['focus']=={'kind':'step','part':1}
    committed=finish_turn(s,payload,payload['answer'])
    assert committed['pending'] is None
    assert committed['teaching'][-1]['reply']==instruction
    assert not committed['completed']


def test_bare_answer_to_a_teaching_step_is_not_promoted_by_an_old_part_label():
    s,_=turn(new_task('Explain and correct the submitted result.'), meaning('task_update'))
    s['grade']['focus']={'kind':'part','part':1}
    s['grade']['last_question']='How many equal parts make one whole?'
    m=meaning('solution_attempt')
    m['learner_contribution']['solution_evidence']=['7']
    payload,_=call(response(m,answer='That identifies the unit. Now combine the counts.',
        free_turn={'action':'step','updates':[],'step_verdict':'correct'}),
        support_for_task(s),current_problem_text=s['problem'],curriculum_answer_text='7')
    assert payload['free_grade_outcome']=='step'
    assert payload['free_grade_state']['step_status']=='correct'
    assert 'Which part' not in payload['answer']
    s=finish_turn(s,payload,payload['answer'])
    assert not s['completed'] and s['id']==payload['task_state']['id']
