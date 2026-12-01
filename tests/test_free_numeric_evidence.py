"""Numeric work constrains one shared verdict, without topic rules or model retries."""
import pytest
from ai.evidence_contract import (free_attempt_state, free_attempt_feedback, free_retry_focus,
                                 _numeric_equality_failure)


@pytest.mark.parametrize('claim', [
    'The perimeter is 8 + 5 + 8 + 5 = 24 cm.', '3/4 ÷ 1/8 = 5',
    '0.1 + 0.2 = 0.4', '(−4) + 7 = 2', '2 + 3 = 5 = 6', '12 / 3 = 5',
])
def test_false_closed_numeric_claims_are_identified(claim):
    assert _numeric_equality_failure(claim)


@pytest.mark.parametrize('claim', [
    '8 + 5 + 8 + 5 = 26 cm.', '0.1 + 0.2 = 0.3', '3/4 ÷ 1/8 = 6',
    'x + 2 = 7', 'x - 2 = 7', 'x = 2 + 3 = 6', '1e2 = 100',
    '1,200 + 2 = 1202', '50% = 0.5', '1 / 3 ≈ 0.33', '1 / 0 = 5',
    '8 cm + 5 cm = 13 cm', '1 1/2 = 3/2', '2**1000000000 = 1',
])
def test_correct_or_unsupported_claims_do_not_get_false_verdicts(claim):
    assert _numeric_equality_failure(claim) is None


def state():
    return {'problem':'Find two quantities.', 'parts':[
        {'prompt':'First quantity', 'status':'correct', 'literal_task':False},
        {'prompt':'Second quantity', 'status':'missing', 'literal_task':False}],
        'focus':{'kind':'step','part':2}}


def test_wrong_work_cannot_complete_word_problem_or_erase_accepted_part():
    old = state()
    text = 'The perimeter is 8 + 5 + 8 + 5 = 24 cm.'
    report = {'action':'answer','updates':[{'part':2,'quote':'24','verdict':'correct'}],
              'next_focus':{'kind':'step','part':2}, 'retry_text':'Correct!'}
    grade, result = free_attempt_state(old['problem'], old, report, text, solution_evidence=[text])
    assert result == 'incomplete'
    assert [p['status'] for p in grade['parts']] == ['correct','incorrect']
    assert old['parts'][1]['status'] == 'missing'
    assert not free_retry_focus(grade,result,report,text)
    feedback = free_attempt_feedback(grade,result,'English/Chinese')
    assert '8 + 5 + 8 + 5 = 24' in feedback and '不相等' in feedback and 'Correct!' not in feedback
    corrected = '8 + 5 + 8 + 5 = 26 cm.'
    fixed, outcome = free_attempt_state(old['problem'],grade,
        {'action':'revise','updates':[{'part':2,'quote':corrected,'verdict':'correct'}]},corrected)
    assert outcome == 'complete'
    assert 'finished' in free_attempt_feedback(fixed,outcome,'English')


def test_same_numeric_evidence_constrains_step_without_completing_problem():
    old = state()
    text = '8 + 5 + 8 + 5 = 24'
    grade, outcome = free_attempt_state(old['problem'],old,
        {'action':'step','step_verdict':'correct'},text,solution_evidence=[text])
    assert outcome == 'step' and grade['step_status'] == 'incorrect'
    assert [p['status'] for p in grade['parts']] == ['correct','missing']
    assert 'not equal' in free_attempt_feedback(grade,outcome,'English')


def test_no_grading_of_task_conditions_help_or_unattributed_quote():
    old = state()
    text = 'Why is this equality wrong: 8 + 5 = 24?'
    grade, outcome = free_attempt_state(old['problem'],old,{'action':'help'},text,
                                       solution_evidence=[text])
    assert outcome == 'help' and grade['parts'] == old['parts']
    grade, outcome = free_attempt_state(old['problem'],old,
        {'action':'step','step_verdict':'correct'},'I used addition.',solution_evidence=['8 + 5 = 24'])
    assert grade['step_status'] == 'correct' and not grade.get('validation_failure')
