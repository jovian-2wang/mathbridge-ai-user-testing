import json
from copy import deepcopy
import pytest
from ai.hints.clarification import apply_meaning_grounding, normalize_understanding, understanding_sources
from ai.hints.task_state import new_task, support_for_task, finish_turn, accept_understanding
from test_problem_understanding import understanding, response, call


def test_source_identity_and_text_are_selected_together_not_regenerated():
    from ai.hints.clarification import meaning_grounding_schema
    sources={'turn:2':'It is a rectangle with length 6 cm and width 4 cm.',
             'current':'I want both the area and the perimeter.'}
    schema=meaning_grounding_schema(sources, 'confirmed')['anyOf'][0]['properties']
    candidates=schema['evidence']['items']['anyOf']
    assert [(c['properties']['source_id']['enum'][0],c['properties']['quote']['enum'][0])
            for c in candidates]==list(sources.items())
    assert schema['resolution_quote']['enum']==['',sources['current']]


def test_resolved_goal_updates_shared_state_even_when_learner_asks_for_help():
    state=new_task('I do not understand this.')
    state['understanding']={'route':'clarify','goal':'','known_facts':['length 6 cm','width 4 cm'],
                            'clarification':{'kind':'goal','question':'What would you like to find?'}}
    current=understanding(goal_evidence=['both the area and the perimeter'],
        learner_contribution={'role':'support_request','task_updates':[], 'solution_evidence':[]})
    current.update(goal='Find both area and perimeter',known_facts=['length 6 cm','width 4 cm'])
    result,out=accept_understanding(state,{'problem_understanding':current},
        student_text='I want both the area and the perimeter. Please give a hint.')
    assert result['id']==state['id']
    assert result['understanding']['goal']=='Find both area and perimeter'
    assert 'Find both area and perimeter' in out['clarified_request']


def grounded(mode='tentative', quote='', source='current', resolution=''):
    return {'mode':mode, 'evidence':[{'source_id':source,'quote':quote}] if quote else [],
            'notice':{'en':'You mean the number below the fraction bar.',
                      'zh':'你指的是分数线下面的数。','es':'Te refieres al número bajo la barra de fracción.'}
                     if mode=='tentative' else None,
            'resolution_quote':resolution}


def payload(mode='tentative', **kwargs):
    u=understanding('provisional' if mode=='tentative' else 'confirmed')
    u['meaning_grounding']=grounded(mode,**kwargs)
    return {'problem_understanding':normalize_understanding(u,'English'),
            'answer':'Existing concept, formula and hint.',
            'tutor_visual_output':{'show_visual':True,'svg':'unchanged SVG',
                                  'matched_hint':'Existing paired hint.'}}


def test_grounding_owns_route_and_notice_in_both_paths_without_rewriting_svg():
    p=payload();p['problem_understanding']['route']='confirmed'
    # Normalization derives a tentative route from its source ownership.
    p['problem_understanding']=normalize_understanding(p['problem_understanding'],'English')
    out=apply_meaning_grounding(p,{'current':'What does the lower number mean?'},language='English')
    assert out['problem_understanding']['route']=='provisional'
    assert out['answer'].startswith('For now, I am assuming:')
    assert out['answer'].endswith(p['answer'])
    assert out['tutor_visual_output']['matched_hint'].endswith('Existing paired hint.')
    assert out['tutor_visual_output']['svg']=='unchanged SVG'


@pytest.mark.parametrize('source,quote', [('current','not in the learner text'), ('old_hint','a fraction')])
def test_generated_or_fabricated_sources_cannot_authorize_confirmed_teaching(source,quote):
    out=apply_meaning_grounding(payload('explicit',quote=quote,source=source),
                               {'current':'What does this mean?'},language='English')
    assert out['problem_understanding']['route']=='clarify'
    assert out['clarification']['kind']=='referent'
    assert out['clarified_request'] is None


def test_old_assumption_does_not_self_confirm_after_a_followup():
    previous=payload()['problem_understanding']
    out=apply_meaning_grounding(payload('context',quote='the lower number',source='original'),
        {'current':'Why?', 'original':'What does the lower number mean?'},previous,'English')
    assert out['problem_understanding']['route']=='provisional'
    assert out['problem_understanding']['assumption']==previous['assumption']
    assert 'For now, I am assuming:' in out['answer']


@pytest.mark.parametrize('current', ['Yes, I mean the fraction 3/5.', 'No, I mean the vertical axis.'])
def test_current_learner_confirmation_or_correction_can_resolve_assumption(current):
    out=apply_meaning_grounding(payload('explicit',quote=current,resolution=current),
                               {'current':current},payload()['problem_understanding'],'English')
    assert out['problem_understanding']['route']=='confirmed'
    assert out['answer']=='Existing concept, formula and hint.'


def test_source_ledger_contains_original_and_learner_turns_not_generated_task_summary():
    s=new_task('What does this mean?')
    s['problem']='Generated interpretation of a fraction.'
    s['learner_sources']={'turn:2':'It is the scale beside a chart.'}
    sources=understanding_sources('The axis, yes.',s)
    assert sources=={'current':'The axis, yes.','original':'What does this mean?',
                     'turn:2':'It is the scale beside a chart.'}
    assert 'Generated interpretation' not in json.dumps(sources)


def test_existing_single_call_rejects_assumption_based_completion_and_keeps_hint():
    s=new_task('What does that number mean?')
    u=understanding('provisional',meaning_grounding=grounded(),turn_role='solution_attempt')
    u['learner_contribution']={'role':'solution_attempt','task_updates':[], 'solution_evidence':['My next reply']}
    raw=response(u,free_turn={'action':'answer','updates':[{'part':1,'quote':'My next reply','verdict':'correct'}]},
                 curriculum_evidence_signal='correct',turn_complete=True)
    out,messages=call(raw,support_for_task(s),current_problem_text=s['problem'])
    assert 'understanding_sources' in messages[0].content
    assert out['answer_status']=='understanding_tentative'
    assert not out['is_answer_attempt'] and not out['is_correct_answer'] and not out['turn_complete']
    committed=finish_turn(s,out,out['answer'])
    assert not committed['completed'] and not committed['work'][0]['valid_for_current_conditions']
    assert committed['learner_sources']['turn:1']=='My next reply'


def test_invalid_authority_uses_same_call_clarification_gate_without_image_or_grading():
    u=understanding(meaning_grounding=grounded('explicit',quote='invented referent'))
    out,_=call(response(u,free_turn={'action':'answer','updates':[]}))
    assert out['answer_status']=='clarification_needed'
    assert not out['tutor_visual_output']['show_visual'] and not out['is_answer_attempt']


def test_unresolved_question_cannot_import_an_unsupported_mathematical_category():
    p=payload()
    p['problem_understanding'].update(route='clarify', assumption='',
        clarification={'kind':'referent','question':'Which fraction?', 'options':[]})
    p['problem_understanding']['meaning_grounding']={**grounded('unresolved'),
        'referent_query':{'anchor':{'source_id':'current','quote':'lower number'},
                          'candidates':[{'source_id':'current','quote':'fraction'}]}}
    out=apply_meaning_grounding(p,{'current':'What is the lower number?'},language='English')
    assert 'lower number' in out['clarification']['question']
    assert 'fraction' not in out['clarification']['question']
    assert out['problem_understanding']['missing_information']==[out['clarification']['question']]


def test_multiple_referents_are_drawn_from_actual_sources():
    p=payload()
    p['problem_understanding'].update(route='clarify', assumption='',
        clarification={'kind':'referent','question':'Which fraction?', 'options':[]})
    p['problem_understanding']['meaning_grounding']={**grounded('unresolved'),
        'referent_query':{'anchor':{'source_id':'current','quote':'lower number'},
          'candidates':[{'source_id':'current','quote':s} for s in ('chart A','table B')]}}
    out=apply_meaning_grounding(p,{'current':'I have chart A and table B. What is the lower number?'},language='English')
    assert 'chart A' in out['clarification']['question'] and 'table B' in out['clarification']['question']


def test_competing_supplied_referents_override_premature_confirmation():
    text='I have chart A and table B. What is the lower number?'
    p=payload('explicit',quote=text)
    p['problem_understanding']['meaning_grounding']['referent_scope']={
        'reference':'relative','objects':[
        {'source_id':'current','quote':x} for x in ('chart A','table B')]}
    out=apply_meaning_grounding(p,{'current':text},language='English')
    assert out['problem_understanding']['route']=='clarify'
    assert out['problem_understanding']['learner_request']['referent'] is None
    assert 'chart A' in out['clarification']['question'] and 'table B' in out['clarification']['question']
    assert out['problem_understanding']['teaching_plan'] is None


def test_explicit_collective_request_is_not_split_into_competing_referents():
    text='Compare both chart A and table B.'
    p=payload('explicit',quote=text)
    p['problem_understanding']['meaning_grounding']['referent_scope']={
        'reference':'collective','objects':[
        {'source_id':'current','quote':x} for x in ('chart A','table B')]}
    out=apply_meaning_grounding(p,{'current':text},language='English')
    assert out['problem_understanding']['route']=='confirmed'


@pytest.mark.parametrize('learner_text,enabled,expected', [
    ('Show the first numbered part.', True, 'confirmed'),
    ('Show part 2.', True, 'confirmed'),
    ('Show the first numbered part.', False, 'clarify'),
    ('Show that part.', True, 'clarify'),
    ('Show part 1 or part 2.', True, 'clarify'),
    ('Show part 9.', True, 'clarify'),
    ('Do not show the first part.', True, 'clarify'),
    ('Show the first part or the second part.', True, 'clarify'),
])
def test_topic2_numbered_choice_requires_one_explicit_existing_part(learner_text, enabled, expected):
    course='1. Three separate segments.\n2. A triangle ABC.'
    p=payload('explicit',quote=learner_text)
    p['problem_understanding']['meaning_grounding']['referent_scope']={
        'reference':'relative','objects':[
            {'source_id':'course','quote':q} for q in course.splitlines()]}
    out=apply_meaning_grounding(p,{'current':learner_text,'course':course},language='English',
                               numbered_course_selection=enabled)
    assert out['problem_understanding']['route']==expected


@pytest.mark.parametrize('goal,route', [('What is the lower number?','clarify'),
                                      ('What is the lower number in chart A?','confirmed')])
def test_named_label_requires_a_unique_target_in_goal_evidence(goal,route):
    text='I have chart A and table B. '+goal
    p=payload('explicit',quote=text)
    p['problem_understanding']['goal_evidence']=[goal]
    p['problem_understanding']['meaning_grounding']['referent_scope']={
        'reference':'named','objects':[
        {'source_id':'current','quote':x} for x in ('chart A','table B')]}
    out=apply_meaning_grounding(p,{'current':text},language='English')
    assert out['problem_understanding']['route']==route


def test_current_short_selection_resolves_the_existing_full_object_description():
    original='I see a fraction 2/7 and a vertical axis labeled 10, 20, 30.'
    current='I mean the 10 at the bottom of the vertical axis.'
    p=payload('context',quote=original,source='original',resolution=current)
    p['problem_understanding']['goal_evidence']=['What does the lower number mean?']
    p['problem_understanding']['meaning_grounding']['referent_scope']={
        'reference':'named','selected_name':'vertical axis','objects':[{'source_id':'original','quote':q} for q in
            ('a fraction 2/7','a vertical axis labeled 10, 20, 30')]}
    out=apply_meaning_grounding(p,{'original':original,'current':current},language='English')
    assert out['problem_understanding']['route']=='confirmed'


@pytest.mark.parametrize('selected_name', ['vertical graph axis', '0 at the bottom of the vertical graph axis'])
def test_pending_referent_uses_current_selection_not_old_goal_or_common_words(selected_name):
    original='I see the fraction 3/5 and a vertical graph axis labeled 0, 5, 10.'
    current='I mean the 0 at the bottom of the vertical graph axis.'
    p=payload('context',quote=current)
    p['problem_understanding']['goal_evidence']=['What does the bottom number mean?']
    p['problem_understanding']['learner_request']={'referent':'vertical graph axis',
        'purpose':'understand the bottom label', 'evidence':[current]}
    p['problem_understanding']['meaning_grounding']['referent_scope']={
        'reference':'named','selected_name':selected_name,'objects':[
            {'source_id':'original','quote':q} for q in
            ('the fraction 3/5','a vertical graph axis labeled 0, 5, 10')]}
    out=apply_meaning_grounding(p,{'original':original,'current':current},
        {'route':'clarify','clarification':{'kind':'referent'}},'English')
    assert out['problem_understanding']['route']=='confirmed'
    assert out['problem_understanding']['goal_evidence']==[current]


def test_shared_article_cannot_bind_an_unnamed_target():
    text='I see the fraction 3/5 and a vertical graph axis. What is the bottom number?'
    p=payload('explicit',quote=text)
    p['problem_understanding']['goal_evidence']=['What is the bottom number?']
    p['problem_understanding']['meaning_grounding']['referent_scope']={
        'reference':'named','selected_name':'the bottom number','objects':[
            {'source_id':'current','quote':q} for q in ('the fraction 3/5','a vertical graph axis')]}
    assert apply_meaning_grounding(p,{'current':text},language='English')['problem_understanding']['route']=='clarify'


def test_selected_part_and_containing_object_share_one_identity():
    original='I see the fraction 3/5 and a vertical graph axis labeled 0, 5, 10.'
    current='I mean the 0 at the bottom of the vertical graph axis.'
    p=payload('context',quote=current)
    p['problem_understanding']['learner_request']={'referent':'vertical graph axis',
        'purpose':'understand its bottom label','evidence':[current]}
    p['problem_understanding']['meaning_grounding']['referent_scope']={
        'reference':'named','selected_name':'0 at the bottom of the vertical graph axis',
        'objects':[{'object_id':'f','source_id':'original','quote':'the fraction 3/5'},
                   {'object_id':'g','source_id':'original','quote':'a vertical graph axis labeled 0, 5, 10'},
                   {'object_id':'g','source_id':'current','quote':'the 0 at the bottom of the vertical graph axis'}]}
    out=apply_meaning_grounding(p,{'original':original,'current':current},
        {'route':'clarify','clarification':{'kind':'referent'}},'English')
    assert out['problem_understanding']['route']=='confirmed'
    assert out['problem_understanding']['goal_evidence']==[current]


def test_solution_attempt_keeps_the_active_request_selection_evidence():
    original='I see the fraction 2/7 and a vertical graph axis labeled 10, 20, 30.'
    selection='I mean the 10 at the bottom of the vertical graph axis.'
    answer='The next labeled tick is 20, which is 10 more.'
    p=payload('context',quote=selection,source='turn:2')
    p['problem_understanding'].update(goal_evidence=[],turn_role='solution_attempt',
        learner_request={'referent':'vertical graph axis','purpose':'understand its label','evidence':[selection]})
    p['problem_understanding']['meaning_grounding']['referent_scope']={
        'reference':'named','selected_name':'the 10 at the bottom of the vertical graph axis',
        'objects':[{'object_id':'f','source_id':'original','quote':'the fraction 2/7'},
                   {'object_id':'g','source_id':'original','quote':'a vertical graph axis labeled 10, 20, 30'}]}
    out=apply_meaning_grounding(p,{'original':original,'turn:2':selection,'current':answer},
        {'route':'confirmed'},'English')
    assert out['problem_understanding']['route']=='confirmed'
    assert out['problem_understanding']['goal_evidence']==[selection]


def test_answer_evidence_does_not_replace_prior_confirmed_request_ownership():
    original='I see the fraction 3/5 and a vertical graph axis labeled 0, 5, 10.'
    selection='I mean the 0 at the bottom of the vertical graph axis.'
    answer='The next tick shows 5; the bottom label is zero.'
    p=payload('context',quote=selection,source='turn:2')
    p['problem_understanding'].update(goal_evidence=[answer],turn_role='solution_attempt',
        learner_request={'referent':'vertical graph axis','purpose':'read the label','evidence':[answer]},
        learner_contribution={'task_updates':[],'solution_evidence':[answer],'role':'solution_attempt'})
    p['problem_understanding']['meaning_grounding']['referent_scope']={
        'reference':'named','selected_name':'the 0 at the bottom of the vertical graph axis',
        'objects':[{'object_id':'f','source_id':'original','quote':'the fraction 3/5'},
                   {'object_id':'g','source_id':'original','quote':'a vertical graph axis labeled 0, 5, 10'}]}
    previous={'route':'confirmed','learner_request':{'evidence':[selection]}}
    out=apply_meaning_grounding(p,{'original':original,'turn:2':selection,'current':answer},previous,'English')
    assert out['problem_understanding']['route']=='confirmed'
    assert out['problem_understanding']['learner_request']['evidence']==[selection]


@pytest.mark.parametrize('language,notice', [('English/Chinese','我先按这个意思理解'),('English/Spanish','Por ahora')])
def test_assumption_disclosure_uses_requested_languages(language,notice):
    out=apply_meaning_grounding(payload(),{'current':'Question'},language=language)
    assert notice in out['answer'] and notice in out['tutor_visual_output']['matched_hint']
