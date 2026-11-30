import json
from types import SimpleNamespace
from unittest.mock import patch

from ai.hints.clarification import normalize_clarification, pending_clarification, valid_choice
from ai.hints import tutor_chain


QUESTION = {'question': 'What would you like to find?',
            'options': ['Compare the two quantities.', 'Find their total.']}


def wire(**changes):
    return {'answer': 'A guessed explanation', 'subject_domain': 'math',
            'student_intent': 'request_hint', 'clarification': QUESTION,
            'visual_support_recommended': True,
            'visual_output': {'show_visual': True, 'svg': '<svg/>'}, **changes}


def call_model(response, **kwargs):
    with patch.object(tutor_chain, 'ChatOpenAI') as model, \
            patch.object(tutor_chain, 'textbook_hint_references', return_value=[]):
        model.return_value.invoke.return_value = SimpleNamespace(content=json.dumps(response), response_metadata={})
        result = tutor_chain.get_tutor_response_payload_with_context(
            kwargs.pop('user_message', 'Can you help with these quantities?'), [],
            response_language='English', **kwargs)
        model.return_value.invoke.assert_called_once()
        messages = model.return_value.invoke.call_args.args[0]
    return result[0], messages


def test_clarification_does_not_grade_draw_or_advance_a_hint():
    payload, _ = call_model(wire(student_intent='answer_attempt',
        free_turn={'action': 'answer', 'parts': ['original'],
                   'updates': [{'part': 1, 'quote': '2', 'verdict': 'incorrect'}]}),
        hint_level=2, current_problem_text='original',
        support_request_context={'free_grading': {'previous': {}}})
    assert payload['answer'] == QUESTION['question']
    assert payload['answer_status'] == 'clarification_needed'
    assert payload['is_answer_attempt'] is False
    assert payload['tutor_visual_output']['show_visual'] is False
    assert payload['course_action_evidence'] == []
    assert 'free_grade_state' not in payload
    assert 'learning_state' not in payload


def test_clarification_never_translates_the_discarded_draft_answer():
    with patch.object(tutor_chain, 'enforce_response_language', side_effect=AssertionError('Extra language call')):
        payload, _ = call_model(wire(answer='A draft that will not be shown.'))
    assert payload['answer'] == QUESTION['question']


def test_clear_reply_keeps_its_original_visual_and_makes_one_tutor_call():
    svg = '<svg viewBox="0 0 200 100"><circle cx="70" cy="50" r="20" fill="#ee9344"/></svg>'
    response = wire(clarification=None, answer='Consider the equal units.',
                    visual_output={'show_visual': True, 'svg': svg})
    payload, _ = call_model(response)
    assert payload['clarification'] is None
    assert payload['tutor_visual_output']['show_visual'] is True
    assert '#ee9344' in payload['tutor_visual_output']['svg']


def test_own_words_and_new_intention_reach_the_existing_call_with_original_context():
    pending = {**QUESTION, 'problem': 'Two quantities: 13 and 29', 'message_id': 'turn-a'}
    for reply in ['Compare them.', 'Neither; I meant their product.', 'New question: explain perimeter.']:
        payload, messages = call_model(wire(clarification=None, clarified_request=reply),
            user_message=reply, support_request_context={'clarification_followup': pending})
        assert payload['clarified_request'] == reply
        system = messages[0].content
        assert '13 and 29' in system and QUESTION['question'] in system
        assert reply in messages[-1].content


def test_duplicate_or_invalid_choices_never_become_a_forced_single_choice():
    assert normalize_clarification({'question': 'Which meaning?', 'options': [' A ', 'a', None]}) == {
        'question': 'Which meaning?', 'options': []}
    assert normalize_clarification(None) is None
    assert normalize_clarification({'question': '', 'options': ['a', 'b']}) is None


def test_choices_expire_after_reply_switch_task_or_switch_problem():
    message = {'role': 'assistant', 'clarification': QUESTION, 'clarification_id': 'q1',
               'clarification_problem': 'original', 'source_task_id': 'source-a'}
    pending = pending_clarification([message], 'original', 'source-a')
    assert valid_choice(pending, {'message_id': 'q1', 'text': QUESTION['options'][0]})
    assert not valid_choice(pending, {'message_id': 'old', 'text': QUESTION['options'][0]})
    assert not valid_choice(pending, {'message_id': 'q1', 'text': 'Not an offered option'})
    assert pending_clarification([message], 'changed', 'source-a') is None
    assert pending_clarification([message], 'original', 'source-b') is None
    assert pending_clarification([message, {'role': 'user', 'content': 'my own words'}], 'original', 'source-a') is None


def test_schema_uses_nullable_dynamic_choices_not_a_math_topic_enum():
    props = tutor_chain._tutor_response_format()['json_schema']['schema']['properties']
    assert list(props)[0] == 'problem_understanding'
    assert 'clarification' not in props and 'clarified_request' not in props
    choice = props['problem_understanding']['anyOf'][2]['properties']['clarification']
    options = choice['properties']['alternatives']
    assert options['items']['properties'] == {
        'action': {'$ref': '#/$defs/localized'}, 'target': {'$ref': '#/$defs/localized'}}
    assert 'draft_options' not in choice['properties']
    assert 'options' not in choice['properties']
    assert options['maxItems'] == 3


def test_alternative_intentions_become_separate_buttons_without_keyword_rules():
    result = normalize_clarification({'question': 'What would you like to find?', 'options': [
        {'goals': ['Find the combined amount.', 'Find the difference.']},
        {'goals': ['Show where the pair belongs.', 'Find the combined amount.']}]})
    assert result['options'] == ['Find the combined amount.', 'Find the difference.', 'Show where the pair belongs.']


def test_structured_intentions_use_the_same_single_tutor_response():
    payload, _ = call_model(wire(clarification={'question': 'Which goal?', 'options': [
        {'goals': [{'en':'Compare the given quantities.','zh':'比较已知数量。','es':''}]},
        {'goals': [{'en':'Find the total.','zh':'求总数。','es':''}, {'en':'Find the difference.','zh':'求差。','es':''}]}]}))
    assert payload['clarification']['options'] == ['Compare the given quantities.', 'Find the total.', 'Find the difference.']


def test_translations_of_one_goal_stay_on_one_button():
    raw={'question':'Which goal?', 'options':[
        {'goals':[{'en':'Compare the quantities.','zh':'比较数量。','es':''}]},
        {'goals':[{'en':'Find their total.','zh':'求总数。','es':''}]}]}
    result=normalize_clarification(raw,'English/Chinese')
    assert result['options']==['Compare the quantities. / 比较数量。','Find their total. / 求总数。']


def test_draft_labels_are_never_used_as_buttons():
    result=normalize_clarification({'question':'Which intention?',
        'draft_options':[{'en':'Find the total or the difference.','zh':'求总数或差。','es':''}],
        'options':[{'goals':[{'en':'Find the total.','zh':'求总数。','es':''},
                             {'en':'Find the difference.','zh':'求差。','es':''}]}]},'English/Chinese')
    assert result['options']==['Find the total. / 求总数。','Find the difference. / 求差。']


def test_atomic_choices_are_composed_without_an_independent_label_or_splitter():
    raw = {'kind': 'goal', 'question': 'What do you want to find?',
           'options': ['A stale combined label'], 'alternatives': [
               {'action': {'en': 'Find', 'es': 'Hallar', 'zh': '求'},
                'target': {'en': 'the total', 'es': 'el total', 'zh': '总数'},
                'label': 'Find the total or difference'},
               {'action': {'en': 'Find', 'es': 'Hallar', 'zh': '求'},
                'target': {'en': 'the difference', 'es': 'la diferencia', 'zh': '差'}}]}
    result = normalize_clarification(raw, 'English/Chinese')
    assert result['options'] == ['Find the total / 求 总数', 'Find the difference / 求 差']
    assert normalize_clarification(result)['options'] == result['options']


def test_open_goal_question_does_not_fabricate_a_menu_and_conditions_have_none():
    raw = {'kind': 'goal', 'question': 'What do you want to find using these quantities?',
           'alternatives': [], 'options': ['Stale A', 'Stale B']}
    assert normalize_clarification(raw)['options'] == []
    raw = {'kind': 'condition', 'question': 'What is the other length?',
           'options': ['Invented A', 'Invented B']}
    assert normalize_clarification(raw)['options'] == []


def test_legacy_decomposition_does_not_silently_drop_distinct_intentions():
    goals = ['Find one result', 'Find a different result', 'Compare quantities', 'Explain a relationship']
    assert normalize_clarification({'question': 'Which goal?',
                                   'options': [{'goals': goals}]})['options'] == goals


def test_goal_slot_controls_question_even_if_an_independent_draft_asks_a_condition():
    raw = {'kind': 'goal', 'context': {'en': 'Two given lengths.', 'es': '', 'zh': '两个已知长度。'},
           'alternatives': [], 'question': 'What is the height?'}
    result = normalize_clarification(raw, 'English/Chinese')
    assert result['question'] == ('Two given lengths. What would you like to find or understand?'
                                  '\n\n两个已知长度。 你想求出什么，或者理解什么？')
    assert normalize_clarification(result) == result
    assert result['options'] == []
