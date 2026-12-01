"""One serializable conversation state for an active free-tutoring task.

No mathematics, topic detection, model calls or rendering lives here. The
existing Tutor supplies meaning; these transitions enforce who may change it.
Legacy grading/rendering receive projections, never separate task identities.
"""
from copy import deepcopy
from uuid import uuid4


def new_task(problem, *, task_id=None):
    return {
        'version': 1, 'id': task_id or uuid4().hex, 'revision': 0,
        'original_text': str(problem), 'problem': str(problem),
        'understanding': None, 'grade': {}, 'pending': None,
        'teaching': [], 'work': [], 'last_reply': '', 'completed': False,
    }


def active_task(value, problem):
    """Bind externally selected tasks; wording updates inside a task are local."""
    if (isinstance(value, dict) and value.get('version') == 1
            and value.get('problem') == str(problem)):
        return deepcopy(value)
    return new_task(problem)


def support_for_task(state):
    previous = deepcopy(state.get('understanding'))
    teaching = list(reversed(state.get('teaching') or []))
    grade = deepcopy(state.get('grade') or {})
    if grade:
        grade['problem'] = state['problem']  # Existing grader's wire adapter.
    return {
        'active_task_state': deepcopy(state),
        'previous_problem_understanding': previous,
        'clarification_followup': deepcopy(state.get('pending')),
        'same_problem_followup': bool(state['revision']),
        'same_problem_teaching_plans': [x['plan'] for x in teaching if x.get('plan')],
        'teaching_basis_registry': [
            {'revision': x['revision'], 'basis': x['plan']['mathematical_basis']}
            for x in teaching if x.get('plan', {}).get('mathematical_basis')],
        'same_problem_tutor_replies': [x['reply'] for x in teaching[:3] if x.get('reply')],
        'free_grading': {'opening': not state['revision'], 'previous': grade,
                         'solved': state.get('completed', False)},
    }


def _task_text(understanding):
    return '\n'.join([*understanding.get('known_facts', []),
                      understanding.get('goal', '')]).strip()


def accept_understanding(state, payload, *, student_text=None):
    """Apply one same-call understanding before either teaching or grading.

Follow-ups may change the requested help and teaching focus, but cannot erase
the original facts/goals. Only supplied task information may revise the task.
"""
    result = deepcopy(state)
    current = deepcopy(payload.get('problem_understanding'))
    if not current:
        return result, payload
    if student_text is not None:
        result.setdefault('learner_sources', {})[f"turn:{state['revision'] + 1}"] = str(student_text)
    previous = state.get('understanding') or {}
    contribution = current.get('learner_contribution') or {}
    plan = current.get('teaching_plan')
    if plan and plan.get('basis_reference') is not None:
        reference = plan['basis_reference']
        used = next((x['plan'].get('mathematical_basis') for x in state.get('teaching', [])
                     if x['revision'] == reference), None)
        if not used:
            raise ValueError('Teaching basis does not belong to the active task')
        plan['mathematical_basis'] = deepcopy(used)
        if plan.get('adaptation', {}).get('mode') == 'change_method':
            raise ValueError('Reusing a mathematical basis cannot claim a new method')
    updates_task = bool(contribution.get('task_updates')) or current.get('turn_role') == 'task_update'
    resolves_task = bool(previous.get('route') == 'clarify' and (
        updates_task or current.get('turn_role') == 'solution_attempt'
        or current.get('route') in {'confirmed', 'provisional'}))
    resolves_assumption = bool(previous.get('route') == 'provisional'
                              and current.get('route') == 'confirmed'
                              and (current.get('meaning_grounding') or {}).get('resolution_quote'))
    can_revise = not previous or updates_task or resolves_task or resolves_assumption
    if previous and not can_revise:
        for key in ('known_facts', 'goal', 'goal_evidence', 'topic'):
            current[key] = deepcopy(previous.get(key, current.get(key)))
        # A support request does not silently repair unresolved task conditions.
        if previous.get('premise_check', {}).get('status') == 'conflict':
            for key in ('premise_check', 'route', 'clarification', 'missing_information'):
                current[key] = deepcopy(previous[key])

    # These fields project the same decision; consumers cannot independently
    # choose a clarification kind after the premise check has found a conflict.
    if current.get('premise_check', {}).get('status') == 'conflict':
        current['route'] = 'clarify'
        if current.get('clarification'):
            current['clarification']['kind'] = 'conflict'
    task_changed = bool(previous and can_revise and any(
        current.get(k) != previous.get(k) for k in ('known_facts', 'goal')))
    if task_changed or (resolves_task and current.get('route') != 'clarify'):
        result['problem'] = _task_text(current) or state['problem']
        # Stable original part IDs survive. Evidence for superseded conditions
        # does not; old arithmetic literals must not validate corrected givens.
        grade = result.get('grade') or {}
        if grade:
            grade['parts'] = [dict(prompt=p['prompt'], status='missing', literal_task=False)
                              for p in grade.get('parts', [])]
            grade['focus'] = {}
            grade.pop('step_status', None)
        result['completed'] = False
        result['work'] = [{**x, 'valid_for_current_conditions': False} for x in result.get('work', [])]
    result['understanding'] = current
    current['request'] = result['problem']
    if result.get('grade'):
        result['grade']['problem'] = result['problem']
    payload = {**payload, 'problem_understanding': current,
               'clarification': current.get('clarification'),
               'clarified_request': result['problem'] if current['route'] != 'clarify' else None,
               'task_state': result}
    if plan and current['route'] != 'clarify':
        # One already-normalized teaching response owns both the visible text
        # and the next reply's focus. Do not reconstruct a second reply from
        # legacy raw-answer shape/punctuation tests in the grading envelope.
        report = deepcopy(payload.get('free_turn') or {})
        report['next_focus'] = deepcopy(plan.get('next_focus'))
        report['retry_text'] = str(payload.get('answer') or '').strip()
        # The evidence ledger trims exact quotes. All consumers must compare
        # that same representation; boundary whitespace is not new evidence.
        for update in report.get('updates') or []:
            if isinstance(update, dict) and isinstance(update.get('quote'), str):
                update['quote'] = update['quote'].strip()
        payload['free_turn'] = report
    return result, payload


def finish_turn(previous, payload, reply):
    """Commit understanding, pending question, teaching and grade together."""
    state = deepcopy(payload.get('task_state') or previous)
    if (state['id'], state['revision']) != (previous['id'], previous['revision']):
        raise ValueError('A stale Tutor response cannot update a different task revision')
    state['revision'] += 1
    state['last_reply'] = str(reply)
    understanding = state.get('understanding') or {}
    if understanding.get('route') == 'provisional':
        state['completed'] = False
    clarification = payload.get('clarification')
    if clarification and understanding.get('route') == 'clarify':
        state['pending'] = {**clarification, 'problem': state['problem'],
                            'message_id': f"{state['id']}:{state['revision']}"}
        if state.get('grade'):
            state['grade']['focus'] = {}
    else:
        state['pending'] = None
    grade = payload.get('free_grade_state')
    if isinstance(grade, dict) and grade:
        state['grade'] = {**deepcopy(grade), 'problem': state['problem'], 'last_question': str(reply)}
        if payload.get('free_grade_outcome') in {'complete', 'incomplete'}:
            state['completed'] = payload['free_grade_outcome'] == 'complete'
    contribution = understanding.get('learner_contribution') or {}
    if contribution.get('role') == 'solution_attempt' and contribution.get('solution_evidence'):
        state.setdefault('work', []).append({
            'revision': state['revision'], 'evidence': deepcopy(contribution['solution_evidence']),
            'outcome': payload.get('free_grade_outcome'),
            'valid_for_current_conditions': understanding.get('route') != 'provisional',
        })
    plan = understanding.get('teaching_plan')
    if plan and not clarification:
        state['teaching'].append({'revision': state['revision'], 'plan': deepcopy(plan), 'reply': str(reply)})
    return state
