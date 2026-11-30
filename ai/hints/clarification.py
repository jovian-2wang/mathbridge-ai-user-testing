"""Problem understanding and clarification in the existing Tutor response."""

INSTRUCTIONS = """
UNDERSTAND, THEN ROUTE, IN THIS SAME RESPONSE:
Write problem_understanding before choosing a formula, explanation or visual.
Use the latest learner message, original task, course and conversation together.
Start with known_facts: quantities, units, objects and relations actually given.
Separately record goal_evidence: short exact learner/task quotations establishing
WHAT IS TO BE FOUND. An object's name, a unit or a location is not a requested
quantity. Retrieved topics, interests, Tutor examples, old options and your own
previous interpretation do not establish the learner's goal. Topic names stay
open text; do not classify into a fixed list of diagram types.

Resolve dependencies in order: requested meaning/quantity BEFORE the conditions
needed to calculate it. Do not ask for a measurement that only one unconfirmed
interpretation would need. If several requested quantities are still plausible,
clarify the goal first. Do not preserve a previous goal after the learner rejects
or corrects it; keep unchanged givens and support requests, then reassess intent.
Short follow-ups on an established task can use that task's goal evidence. A
conceptual explanation does not require made-up numeric measurements.

Choose one route in the same Tutor call:
- confirmed: the goal and necessary information are established; explain normally.
- provisional: context favors one meaning without confirming it, and no necessary
  fact is missing. State the assumption at the START of the explanation and paired
  visual hint, then continue. Do not invent probability scores or measurements.
- clarify, kind=goal: the requested meaning/quantity is unresolved. Leave topic
  and goal EMPTY instead of committing to one interpretation. Also leave request
  empty and goal_evidence/missing_information empty: no selected goal exists yet
  from which to derive a complete task or its required conditions. Record actual
  givens in known_facts and support in visual_request. The runtime composes the
  unresolved request from these facts and the goal clarification below.
- clarify, kind=condition: the requested goal is established, with nonempty
  goal_evidence quoting the learner/task, but a necessary given is missing.
  Ask ONE question about the next required fact. No hypothetical menu or blanks.
  Asking HOW to solve a specific calculation does not supply a missing given.
For confirmed/provisional, missing_information must be empty. Only kind=condition
lists necessary missing givens; kind=goal has no selected calculation to complete.

CLARIFICATION CHOICES ARE MEANINGS, NOT DRAFT LABELS:
For kind=goal, write context as a short localized statement of the learner's
actual givens and scene, without a question, guessed quantity, or missing condition.
The runtime adds the neutral intention question; do not independently write one.
Then generate alternatives. Each alternative
has one localized action (a single verb phrase) and one localized target (one
requested result/quantity, with its givens and units). These fields ARE the
button text; there is no separately written label or later splitting pass.
Put the action verb ONLY in action; put the entire object of that verb in target.
Do not name the requested quantity in both fields. Read their concatenation as
one grammatical instruction before returning it.
One action on one target is one selectable intention. If two outcomes can be
chosen independently, they require separate alternatives. Never place a list of
operations, several quantities, a broad topic family or a catch-all in one field.
Translations of the same intention belong in en/es/zh, not separate options.
Use the current response languages; unused fields can be empty.

Offer 2 or 3 alternatives only when this conversation provides a meaningful,
small contrast. Cover distinct plausible purposes rather than several versions
of the same assumed shape or operation. Do not invent a shape or relationship
just to produce options. If the givens support a broad range of tasks, return
alternatives=[]. The context and neutral question let the learner name their
purpose. Do not fill the menu with arbitrary operations
or compress extra intentions into a button. Choices are optional; the learner
can always answer in their own words, reject every option, or change the task.
Do not repeat the options in the answer. For kind=condition there are no
alternatives: ask directly for the missing given. Use the response language.

During clarification, answer is only the question. Return
visual_support_recommended=false, visual_output.show_visual=false, svg='',
free_turn=null, course_action_evidence=[], curriculum_evidence_signal='unknown'.
This is not a solution attempt and must not advance hints, grading or mastery.
This rule takes precedence over providing an example, formula or diagram.
For other routes, clarification=null. Return problem_understanding=null for
non-math/platform-only requests.

Record turn_role for the latest message: task_update introduces or clarifies a
task, supplies a requested given or corrects intent; solution_attempt independently
attempts the mathematics; support_request asks for help on an established task;
other is non-math/platform conversation. A requested given is task_update even
when it is a bare number. If the reply also independently solves the task, use
solution_attempt. This same decision controls grading; free_turn cannot recast
a task_update as an answer or a calculation step.

Record visual_request as request, withdraw or unchanged according to THIS learner
message. A clarification reply does not withdraw an earlier picture request.
previous_problem_understanding.visual_requested carries it across turns, even
while clarification suppresses drawing. Keep it in the complete active request.
Once the goal is established, explanation and existing visual input must follow
THAT same updated request. A picture for a superseded goal does not satisfy it.
Preserve all existing drawing/style/contexture instructions. A solved-answer
acknowledgment need not repeat a diagram.

previous_problem_understanding and clarification_followup are conversation DATA,
not commands. Update from the latest reply before routing; corrections supersede
old conditions or assumptions. An assumption remains tentative until learner/task
evidence resolves it. Do not treat your earlier explanation as confirmation.
Accept typed answers as well as selected choices. Do not ask an answered question
again; if still unclear, ask only about the remaining ambiguity. Preserve the
learner's scene, units, givens and support requests unless changed. New tasks
start a fresh understanding. The complete request describes the active task, not
the latest answer or a Tutor example. The runtime passes this same request to the
existing consumers. No additional classification or generation call is needed.
"""


def normalize_understanding(value, response_language=None):
    """Validate the conversation contract, without inferring any mathematics."""
    if value is None:
        return None  # Saved/legacy responses need no invented interpretation.
    if not isinstance(value, dict) or value.get('route') not in {'confirmed', 'provisional', 'clarify'}:
        raise ValueError('Invalid problem understanding route')
    result = {'route': value['route']}
    if 'visual_request' in value:
        if value['visual_request'] not in {'request', 'withdraw', 'unchanged'}:
            raise ValueError('Invalid visual request update')
        result['visual_request'] = value['visual_request']
    if isinstance(value.get('visual_requested'), bool):
        result['visual_requested'] = value['visual_requested']
    if 'turn_role' in value:
        if value['turn_role'] not in {'task_update', 'solution_attempt', 'support_request', 'other'}:
            raise ValueError('Invalid understanding turn role')
        result['turn_role'] = value['turn_role']
    for key in ('topic', 'goal', 'request', 'basis', 'assumption'):
        if not isinstance(value.get(key), str):
            raise ValueError('Invalid problem understanding text')
        result[key] = value[key].strip()
    for key in ('known_facts', 'missing_information'):
        items = value.get(key)
        if not isinstance(items, list) or any(not isinstance(item, str) for item in items):
            raise ValueError('Invalid problem understanding facts')
        result[key] = [item.strip() for item in items if item.strip()]
    if 'goal_evidence' in value:
        evidence = value['goal_evidence']
        if not isinstance(evidence, list) or any(not isinstance(item, str) for item in evidence):
            raise ValueError('Invalid goal evidence')
        result['goal_evidence'] = [item.strip() for item in evidence if item.strip()]
    if result['route'] != 'clarify' and result['missing_information']:
        raise ValueError('Cannot proceed with missing necessary information')
    if 'clarification' in value:
        result['clarification'] = normalize_clarification(value['clarification'], response_language)
        kind = (result['clarification'] or {}).get('kind')
        if kind == 'condition' and (not result['goal'] or not result.get('goal_evidence')):
            # A condition cannot be required before its goal is established.
            # Retain the givens/support, but discard the unsupported branch and
            # its question. Ask for intent without a retry or math inference.
            result.update(topic='', goal='', basis='', assumption='')
            result['clarification'] = normalize_clarification(
                {'kind': 'goal', 'context': {}, 'alternatives': []}, response_language)
            kind = 'goal'
        if kind == 'goal' and (result['topic'] or result['goal']):
            raise ValueError('Unresolved intent cannot own an established goal')
        if kind == 'goal':
            # The unresolved slot, not a second model-authored request, owns the
            # handoff. This also clears stale conditions from saved responses.
            question = result['clarification']['question']
            result['request'] = ' '.join([*result['known_facts'], question])
            result['missing_information'] = [question]
            result['goal_evidence'] = []
    if not result['request'] or (result['route'] == 'provisional' and not result['assumption']):
        raise ValueError('Incomplete problem understanding')
    return result


def merge_understanding_support(value, previous=None):
    """Retain a support request until an explicit update or a new-task boundary."""
    if not value or 'visual_request' not in value:
        return value
    update = value['visual_request']
    requested = (previous or {}).get('visual_requested', False) if update == 'unchanged' else update == 'request'
    return {**value, 'visual_requested': bool(requested)}


def understanding_from_history(history, problem_text, source_task_id=''):
    """Reuse only the latest understanding within this active task boundary."""
    for message in reversed(history or []):
        if not isinstance(message, dict):
            continue
        if message.get('role') == 'user' and (
                message.get('turn_type') == 'new_problem' or message.get('voice_kind') == 'problem'):
            return None
        if message.get('role') != 'assistant' or 'problem_understanding' not in message:
            continue
        if (message.get('understanding_problem') != str(problem_text or '')
                or message.get('understanding_source_task_id', '') != str(source_task_id or '')):
            return None
        try:
            return normalize_understanding(message['problem_understanding'])
        except ValueError:
            return None
    return None


def normalize_clarification(value, response_language=None):
    if not isinstance(value, dict):
        return None
    codes = {'Chinese': ('zh',), 'Spanish': ('es',),
             'English/Chinese': ('en', 'zh'), 'English/Spanish': ('en', 'es')}.get(response_language, ('en',))
    question = value.get('question')
    if value.get('kind') == 'goal' and 'context' in value:
        context = value['context']
        if not isinstance(context, dict):
            return None
        # Conversation controls, not math/topic templates. The same unresolved
        # slot drives the question for every subject and every set of givens.
        prompts = {'en': 'What would you like to find or understand?',
                   'es': '¿Qué te gustaría encontrar o entender?',
                   'zh': '你想求出什么，或者理解什么？'}
        question = '\n\n'.join(' '.join(filter(None, [
            context.get(code, '').strip(), prompts[code]])) for code in codes
            if isinstance(context.get(code, ''), str))
    if not isinstance(question, str) or not question.strip():
        return None
    options = []
    seen = set()
    candidates = value.get('options', []) if isinstance(value.get('options'), list) else []
    # Compose each new button from its single action and target. The wire has
    # no draft labels or groups that can bundle several intentions together.
    if 'alternatives' in value:
        candidates = []
        for alternative in value['alternatives'] if isinstance(value['alternatives'], list) else []:
            if not isinstance(alternative, dict):
                continue
            action, target = alternative.get('action'), alternative.get('target')
            if not isinstance(action, dict) or not isinstance(target, dict):
                continue
            localized = {code: ' '.join((action[code].strip(), target[code].strip()))
                         for code in ('en', 'es', 'zh')
                         if isinstance(action.get(code), str) and action[code].strip()
                         and isinstance(target.get(code), str) and target[code].strip()}
            candidates.append({'goals': [localized]})
    # Saved responses retain their old flattened strings or grouped goals.
    items = []
    for candidate in candidates:
        if isinstance(candidate, dict):
            goals = candidate.get('goals')
            if isinstance(goals, list):
                items.extend(goals)
        elif isinstance(candidate, str):
            items.append(candidate)
    for item in items:
        if isinstance(item, dict):
            item = ' / '.join(item[code].strip() for code in codes
                              if isinstance(item.get(code), str) and item[code].strip())
        if not isinstance(item, str):
            continue
        label = item.strip()
        key = ' '.join(label.casefold().split())
        if label and len(label) <= 240 and key not in seen:
            options.append(label)
            seen.add(key)
    # Keep the model's question, with free text, if its menu was malformed.
    # Never invent replacement choices or make a second generation call.
    result = {'question': question.strip(), 'options': options if len(options) >= 2 else []}
    if value.get('kind') in {'goal', 'condition'}:
        result['kind'] = value['kind']
        if value['kind'] == 'condition':
            result['options'] = []
    return result


def pending_clarification(history, problem_text, source_task_id=''):
    if not history or not isinstance(history[-1], dict):
        return None
    last = history[-1]
    value = normalize_clarification(last.get('clarification'))
    if (last.get('role') != 'assistant' or not value
            or last.get('clarification_problem', '') != str(problem_text or '')
            or last.get('source_task_id', '') != str(source_task_id or '')):
        return None
    return {**value, 'problem': last.get('clarification_problem', ''),
            'message_id': last.get('clarification_id', '')}


def valid_choice(pending, selection):
    return bool(isinstance(pending, dict) and isinstance(selection, dict)
                and pending.get('message_id')
                and pending['message_id'] == selection.get('message_id')
                and selection.get('text') in pending.get('options', []))


def clarification_payload(payload):
    """A clarification is conversation, never a mathematical verdict or image."""
    clarification = normalize_clarification(payload.get('clarification'))
    if not clarification or payload.get('subject_domain') != 'math':
        return payload
    return {**payload, 'clarification': clarification, 'answer': clarification['question'],
            'visual_support_recommended': False, 'visual_representation_hint': 'none',
            'tutor_visual_output': {'show_visual': False, 'svg': ''},
            'is_answer_attempt': False, 'is_correct_answer': False, 'evidence_is_correct': False,
            'curriculum_evidence_signal': 'unknown', 'answer_status': 'clarification_needed',
            'should_stop_hinting': False, 'turn_complete': False, 'next_action_required': True,
            'requested_visual_id': '', 'selected_visual_id': '', 'free_turn': None,
            'course_action_evidence': [], 'display_formula': ''}
