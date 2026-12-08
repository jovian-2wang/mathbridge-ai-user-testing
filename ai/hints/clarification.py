"""Problem understanding and clarification in the existing Tutor response."""
import re
from difflib import SequenceMatcher

INSTRUCTIONS = """
UNDERSTAND, THEN ROUTE, IN THIS SAME RESPONSE:
Write problem_understanding before choosing a formula, explanation or visual.
Use the latest learner message, original task, course and conversation together.
Establish meaning_grounding FIRST. understanding_sources contains verbatim,
source-ID-addressed learner/task data, never your earlier interpretation.
Within it, record referent_scope BEFORE choosing mode. objects inventories the
distinct mathematical objects actually supplied in the active learner/task
sources, using source-addressed short names. Inventory them before deciding
which one the question is about; do not omit an object as irrelevant based on
your preferred interpretation. Measurements/parts of one object are not separate
objects. Each object entry has object_id: a stable identity reused across
turns from the active task's earlier referent_scope. Repeated descriptions,
selected parts and corrected labels of that SAME object reuse its object_id;
they are source mentions of one object, never additional competing objects.
A genuinely different supplied object gets a different object_id. Then classify
the learner's reference as named (the requested object is
explicitly named), relative (a position, demonstrative or unnamed part), or
collective (the learner explicitly asks about the objects together). A convention
does not turn a relative reference into a named reference. Multiple supplied
objects plus a relative reference require clarification; the runtime enforces it.
For a named reference, selected_name is the exact object name/span shared by
the object's source quote and the learner's actual request for help. Quote the
name, not incidental connecting words or a name mentioned only in the setup.
Use an empty selected_name for relative/collective references. When a learner
answers a pending referent clarification, update learner_request.evidence and
goal_evidence to that CURRENT selection; do not keep the old ambiguous request
as the sole target evidence. This resolves the pending referent in the same task.
Use mode=explicit only when those words establish the intended object AND goal;
mode=context only when an established object in the ACTIVE task resolves them.
Quote the source that establishes that meaning, not merely the words being
interpreted. A location, relative position, vague name or demonstrative can
identify a PART without establishing what object/system it belongs to. A common
convention can favor an interpretation but cannot supply that missing authority.
Use mode=tentative if one conventional meaning permits useful conceptual help
without inventing necessary givens. Put the unconfirmed interpretation in notice
in the requested languages. The runtime displays this notice before BOTH normal
and visual explanations; do not write a second assumption notice in the hint.
Use mode=unresolved and clarify when no meaning is sufficiently supported or the
missing information changes what can be validly explained/calculated.
The notice is a routing disclosure, not a replacement for the existing hint.
Keep assumed meaning OUT of known_facts. Record only actual givens there.
An earlier Tutor explanation, example, or provisional interpretation is NEVER
confirmation. While a previous interpretation is tentative, set resolution_quote
only to exact words in the CURRENT learner message that confirm or replace that
meaning. Asking why, requesting another explanation, doing a calculation under
the assumption, or merely continuing the conversation does not confirm it.
Use an empty resolution_quote until it is resolved. A direct confirmation or
correction can establish meaning even without changing numeric givens.
For meaning_grounding.evidence select the source entries supplied by the schema;
their full text is fixed, not a paraphrase to regenerate. resolution_quote is
either the complete CURRENT learner message when it resolves meaning, or empty.
The shorter referent_query anchors must occur verbatim in their named sources.
Do not cite interests, retrieved illustrative examples or generated task summaries
as authority for the learner's intended meaning. These provenance decisions,
not independent confidence labels, control confirmed/provisional routing.
First resolve learner_request: purpose is the kind of help actually requested;
referent identifies the actual task, expression, step or concept this help is
about, using the current task and conversation; evidence quotes the learner.
An explicit new-task announcement can introduce an incomplete task. Do not
resolve its missing object by borrowing the completed previous task. A new
question explicitly ABOUT that previous task, however, keeps that referent.
These are different slots. A request to explain an error already has a purpose
even when its work is absent. If the referent cannot be identified, set it to
null and use kind=referent. Do not fill it with 'an unspecified problem', the
learner's purpose, a request to supply the problem, or an invented example.
The clarification must preserve that same uncertainty: do not name a containing
object or restrict the answer to a mathematical category that the sources have
not established. Refer to the learner's own part description and ask where it
appears. Only offer named referents when those candidates actually occur in the
active learner/task sources. A likely interpretation is not a confirmed scope
for a question any more than it is for an explanation.
For referent clarification, write referent_query using source-addressed quotes:
anchor is the learner's own short description of the unresolved part; candidates
are distinct possible objects explicitly present in the active sources, or [].
Do not populate candidates with conventional guesses. The runtime composes the
question from these verified spans, so no invented category restricts the reply.
If the actual object is available but what to find about it is open, use
kind=goal. That branch requires an identified referent; it is not a fallback
for every missing detail. Resolve the referent BEFORE selecting goal evidence.
Before combining the task facts, assign the latest message's evidence in
learner_contribution. task_updates quotes introduced/corrected givens or intent;
solution_evidence quotes the learner's independently submitted answer, operation,
or argument. These are different sources even if they contain the same value.
A value explicitly supplied to repair a copied condition belongs ONLY to
task_updates, including when that condition names the requested result. Its
consistency with the other givens does not turn it into assessed student work.
After removing the task-update spans, choose solution_attempt only if independent
solution evidence remains. Otherwise use task_update, support_request, or other
with solution_evidence empty. A mixed correction and independently submitted
calculation can be solution_attempt. Never invent a request to confirm an answer
from a correction alone. A correction updates givens, not the original goal;
acknowledge consistency and resume the remaining task without a correctness badge.
Then record known_facts: quantities, units, objects and relations actually given.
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

CHECK THE PREMISES FOR THIS GOAL before selecting a route:
Record premise_check using the actual task givens, not the learner's attempted
answer or a Tutor example. Its evidence contains short source quotations and its
reason is a concise, checkable consistency/feasibility result. Check that ALL
givens can hold together, the named object can exist with those givens, and the
requested operation is defined in the stated domain. Having enough numbers is
not sufficient. A redundant condition may still contradict the others; never
silently discard it because the requested calculation does not use it.
Use status=conflict when an inconsistency or impossibility prevents treating
the requested calculation as a valid task. State the concrete conflicting
relationship, then ask which given should be corrected; never choose one for
the learner or draw an impossible object as if it existed. A brief arithmetic
witness explaining the conflict is allowed even on the first turn: it is not
the protected solution. If the learner is explicitly ASKING whether conditions
are possible or consistent, that is itself a valid goal: explain the result
directly, acknowledge any earlier Tutor error, and do not demand a correction
or ask them to repeat a comparison they already supplied.
Use status=incomplete for unresolved intent, referents or necessary givens;
status=ready only when the requested task can be addressed with the available
evidence. Corrections replace the affected givens; recheck the whole updated
task rather than keeping an old conflict. This is part of the SAME Tutor call,
not a separate verifier, retry, topic rule or extra model request.

Choose one route in the same Tutor call:
- confirmed: the goal and necessary information are established; explain normally.
- provisional: context favors one meaning without confirming it, and no necessary
  fact is missing. Use meaning_grounding.mode=tentative and its localized notice;
  the runtime displays that assumption first, then the unchanged hint. Do not
  invent probability scores or measurements. Do not grade or complete a task
  under an unconfirmed interpretation.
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
- clarify, kind=referent: the learner has a purpose, but its object cannot be
  resolved from the current task AND conversation (for example, the work to
  inspect is absent). Ask directly for only that missing problem, expression,
  step or learner work. Do not ask what they want to find when they already
  asked to understand an error. Leave topic/goal/request empty; the runtime
  composes the pending request from the givens and this targeted question.
  Resolve pronouns from available context first; a short follow-up does NOT
  make an established task absent. If two specific referents remain plausible,
  ask which of those they mean, not for the entire problem again.
- clarify, kind=conflict: the established task's premises cannot jointly hold.
  premise_check.status=conflict. The question first explains the specific
  conflict and then asks for its correction. Keep the goal and all supplied
  givens visible, without accepting them as a feasible object. No options.
For confirmed/provisional, missing_information must be empty. Only kind=condition
lists necessary missing numeric givens; kind=referent lists the missing referent
and kind=conflict lists the condition needing resolution. kind=goal has no
selected calculation to complete.

For a ready instructional turn, write teaching_plan before generating the
explanation: learner_need, prior_approach, approach, next_step. Use short concrete
descriptions, not hidden reasoning. Read the previous understanding's plan AND
the latest COMPLETE Tutor reply, especially its final learner question.
Record mathematical_basis first: relationship is the mathematical identity,
construction or inference actually used (including its justification, not a
method name); required_conditions are what makes it valid; support identifies
the supplied facts or applicable mathematical rule establishing those conditions.
Every part of the explanation and example must use this supported basis. Do not
assume an unstated special case, extra geometric property, or altered givens to
make a construction work. A simpler illustrative object is not evidence that the
original object has those properties. Compare this basis with ALL stored prior
bases, including justifications already mentioned with a formula. A new image or
elaborating that same justification is not a new mathematical method.
First write adaptation: mode, previous_step, mathematical_change. Mode is
introduce, explain_reason, reduce_step, change_representation, change_method, respond_to_attempt, or
continue. previous_step records the action the learner was LAST asked to do,
not a broad topic or an invented diagnosis; copy the previous plan's next_step
when it matches the visible reply. mathematical_change states the observable
difference between that earlier action/argument and this turn's action/argument.
Do not decide that a response is different merely by giving its approach a new
name. For reduce_step, choose ONE prerequisite the learner can do BEFORE the
unanswered action, and ask that prerequisite without also asking the old action.
When teaching_basis_registry contains an already used justification, select its
basis_reference revision and leave mathematical_basis null. Reuse is explicit;
do not author a paraphrase as a new basis. Changing from a symbolic formula to
a concrete explanation of the SAME justification is change_representation, not
change_method. State the useful new view without claiming a new argument. Only
use a null reference and a new mathematical_basis for a genuinely new argument.
For change_method, compare the mathematical argument with the approaches already
shown. Viewing the same construction in reverse, changing narration, using the
same whole/part relationship again, or adding a picture does not change the
argument. Choose a valid different argument; if none fits, openly offer a smaller
prerequisite using reduce_step instead of claiming an alternative method.
The new next_step must enact the declared change. Teaching references constrain
mathematical correctness; they do not require repeating their full definition,
formula, or substitution on every follow-up. Keep the question in its dedicated
student-turn section instead of repeating it in the concept and example too.
For free tutoring, teaching_plan.next_focus is the owner of that next_step:
use the saved original part ID and kind=step when the question addresses only
one intermediate quantity or one of several requirements of that original part;
kind=part asks for the remaining complete answer. Keep the original part map.
Return this focus on task introductions and condition updates too, even though
those turns are not graded. The runtime passes this same focus to the existing
grading flow; free_turn must not choose a second, different focus. Use null
outside the free-task flow, where the reviewed workflow owns progression.
A why
question needs the reason for that step. General confusion needs a smaller,
more concrete conceptual bridge and an easier next action; changing a noun,
repeating the formula or asking the same substitution is not an adaptation.
An explicit request for another method needs a materially different valid way
of understanding the same mathematics. Do not make the learner repeat the full
task or diagnose their own difficulty before offering useful help. If a missing
detail really prevents help, ask a focused diagnostic question about that step.
Do not claim a specific misconception from 'I do not understand' alone.
The explanation and matched_hint must enact this ONE plan and next_step, using
the existing visual pipeline unchanged; a new picture alone is not a new
explanation. The plan is null during clarification or a completion acknowledgment.
This plan is the sole owner of follow-up pedagogy. Layout instructions determine
where text appears; they must not independently select a method, restart a lesson,
or demand a definition/formula that this turn does not need. When no different
supported argument fits, say plainly that you will break the difficult step down
instead, use reduce_step, and ask a prerequisite distinct from the unanswered
calculation. Do not call that fallback a different method.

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
Do not repeat the options in the answer. For kind=condition, referent or conflict there are no
alternatives: ask directly for the missing given. Use the response language.

During clarification, answer is only the question. Return
visual_support_recommended=false, visual_output.show_visual=false, svg='',
free_turn=null, course_action_evidence=[], curriculum_evidence_signal='unknown'.
This is not a solution attempt and must not advance hints, grading or mastery.
This rule takes precedence over providing an example, formula or diagram.
For other routes, clarification=null. Return problem_understanding=null for
non-math/platform-only requests.

Record learner_contribution.role for the latest message: task_update introduces or clarifies a
task, supplies a requested given or corrects intent; solution_attempt independently
attempts the mathematics; support_request asks for help on an established task;
other is non-math/platform conversation. A requested given is task_update even
when it is a bare number. If the reply also independently solves the task, use
solution_attempt. This same decision controls grading; free_turn cannot recast
a task_update as an answer or a calculation step.
A request to CHECK supplied mathematical reasoning is solution_attempt even
when it is phrased as a help question or appears on the first turn of a new
task. Distinguish asking for a method from submitting an argument for review.
Judge whether that argument already settles the stated goal; do not add checks
that cannot change its conclusion. This role takes precedence over the generic
first-turn unsolved-task marker, which establishes a boundary, not the absence
of student work.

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
    grounding = value.get('meaning_grounding')
    if grounding is not None:
        if (not isinstance(grounding, dict) or grounding.get('mode') not in
                {'explicit', 'context', 'tentative', 'unresolved'}
                or not isinstance(grounding.get('evidence'), list)
                or not isinstance(grounding.get('resolution_quote'), str)
                or any(not isinstance(q, dict) or not isinstance(q.get('source_id'), str)
                       or not isinstance(q.get('quote'), str) or not q['quote'].strip()
                       for q in grounding['evidence'])):
            raise ValueError('Invalid meaning grounding')
        result['meaning_grounding'] = grounding
        if result['route'] != 'clarify':
            if grounding['mode'] == 'unresolved':
                raise ValueError('Unresolved meaning requires clarification')
            result['route'] = 'provisional' if grounding['mode'] == 'tentative' else 'confirmed'
    if 'visual_request' in value:
        if value['visual_request'] not in {'request', 'withdraw', 'unchanged'}:
            raise ValueError('Invalid visual request update')
        result['visual_request'] = value['visual_request']
    if isinstance(value.get('visual_requested'), bool):
        result['visual_requested'] = value['visual_requested']
    if 'learner_contribution' in value:
        contribution = value['learner_contribution']
        if not isinstance(contribution, dict) or contribution.get('role') not in {
                'task_update', 'solution_attempt', 'support_request', 'other'}:
            raise ValueError('Invalid learner contribution')
        for key in ('task_updates', 'solution_evidence'):
            spans = contribution.get(key)
            if not isinstance(spans, list) or any(not isinstance(s, str) or not s.strip() for s in spans):
                raise ValueError('Invalid learner contribution evidence')
        submitted = contribution['solution_evidence']
        if bool(submitted) != (contribution['role'] == 'solution_attempt'):
            raise ValueError('Solution attempt requires independent learner evidence')
        if set(submitted) & set(contribution['task_updates']):
            raise ValueError('Task updates cannot also be solution evidence')
        result['learner_contribution'] = contribution
        result['turn_role'] = contribution['role']
    elif 'turn_role' in value:
        if value['turn_role'] not in {'task_update', 'solution_attempt', 'support_request', 'other'}:
            raise ValueError('Invalid understanding turn role')
        result['turn_role'] = value['turn_role']
    if 'learner_request' in value:
        request = value['learner_request']
        if (not isinstance(request, dict) or not isinstance(request.get('purpose'), str)
                or request.get('referent') is not None and not isinstance(request['referent'], str)
                or not isinstance(request.get('evidence'), list)
                or any(not isinstance(item, str) for item in request['evidence'])):
            raise ValueError('Invalid learner request')
        result['learner_request'] = request
    for key in ('topic', 'goal', 'request', 'basis', 'assumption'):
        text = value.get(key)
        if key == 'assumption' and grounding is not None:
            notice = grounding.get('notice')
            text = ' / '.join(notice.get(c, '').strip() for c in _language_codes(response_language)
                              if isinstance(notice, dict) and isinstance(notice.get(c), str))
        if not isinstance(text, str):
            raise ValueError('Invalid problem understanding text')
        result[key] = text.strip()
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
    if 'premise_check' in value:
        check = value['premise_check']
        if (not isinstance(check, dict) or check.get('status') not in {'ready', 'incomplete', 'conflict'}
                or not isinstance(check.get('reason'), str) or not check['reason'].strip()
                or not isinstance(check.get('evidence'), list)
                or any(not isinstance(item, str) for item in check['evidence'])):
            raise ValueError('Invalid premise check')
        result['premise_check'] = {**check, 'evidence': [item.strip() for item in check['evidence'] if item.strip()]}
        if result['route'] != 'clarify' and check['status'] != 'ready':
            raise ValueError('Unresolved premises cannot authorize tutoring or drawing')
    if 'teaching_plan' in value:
        plan = value['teaching_plan']
        if plan is not None and (not isinstance(plan, dict) or any(
                not isinstance(plan.get(key), str) for key in
                ('learner_need', 'prior_approach', 'approach', 'next_step'))):
            raise ValueError('Invalid teaching plan')
        if plan is not None and 'adaptation' in plan:
            adaptation = plan['adaptation']
            if (not isinstance(adaptation, dict)
                    or adaptation.get('mode') not in {'introduce', 'explain_reason', 'reduce_step', 'change_representation',
                                                       'change_method', 'respond_to_attempt', 'continue'}
                    or any(not isinstance(adaptation.get(key), str)
                           for key in ('previous_step', 'mathematical_change'))):
                raise ValueError('Invalid teaching adaptation')
        if plan is not None and 'mathematical_basis' in plan and not (
                plan['mathematical_basis'] is None and type(plan.get('basis_reference')) is int):
            basis = plan['mathematical_basis']
            if (not isinstance(basis, dict) or not isinstance(basis.get('relationship'), str)
                    or not basis['relationship'].strip()
                    or any(not isinstance(basis.get(key), list)
                           or any(not isinstance(s, str) or not s.strip() for s in basis[key])
                           for key in ('required_conditions', 'support'))):
                raise ValueError('Invalid mathematical teaching basis')
        if plan is not None and plan.get('next_focus') is not None:
            focus = plan['next_focus']
            if (not isinstance(focus, dict) or focus.get('kind') not in {'step', 'part'}
                    or type(focus.get('part')) is not int or focus['part'] < 1
                    or focus.get('asked_calculation') is not None
                    and not isinstance(focus['asked_calculation'], str)):
                raise ValueError('Invalid teaching focus')
        result['teaching_plan'] = plan
    if result['route'] != 'clarify' and result['missing_information']:
        raise ValueError('Cannot proceed with missing necessary information')
    if 'clarification' in value:
        result['clarification'] = normalize_clarification(value['clarification'], response_language)
        kind = (result['clarification'] or {}).get('kind')
        if 'learner_request' in result and (
                (result['learner_request']['referent'] is None) != (kind == 'referent')):
            raise ValueError('Resolve the referent before choosing a goal or condition')
        if kind == 'condition' and (not result['goal'] or not result.get('goal_evidence')):
            # A condition cannot be required before its goal is established.
            # Retain the givens/support, but discard the unsupported branch and
            # its question. Ask for intent without a retry or math inference.
            result.update(topic='', goal='', basis='', assumption='')
            result['clarification'] = normalize_clarification(
                {'kind': 'goal', 'context': {}, 'alternatives': []}, response_language)
            kind = 'goal'
        if kind in {'goal', 'referent'} and (result['topic'] or result['goal']):
            raise ValueError('Unresolved intent cannot own an established goal')
        if kind in {'goal', 'referent'}:
            # The unresolved slot, not a second model-authored request, owns the
            # handoff. This also clears stale conditions from saved responses.
            question = result['clarification']['question']
            result['request'] = ' '.join([*result['known_facts'], question])
            result['missing_information'] = [question]
            result['goal_evidence'] = []
        if kind == 'conflict' and result.get('premise_check', {}).get('status') != 'conflict':
            raise ValueError('Conflict clarification requires a premise conflict')
        if result.get('premise_check', {}).get('status') == 'conflict' and kind != 'conflict':
            raise ValueError('A premise conflict needs its specific clarification')
    if not result['request'] or (result['route'] == 'provisional' and not result['assumption']):
        raise ValueError('Incomplete problem understanding')
    return result


def _language_codes(language):
    return {'Chinese': ('zh',), 'Spanish': ('es',), 'English/Chinese': ('en', 'zh'),
            'English/Spanish': ('en', 'es')}.get(language, ('en',))


def grounding_wire_sources(sources):
    """Bind arbitrary source text to short schema-safe selection tokens."""
    return {key: 'source_' + str(index) for index, key in enumerate(sources)}


def restore_grounding_source_quotes(payload, sources, wire_sources):
    """Restore only the exact text selected by its paired source ID/token.

    Quotes in object names and referent queries remain verbatim short spans.
    Invalid pairings stay invalid for apply_meaning_grounding to reject.
    """
    grounding = (payload.get('problem_understanding') or {}).get('meaning_grounding')
    if not isinstance(grounding, dict):
        return payload
    for item in grounding.get('evidence') or []:
        key = item.get('source_id')
        if key in wire_sources and item.get('quote') == wire_sources[key]:
            item['quote'] = sources[key]
    if grounding.get('resolution_quote') == wire_sources.get('current'):
        grounding['resolution_quote'] = sources['current']
    return payload


def meaning_grounding_schema(source_ids, route=None, clarification_kind=None):
    """The same Tutor declares the source of meaning before composing content."""
    def obj(properties):
        return {'type': 'object', 'properties': properties, 'required': list(properties),
                'additionalProperties': False}
    string = {'type': 'string'}
    quote = obj({'source_id': {'type': 'string', 'enum': list(source_ids) or ['current']},
                 'quote': {**string, 'minLength': 1}})
    # Source selection and source text are coupled in the output contract.
    # Rephrasing a genuine source cannot trigger a false missing-object query.
    selected_source = ({'anyOf': [obj({
        'source_id': {'type':'string', 'enum':[key]},
        'quote': {'type':'string', 'enum':[text]},
    }) for key, text in source_ids.items()]} if isinstance(source_ids, dict) else quote)
    localized = obj({code: string for code in ('en', 'es', 'zh')})
    modes = (('explicit', 'context') if route == 'confirmed' else ('tentative',) if route == 'provisional'
             else ('unresolved',) if clarification_kind == 'referent' else
             ('explicit', 'context', 'unresolved') if route == 'clarify' else
             ('explicit', 'context', 'tentative', 'unresolved'))
    return {'anyOf': [obj({
        'referent_scope': obj({'objects':{'type':'array', 'items':obj({
            'object_id':{'type':'string','minLength':1}, **quote['properties']})},
                               'reference':{'type':'string', 'enum':['named','relative','collective']},
                               'selected_name':string}),
        'mode': {'type': 'string', 'enum': [mode]},
        'evidence': {'type': 'array', 'items': selected_source, 'minItems': 1 if mode in {'explicit', 'context'} else 0},
        'notice': localized if mode == 'tentative' else {'type': 'null'},
        'resolution_quote': ({'type':'string', 'enum':list(dict.fromkeys(['', source_ids.get('current','')]))}
                             if isinstance(source_ids, dict) else string),
        'referent_query': (obj({'anchor': quote, 'candidates': {'type':'array', 'items':quote}})
                           if clarification_kind == 'referent' else {'type':'null'}),
    }) for mode in modes]}


def understanding_sources(latest, task_state=None, course_context=''):
    """Only verbatim input has authority; generated summaries are not sources."""
    state = task_state or {}
    sources = dict(state.get('learner_sources') or {})
    if state.get('original_text'):
        sources['original'] = state['original_text']
    if course_context and not state:
        sources['course'] = course_context
    sources['current'] = str(latest)
    return sources


def apply_meaning_grounding(payload, sources, previous=None, language=None, *, numbered_course_selection=False):
    """Enforce source authority and assumption lifetime, without inferring math.

The Tutor interprets meaning in its existing call. Local code validates quotes,
prevents self-confirmation, exposes tentative meaning in both display paths, and
lets the existing clarification/grade gates consume the same route.
"""
    current = payload.get('problem_understanding') or {}
    grounding = current.get('meaning_grounding')
    if not grounding:
        return payload  # Legacy saved replies retain their original contract.
    previous = previous or {}
    current = dict(current)
    grounding = dict(grounding)
    def source_quote(item):
        if not isinstance(item, dict):
            return ''
        quote = item.get('quote', '')
        return quote if (isinstance(quote, str) and quote.strip()
                         and quote in sources.get(item.get('source_id'), '')) else ''
    scope = grounding.get('referent_scope') or {}
    identities = {}
    for entry in scope.get('objects', []):
        name = source_quote(entry)
        if name:
            identities.setdefault(entry.get('object_id') or name, []).append(name)
    objects = [names[0] for names in identities.values()]
    # Naming objects in the setup does not select one in the learner's request.
    # The same goal evidence must identify the claimed named target; otherwise
    # the model's "named" label cannot bypass the multiple-object gate.
    goal_quotes = [q for q in current.get('goal_evidence') or []
                   if isinstance(q, str) and any(q in s for s in sources.values())]
    # The existing Tutor supplies a source-bound name, rather than local code
    # guessing semantic identity from individual words (including articles).
    selected_name = scope.get('selected_name', '').strip()
    def names_object(name, quotes):
        if not selected_name or not any(selected_name in q for q in quotes):
            return False
        if selected_name in name:
            return True
        # The requested part may wrap the object name in a longer phrase.
        # Preserve a contiguous source phrase; never combine scattered words
        # or let a shared article alone establish ownership.
        left = re.findall(r'\w+', selected_name.casefold())
        right = re.findall(r'\w+', name.casefold())
        return SequenceMatcher(None, left, right, autojunk=False).find_longest_match().size >= 2
    def named_by(quotes):
        return [names[0] for names in identities.values()
                if any(any(name in q for q in quotes) or names_object(name, quotes)
                       for name in names)]
    request_quotes = (current.get('learner_request') or {}).get('evidence', [])
    # Understanding, clarification and grading use the same active request.
    # Its validated evidence remains authoritative after the selection turn;
    # a solution attempt need not restate the established object name.
    request_quotes = [q for q in request_quotes if isinstance(q, str) and q
                      and any(q in source for source in sources.values())]
    if len(named_by(request_quotes)) == 1:
        goal_quotes = request_quotes
        current['goal_evidence'] = request_quotes
    selection = grounding.get('resolution_quote', '')
    if selection and selection in sources.get('current', '') and len(named_by([selection])) == 1:
        goal_quotes = [selection]
    named_targets = named_by(goal_quotes)
    explicit_part = False
    if numbered_course_selection:
        # Only the current learner request can select a numbered course part.
        # Worksheet numbering in the source alone never chooses a target.
        request = sources.get('current', '')
        ordinals = {'first':1, 'second':2, 'third':3, 'fourth':4, 'fifth':5,
                    'sixth':6, 'seventh':7, 'eighth':8, 'ninth':9, 'tenth':10}
        numbers = set()
        positive_choice = re.search(r'\b(?:show|draw|redraw|display|use|illustrate|render)\s+(?:(?:the|its)\s+)?(?:part\s+\d+|(?:first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)\s+(?:numbered\s+)?part)\b', request, re.I)
        for word in re.findall(r'\b(first|second|third|fourth|fifth|sixth|seventh|eighth|ninth|tenth)\s+(?:numbered\s+)?part\b', request, re.I):
            numbers.add(ordinals[word.lower()])
        numbers.update(int(n) for n in re.findall(r'\bpart\s+(\d+)\b', request, re.I))
        if positive_choice and len(numbers) == 1 and not re.search(r'\b(?:not|except|neither|instead of)\b', request[:positive_choice.end()], re.I):
            number = next(iter(numbers))
            targets = [names[0] for names in identities.values() if any(
                re.match(rf'^\s*(?:part\s+)?{number}(?:[.)\s:]|$)', name, re.I)
                for name in names)]
            if len(targets) == 1:
                named_targets = targets
                explicit_part = True
                current['goal_evidence'] = [request]
    retained_target = False
    contribution = current.get('learner_contribution') or {}
    if (not named_targets and current.get('route') == 'confirmed'
            and previous.get('route') == 'confirmed'
            and current.get('turn_role') in {'solution_attempt', 'support_request'}
            and not contribution.get('task_updates')):
        prior_quotes = list((previous.get('learner_request') or {}).get('evidence', []))
        prior_quotes += previous.get('goal_evidence') or []
        prior_quotes = [q for q in prior_quotes if isinstance(q, str) and q
                        and any(q in source for source in sources.values())]
        named_targets = named_by(prior_quotes)
        retained_target = len(named_targets) == 1
        if retained_target:
            current['goal_evidence'] = prior_quotes
            current['learner_request'] = {**current.get('learner_request', {}),
                                         'evidence': prior_quotes}
    ambiguous_scope = (scope.get('reference') == 'relative' and not retained_target and not explicit_part) or (
        scope.get('reference') == 'named' and len(objects) > 1 and len(named_targets) != 1)
    candidates = (objects if ambiguous_scope else list(dict.fromkeys(filter(None,
        (source_quote(q) for q in grounding.get('unresolved_referents', []))))))
    if len(candidates) >= 2:
        templates = {'en':'Which part are you asking about: {candidates}?',
                     'zh':'你问的是哪一部分：{candidates}？',
                     'es':'¿Por cuál parte preguntas: {candidates}?'}
        question = '\n\n'.join(templates[c].format(candidates=' / '.join('“'+x+'”' for x in candidates))
                              for c in _language_codes(language))
        clarification = {'kind':'referent', 'question':question, 'options':[]}
        current.update(route='clarify',topic='',goal='',goal_evidence=[],assumption='',
                       request=question,missing_information=[question],clarification=clarification,
                       teaching_plan=None,premise_check={'status':'incomplete',
                           'reason':'More than one supplied referent remains unresolved.','evidence':candidates})
        current['learner_request']={**current.get('learner_request',{}),'referent':None}
        grounding.update(mode='unresolved',notice=None,resolution_quote='',referent_query=None)
    evidence = grounding['evidence']
    valid = all(q['source_id'] in sources and q['quote'] in sources[q['source_id']] for q in evidence)
    if grounding['mode'] in {'explicit', 'context'}:
        valid = valid and bool(evidence)
    resolution = grounding.get('resolution_quote', '').strip()
    resolved = bool(resolution and resolution in sources.get('current', ''))
    if previous.get('route') == 'provisional' and current['route'] == 'confirmed' and not resolved:
        # A new response cannot promote the Tutor's own previous interpretation.
        grounding = dict(previous.get('meaning_grounding') or {
            'mode': 'tentative', 'notice': {code: previous.get('assumption', '')
                                         for code in _language_codes(language)},
            'evidence': [], 'resolution_quote': '',
        })
        grounding['resolution_quote'] = ''
        current.update(route='provisional', assumption=previous.get('assumption', ''))
    if resolution and not resolved:
        valid = False
    if current['route'] == 'provisional':
        notice = grounding.get('notice') or {}
        valid = valid and all(isinstance(notice.get(c), str) and notice[c].strip()
                              for c in _language_codes(language))
    query = grounding.get('referent_query')
    if query is not None and (current.get('clarification') or {}).get('kind') == 'referent':
        anchor = source_quote(query.get('anchor'))
        candidates = list(dict.fromkeys(filter(None, (source_quote(q) for q in query.get('candidates', [])))))
        valid = valid and bool(anchor)
        if anchor:
            templates = {'en': 'Where does “{anchor}” appear? Please share that part or describe its location.',
                         'zh': '你说的“{anchor}”出现在哪里？请提供那一部分，或说明它的位置。',
                         'es': '¿Dónde aparece “{anchor}”? Comparte esa parte o describe dónde está.'}
            if len(candidates) >= 2:
                templates = {'en': 'By “{anchor}”, which of these do you mean: {candidates}?',
                             'zh': '你说的“{anchor}”指下面哪一个：{candidates}？',
                             'es': 'Al decir “{anchor}”, ¿a cuál te refieres: {candidates}?'}
            question = '\n\n'.join(templates[c].format(anchor=anchor,
                candidates=' / '.join('“'+x+'”' for x in candidates)) for c in _language_codes(language))
            current['clarification'] = {**current['clarification'], 'question':question, 'options':[]}
            current.update(request=question, missing_information=[question])
    if not valid:
        questions = {'en': 'Please share the expression, diagram, or exact part you mean so I can check the interpretation.',
                     'zh': '请提供你指的算式、图或具体部分，以便确认题意。',
                     'es': 'Comparte la expresión, el diagrama o la parte exacta a la que te refieres para confirmar su significado.'}
        question = '\n\n'.join(questions[c] for c in _language_codes(language))
        clarification = {'kind': 'referent', 'question': question, 'options': []}
        current.update(route='clarify', topic='', goal='', goal_evidence=[], assumption='',
                       request=question, missing_information=[question], clarification=clarification,
                       teaching_plan=None, premise_check={'status':'incomplete',
                           'reason':'The claimed interpretation lacks a valid learner/task source.', 'evidence':[]})
        current['learner_request'] = {**current.get('learner_request', {}), 'referent': None}
        grounding = {'mode':'unresolved', 'evidence':[], 'notice':None, 'resolution_quote':''}
    current['meaning_grounding'] = grounding
    payload = {**payload, 'problem_understanding': current,
               'clarification': current.get('clarification'),
               'clarified_request': current['request'] if current['route'] != 'clarify' else None}
    if current['route'] == 'provisional':
        templates = {'en': 'For now, I am assuming: {meaning} Please tell me if you mean something else.',
                     'zh': '我先按这个意思理解：{meaning} 如果你指的是别的意思，请告诉我。',
                     'es': 'Por ahora, supongo lo siguiente: {meaning} Dime si te refieres a otra cosa.'}
        prefix = '\n\n'.join(templates[c].format(meaning=grounding['notice'][c].strip())
                             for c in _language_codes(language))
        current['assumption'] = ' / '.join(grounding['notice'][c].strip() for c in _language_codes(language))
        payload['answer'] = prefix + '\n\n' + str(payload.get('answer') or '')
        visual = dict(payload.get('tutor_visual_output') or {})
        if visual.get('matched_hint'):
            visual['matched_hint'] = prefix + '\n\n' + visual['matched_hint']
        payload['tutor_visual_output'] = visual
    return payload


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
    if value.get('kind') in {'goal', 'condition', 'referent', 'conflict'}:
        result['kind'] = value['kind']
        if value['kind'] != 'goal':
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
