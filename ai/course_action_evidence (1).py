"""Course-only, per-action evidence. No I/O, model, task IDs, or answer constants.

The contract supplies quantities, admissible forms and rubric boundaries. Unknown
syntax is ambiguous, never a positive match against some other sub-question.
"""
from __future__ import annotations

from copy import deepcopy
from fractions import Fraction
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import json
import re
from typing import Any

STATES = {"satisfied", "missing", "contradicted", "ambiguous"}
_FEEDBACK = {
    "missing_labels": "Label the quantities or units in this part of your work.",
    "reversed_order": "Check the order of the quantities requested in this part.",
    "contradiction": "Check whether your values and your explanation agree in this part.",
    "missing_explanation": "Explain the relationship in this part using your own reasoning.",
    "missing_representation": "You can ask MathBridge to show or explain the requested model. Then describe it in your own words in the answer box, including its quantities, labels, units and their relationship, in the order requested.",
    "missing": "Show your work for this part of the task.",
    "ambiguous": "Clarify what the quantities in this part of your work represent.",
    "no_evidence": "Please show the first step you tried.",
}
_NUM = r"[-+]?\d+(?:\.\d+)?(?:\s+\d+/\d+|/\d+)?"
_PAIR = re.compile(rf"(?P<a>{_NUM})\s*(?::|\bto\b)\s*(?P<b>{_NUM})", re.I)
_FRACTION = re.compile(r"(?<![\w.])([-+]?\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)(?![\w.])")
_NEGATION = re.compile(r"\b(?:not|never|isn't|is not|aren't|cannot|no es|incorrect|wrong)\b|不是|不等于", re.I)


def _normal(text: str) -> str:
    return re.sub(r"\s+", " ", str(text).casefold()).strip()


def _number(value: Any) -> Fraction:
    parts = str(value).strip().split()
    return Fraction(parts[0]) + Fraction(parts[1]) if len(parts) == 2 else Fraction(str(value))


def contract_for(task: dict | None) -> dict:
    contract = ((task or {}).get("task_spec") or {}).get("action_contract")
    return contract if isinstance(contract, dict) and contract.get("schema_version") == 1 else {}


def contract_hash(contract: dict) -> str:
    return hashlib.sha256(json.dumps(contract, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _has(text: str, aliases: list[str]) -> bool:
    text = _normal(text)
    return any(re.search(r"(?<!\w)" + re.escape(_normal(alias)) + r"(?!\w)", text) for alias in aliases)


def _unit_text(text: str) -> str:
    return re.sub(_NUM, "", text)


def _clauses(text: str) -> list[str]:
    # Decimal points and within-ratio labels stay intact; table rows remain rows.
    return [s.strip() for s in re.split(r"[;\n]+|(?<!\d)\.(?!\d)", text) if s.strip()]


def _base(action: dict) -> dict:
    return {
        "action_id": action["action_id"], "evidence_state": "missing",
        "evidence_span": "", "quantity_labels": [], "units": [],
        "ordered_relationship": action.get("ordered_relationship"),
        "mathematical_equivalence": None, "polarity": "unknown",
        "confidence": 0.0, "safe_feedback_goal": "missing",
        "diagnostic_tags": [], "evidence_source": "deterministic",
    }


def _matches_scope(text: str, action: dict) -> bool:
    anchors = action.get("anchors", [])
    return (not anchors or _has(text, anchors)) and not _has(text, action.get("exclude_anchors", []))


def _relation(text: str, action: dict) -> dict:
    row = _base(action)
    relation = action["ordered_relationship"]
    left, right = relation["left"], relation["right"]
    matches, ambiguous = [], False
    for clause in _clauses(text):
        if not _matches_scope(clause, action):continue
        pairs = list(_PAIR.finditer(clause))
        pairs += [m for m in _FRACTION.finditer(clause) if not any(p.start() <= m.start() < p.end() for p in pairs)]
        pairs.sort(key=lambda m:m.start())
        if not pairs:
            la = "|".join(re.escape(v) for v in left["aliases"])
            ra = "|".join(re.escape(v) for v in right["aliases"])
            pairs = list(re.finditer(rf"({_NUM})\s*(?:{la})\s*(?::|/|to|for every|for each|per)\s*({_NUM})\s*(?:{ra})", clause, re.I))
        prior_end = 0
        binding = ""
        for index, pair in enumerate(pairs):
            prefix = clause[prior_end:pair.start()]
            local = prefix + pair.group(0)
            if _has(local, left["aliases"]) and _has(local, right["aliases"]):
                binding = local
            elif not binding:
                suffix = clause[pair.end():pairs[index+1].start() if index+1<len(pairs) else len(clause)]
                if _has(suffix,left["aliases"]) and _has(suffix,right["aliases"]):binding = suffix
            prior_end = pair.end()
            if not binding:
                ambiguous = True
                continue
            positions = []
            for quantity in (left, right):
                positions.append(max((m.start() for alias in quantity["aliases"] for m in re.finditer(r"(?<!\w)"+re.escape(_normal(alias))+r"(?!\w)",_normal(binding))),default=-1))
            if positions[0] >= positions[1]:continue
            try:
                a,b=_number(pair.group(1)),_number(pair.group(2))
                ea,eb=map(_number,relation["values"])
                equivalent=b!=0 and a*eb==b*ea
                if not action.get("allow_equivalent",False):equivalent=(a,b)==(ea,eb)
                if action.get("scale")=="larger":equivalent &= a>ea and b>eb
                if action.get("scale")=="smaller":equivalent &= 0<a<ea and 0<b<eb
            except (ValueError,ZeroDivisionError):equivalent=False
            negated=bool(_NEGATION.search(prefix))
            # Excluding an incorrect alternative is not contradictory evidence.
            if negated and not equivalent:continue
            matches.append({**row,"evidence_state":"satisfied" if equivalent and not negated else "contradicted",
                            "evidence_span":clause,"quantity_labels":[left["name"],right["name"]],
                            "units":[left.get("unit",""),right.get("unit","")],"mathematical_equivalence":bool(equivalent),
                            "polarity":"negative" if negated else "affirmative","confidence":1.0,
                            "safe_feedback_goal":"missing" if equivalent and not negated else "reversed_order" if not equivalent else "contradiction",
                            "diagnostic_tags":[] if equivalent and not negated else [action.get("error_tag","relationship_conflict")]})
    if matches:return next((m for m in matches if m["evidence_state"]=="contradicted"),matches[0])
    if ambiguous:row.update(evidence_state="ambiguous",safe_feedback_goal="missing_labels")
    return row


def _value(text: str, action: dict) -> dict:
    row = _base(action)
    candidates = [c for c in _clauses(text) if _matches_scope(c, action) and (_has(c, action.get("labels", [])) or _has(_unit_text(c), action.get("units", [])))]
    for clause in candidates:
        # Explicit labels precede results (including table rows); do not consume
        # problem givens embedded in labels as if they were the student's result.
        chunks = re.split(r"[:=|]", clause)
        result = chunks[-1] if len(chunks) > 1 else clause
        if not _has(clause, action.get("labels", [])) and not _has(_unit_text(result), action.get("units", [])):
            continue
        values = re.findall(_NUM, result)
        if not values:
            continue
        if len(values) != 1:
            row.update(evidence_state="ambiguous", evidence_span=clause, safe_feedback_goal="ambiguous")
            continue
        if action.get("units") and not (_has(clause, action["units"]) or _has(_unit_text(clause), action["units"])):
            row.update(evidence_state="ambiguous", evidence_span=clause, safe_feedback_goal="missing_labels")
            continue
        if (_has(clause, action.get("forbidden_units", [])) or _has(_unit_text(clause), action.get("forbidden_units", []))):
            row.update(evidence_state="contradicted", evidence_span=clause, safe_feedback_goal="missing_labels", confidence=1.0,
                       diagnostic_tags=["unit_order_conflict"])
            return row
        try:
            actual = _number(values[0]); expected = _number(action["value"])
        except (ValueError, ZeroDivisionError):
            row.update(evidence_state="ambiguous", evidence_span=clause, safe_feedback_goal="ambiguous")
            continue
        ok = abs(actual - expected) <= _number(action.get("tolerance", "0"))
        if action.get("round_decimal_places") is not None:
            places = int(action["round_decimal_places"])
            rounded = (Decimal(expected.numerator) / Decimal(expected.denominator)).quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
            ok = ok or actual == Fraction(rounded)
        if _NEGATION.search(clause): ok = False
        candidate = {**row, "evidence_state": "satisfied" if ok else "contradicted", "evidence_span": clause,
                     "quantity_labels": action.get("labels", []), "units": action.get("units", []),
                     "mathematical_equivalence": bool(ok), "polarity": "negative" if _NEGATION.search(clause) else "affirmative",
                     "confidence": 1.0, "safe_feedback_goal": "missing" if ok else "contradiction",
                     "diagnostic_tags": [] if ok else [action.get("error_tag", "quantity_conflict")]}
        if not ok:return candidate
        row = candidate
    return row


def _structured_student_clauses(raw_answer: str, action: dict) -> str:
    """Accept explicitly structured student math, never a task/context wrapper.

    Labels, values and direction must be present in the submitted object. This
    is an input-form adapter, not another source of expected answers.
    """
    try:
        records, end = json.JSONDecoder().raw_decode(raw_answer.lstrip())
        tail = raw_answer.lstrip()[end:]
    except (ValueError, TypeError):
        return raw_answer
    if not isinstance(records, list):return raw_answer
    clauses = []
    for record in records:
        if not isinstance(record, dict):continue
        label = str(record.get("label") or "").replace("_", " ")
        if "left" in record and "right" in record:
            clauses.append(f"{record.get('kind', '')} {label}: {record['left']}:{record['right']}")
        if "value" in record:
            clauses.append(f"{label}: {record['value']}")
        if isinstance(record.get("unit_rate"), dict):
            for unit, value in record['unit_rate'].items():
                direction = str(unit).replace("_", " ").replace("/", " per ")
                clauses.append(f"{label} {direction}: {value} {direction}")
        # Named graph plus explicit y:x pairs binds labels to the selected axes.
        relation = action.get("ordered_relationship") or {}
        if record.get("requested_order_y_to_x") and label and action.get("label", "").startswith(label+" point "):
            for pair in record['requested_order_y_to_x']:
                if isinstance(pair, list) and len(pair)==2:
                    clauses.append(f"{label} point {pair[1]} {relation['left']['name']} to {relation['right']['name']}: {pair[0]}:{pair[1]}")
    return "; ".join(clauses + [tail]) if clauses else raw_answer


def _expand_quantity_shorthand(contract: dict, text: str) -> str:
    """Expand a shared-noun abbreviation only when its identity is unique."""
    names = {q["name"] for a in contract.get("actions", [])
             for q in (a.get("ordered_relationship") or {}).values()
             if isinstance(q, dict) and q.get("name")}
    groups = {}
    for name in names:
        words = name.split()
        if len(words) > 1:
            groups.setdefault(" ".join(words[1:]), []).append(name)
    replacements = {}
    for group in groups.values():
        if len(group) < 2:
            continue
        for name in group:
            short = name.split()[0]
            if sum(n.split()[0].casefold() == short.casefold() for n in names) == 1:
                replacements[short] = name
    if not replacements:
        return text
    pattern = r"(?<!\w)(?:" + "|".join(re.escape(k) for k in replacements) + r")(?!\w)"
    def expand(match):
        name = next(v for k, v in replacements.items() if k.casefold() == match[0].casefold())
        suffix = name[len(match[0]):]
        return match[0] if text[match.end():].casefold().startswith(suffix.casefold()) else name
    return re.sub(pattern, expand, text, flags=re.I)


def _expand_option_references(task_spec: dict, text: str) -> str:
    """Bind ordinals only to consistent, explicitly ordered option arrays."""
    lists = [v for k, v in task_spec.items() if isinstance(v, list)
             and ("options" in k or "estimation_models" in k)
             and v and all(isinstance(x, dict) and x.get("label") for x in v)]
    if not lists:
        return text
    labels = [x["label"] for x in lists[0]]
    if any([x["label"] for x in items] != labels for items in lists[1:]):
        return text
    # Separate explicitly enumerated options so one result cannot bind to another.
    text = re.sub(r",\s*(?=(?:the\s+)?(?:first|second|third|fourth)\b)", "; ", text, flags=re.I)
    for ordinal, label in zip(("first", "second", "third", "fourth"), labels):
        pattern = r"\b(?:the\s+)?" + ordinal + r"\s+(?:one|option|bottle)\b"
        # Preserve an explicit estimation qualifier in the contract's order.
        text = re.sub(pattern + r"\s+estimate\b", lambda _: "estimate " + label, text, flags=re.I)
        text = re.sub(pattern, lambda _: label, text, flags=re.I)
    return text


def extract_action_evidence(contract: dict, raw_answer: str, *, task_spec: dict | None = None) -> list[dict]:
    """Student's deterministic pass. Never accepts prompt/support text."""
    rows = []
    expanded = _expand_quantity_shorthand(contract, _expand_option_references(task_spec or {}, raw_answer))
    for action in contract.get("actions", []):
        kind = action["kind"]
        normalized_answer = _structured_student_clauses(expanded, action)
        if kind == "ordered_relationship": row = _relation(normalized_answer, action)
        elif kind == "quantity": row = _value(normalized_answer, action)
        else:
            row = _base(action)
            row["safe_feedback_goal"] = "missing_representation" if kind == "representation" else "missing_explanation"
            for clause in _clauses(raw_answer):
                if not _matches_scope(clause, action):continue
                if any(re.search(pattern, clause, re.I) for pattern in action.get("contradiction_patterns", [])):
                    row.update(evidence_state="contradicted", evidence_span=clause, polarity="affirmative", confidence=1.0,
                               safe_feedback_goal="contradiction", diagnostic_tags=[action.get("error_tag", "reasoning_conflict")])
                    break
        if normalized_answer != raw_answer and row["evidence_span"]:
            row["evidence_span"] = raw_answer
            row["evidence_source"] = "deterministic_structured_student_input"
        rows.append(row)
    return rows


def _has_text_model_evidence(span: str, details: Any) -> bool:
    """Check quoted text-model structure; the existing rubric still judges meaning.

    Quantity phrases and a relationship must actually occur in the student's
    evidence. A bare number, labeled ratio, or claim to have drawn is not a model.
    This gate does not translate labels or infer expected quantities.
    """
    if not isinstance(details, dict):
        return False
    quantities = details.get("quantity_spans")
    relationship = details.get("relationship_span")
    # A mathematical relationship needs at least two separately quoted
    # quantity bindings. This is structural, not tied to any task's values.
    if not isinstance(quantities, list) or len(quantities) < 2:
        return False
    if len({_normal(phrase) for phrase in quantities if isinstance(phrase, str)}) != len(quantities):
        return False
    if not isinstance(relationship, str) or not relationship.strip() or relationship not in span:
        return False
    labels, ranges = set(), []
    remainder = relationship
    for phrase in quantities:
        if not isinstance(phrase, str) or not phrase.strip() or phrase not in span:
            return False
        start = span.index(phrase)
        end = start + len(phrase)
        if any(start < previous_end and end > previous_start for previous_start, previous_end in ranges):
            return False
        ranges.append((start, end))
        if not re.search(_NUM, phrase):
            return False
        label = " ".join(re.findall(r"[^\W\d_]+", re.sub(_NUM, "", phrase)))
        if not label:
            return False
        labels.add(_normal(label))
        remainder = remainder.replace(phrase, "")
    # Require explanatory prose beyond a list of quantities or mathematical signs.
    words = re.findall(r"[^\W\d_]+", re.sub(_NUM, "", remainder))
    return bool(labels) and (len(words) >= 2 or bool(re.search(r"[\u3400-\u9fff]{4,}", remainder)))


def student_answer_turns(task: dict, raw_answer: str, previous: dict | None = None) -> list[str]:
    """Only task-bound student submissions, never general chat or tutor replies."""
    previous = previous or {}
    same_task = (previous.get("source_task_id") == task.get("source_task_id")
                 and previous.get("contract_hash") == contract_hash(contract_for(task)))
    turns = [text for text in previous.get("student_answer_turns", [])
             if isinstance(text, str) and text.strip()] if same_task else []
    text = raw_answer.strip()
    if text and (not turns or turns[-1] != text):
        turns.append(text)
    return turns


def merge_open_evidence(contract: dict, raw_answer: str, deterministic: list[dict], proposed: list[dict]) -> list[dict]:
    """Existing Tutor call can assess only open rubrics, with quoted evidence.

    A model cannot relabel numeric evidence, satisfy missing representation by
    assertion, erase contradictions, or refer to a quote outside this answer.
    """
    rows = {r["action_id"]: deepcopy(r) for r in deterministic}
    actions = {a["action_id"]: a for a in contract["actions"]}
    for claim in proposed if isinstance(proposed, list) else []:
        if not isinstance(claim, dict):continue
        aid = claim.get("action_id")
        if not isinstance(aid, str):continue
        action = actions.get(aid, {})
        if action.get("kind") not in {"explanation", "representation", "classification"}:continue
        if rows[aid]["evidence_state"] == "contradicted":continue
        span = str(claim.get("evidence_span") or "")
        state = claim.get("evidence_state")
        if not span or span not in raw_answer or not isinstance(state, str) or state not in {"satisfied", "contradicted", "ambiguous"}:continue
        try: confident = .9 <= float(claim.get("confidence", 0)) <= 1
        except (ValueError, TypeError): confident = False
        if not confident:continue
        required = set(action.get("rubric", {}))
        criteria = claim.get("satisfied_criteria", [])
        if not isinstance(criteria, list) or not all(isinstance(c, str) for c in criteria):continue
        if state == "satisfied" and (not required or not required.issubset(set(criteria))):continue
        if action["kind"] == "representation" and state == "satisfied":
            # The interface accepts text submissions, so representation credit
            # must be grounded in the student's labeled quantity phrases and
            # relationship explanation. Punctuation or drawing symbols alone
            # are not evidence of a complete model.
            if not _has_text_model_evidence(span, claim.get("text_model_evidence")):
                continue
            # A representation claim cannot override a numeric contradiction
            # already found in the same submitted evidence.
            if any(r["evidence_state"] == "contradicted" and r["evidence_span"]
                   and r["evidence_span"] in span for r in deterministic):
                continue
        rows[aid].update(evidence_state=state, evidence_span=span, confidence=float(claim["confidence"]),
                         polarity="affirmative", evidence_source="existing_tutor_rubric",
                         diagnostic_tags=[action.get("error_tag", "reasoning_conflict")] if state=="contradicted" else [],
                         safe_feedback_goal="contradiction" if state=="contradicted" else rows[aid]["safe_feedback_goal"])
    return list(rows.values())


def aggregate_gaps(contract: dict, current: list[dict], previous: dict | None = None, *, task_id: str = "") -> dict:
    """Preserve untouched evidence; explicit new contradictions supersede it."""
    previous = previous or {}
    identity = contract_hash(contract)
    old = {r["action_id"]: r for r in previous.get("action_evidence", [])} if previous.get("contract_hash") == identity and previous.get("source_task_id") == task_id else {}
    turn_has_evidence = any(r["evidence_state"] in {"satisfied", "contradicted"} for r in current)
    rows = []
    for action, row in zip(contract["actions"], current):
        assert action["action_id"] == row["action_id"]
        prior = old.get(row["action_id"])
        if row["evidence_state"] == "missing" and prior:
            row = deepcopy(prior)
        elif row["evidence_state"] == "ambiguous" and not row["evidence_span"] and prior and prior["evidence_state"] == "satisfied":
            row = deepcopy(prior)
        rows.append(deepcopy(row))
    groups = {state: [r["action_id"] for r in rows if r["evidence_state"] == state] for state in STATES}
    required = {a["action_id"] for a in contract["actions"] if a.get("required", True)}
    pending = [r for state in ("contradicted", "ambiguous", "missing") for r in rows if r["evidence_state"]==state and r["action_id"] in required]
    complete = bool(required) and required.issubset(groups["satisfied"]) and not groups["contradicted"]
    valid = any(r["evidence_state"] in {"satisfied", "contradicted"} for r in rows)
    next_row = pending[0] if pending else None
    goal = next_row["safe_feedback_goal"] if next_row and valid else "no_evidence"
    legacy = "complete_correct" if complete else "correct_partial" if groups["satisfied"] else "incorrect" if groups["contradicted"] else "no_evidence"
    return {"schema_version": 1, "contract_hash": identity, "source_task_id": task_id, "action_evidence": rows,
            **{state+"_actions": groups[state] for state in STATES}, "next_action_id": next_row["action_id"] if next_row else None,
            "diagnostic_tags": sorted({tag for r in rows for tag in r["diagnostic_tags"]}),
            "evidence_source": "course_action_evidence", "task_complete": complete, "has_valid_evidence": valid, "turn_has_evidence": turn_has_evidence,
            "safe_feedback_goal": goal, "feedback": "This attempt is complete. Continue with the next reviewed step." if complete else ((next((a.get("label", "") for a in contract["actions"] if next_row and a["action_id"] == next_row["action_id"]), "") + ": ") if next_row and valid else "") + _FEEDBACK.get(goal, _FEEDBACK["ambiguous"]),
            "legacy_status": legacy}


def prepare_evidence(task: dict, raw_answer: str, previous: dict | None = None) -> dict:
    contract = contract_for(task)
    if not contract:return {}
    return aggregate_gaps(contract, extract_action_evidence(contract, raw_answer, task_spec=task.get("task_spec")), previous, task_id=str(task.get("source_task_id") or ""))


def derived_validation(gap: dict) -> dict:
    """Legacy compatibility only; consumers must read the gap itself."""
    return {"handled": True, "is_answer_attempt": bool(gap.get("turn_has_evidence", gap["has_valid_evidence"])),
            "is_correct": gap["task_complete"], "evidence_is_correct": gap["task_complete"],
            "task_complete": gap["task_complete"], "answer_status": gap["legacy_status"],
            "feedback": gap["feedback"], "gap_summary": gap,
            "matched_relationship_ids": gap["satisfied_actions"], "validator_source": "course_action_evidence",
            "raw_result": {"gap_summary": gap, "matched_relationship_ids": gap["satisfied_actions"], "explanation_quality": "action_rubric"}}


def tutor_gap_turn(*, task: dict, raw_answer: str, deterministic: list[dict],
                   proposed: list[dict], workflow: dict, state: dict, hint: bool = False, response_language: str | None = None, answer_turns: list[str] | None = None, retain_answer: bool = True) -> tuple[dict, dict]:
    """One shared result for workflow, diagnosis, UI and persistence."""
    from ai.curriculum_grounding import apply_workflow_outcome, current_step
    contract = contract_for(task)
    previous = state.get("gap_summary", {})
    if hint:
        gap = previous or aggregate_gaps(contract, deterministic, task_id=task["source_task_id"])
    else:
        turns = answer_turns if answer_turns is not None else student_answer_turns(task, raw_answer, previous)
        # Current numeric contradictions must never borrow older correct wording.
        if any(row["evidence_state"] == "contradicted" for row in deterministic):
            turns = [raw_answer.strip()]
        if not retain_answer:
            turns = [raw_answer.strip()]
        evidence_text = "\n".join(turns)
        # Old quotations alone cannot turn an unrelated new message into success.
        earlier_text = "\n".join(turns[:-1])
        claims = [claim for claim in proposed if isinstance(claim, dict)
                  and (claim.get("evidence_state") != "satisfied"
                       or str(claim.get("evidence_span") or "") not in earlier_text)] if isinstance(proposed, list) else []
        merged = merge_open_evidence(contract, evidence_text, deterministic, claims)
        gap = aggregate_gaps(contract, merged, previous, task_id=task["source_task_id"])
        # A conflicting turn closes the draft; a later correction must supply
        # fresh evidence rather than silently reusing the disputed model.
        gap["student_answer_turns"] = (
            [] if gap["task_complete"] or any(row["evidence_state"] == "contradicted" for row in merged)
            else turns if retain_answer
            else student_answer_turns(task, "", previous)
        )
    next_state = deepcopy(state)
    next_state["gap_summary"] = gap
    next_state["support_used_in_attempt"] = bool(state.get("support_used_in_attempt") or int(state.get("hint_level") or 0) > 0 or hint)
    transition = {"transitioned": False, "from_step_id": state.get("current_step_id"), "to_step_id": state.get("current_step_id")}
    if not gap.get("turn_has_evidence", False) and not hint:
        outcome = "request_clarification"
        gap = {**gap, "feedback": _FEEDBACK["no_evidence"], "safe_feedback_goal": "no_evidence"}
        next_state["gap_summary"] = gap
    elif gap["task_complete"] and not previous.get("task_complete") and not hint:
        outcome = str(current_step(workflow, state).get("success_outcome") or "answer_complete")
        next_state, transition = apply_workflow_outcome(workflow=workflow, state=next_state, outcome=outcome)
        next_state["math_performance"] = "supported_success" if next_state.get("support_used_in_attempt") else "independent_success"
    elif gap["task_complete"]: outcome = "attempt_already_complete"
    elif not gap["has_valid_evidence"]: outcome = "request_clarification"
    elif gap["contradicted_actions"]: outcome = "targeted_correction"
    else: outcome = "fill_one_gap"
    # A repeated task answer is NOT a confirmation probe. Only an explicitly
    # targeted, action-bound probe can strengthen a hypothesis, never confirm it.
    hypotheses = deepcopy(state.get("action_hypotheses", {}))
    probe = state.get("targeted_confirmation_probe") or {}
    current_contradictions = {r["action_id"] for r in merged if r["evidence_state"] == "contradicted"} if not hint else set()
    for aid in current_contradictions:
        tags = next(r["diagnostic_tags"] for r in gap["action_evidence"] if r["action_id"]==aid)
        for tag in tags:
            key = aid+":"+tag
            old = hypotheses.get(key, {})
            repeated = bool(old and probe.get("action_id")==aid and probe.get("error_tag")==tag and probe.get("probe_id") and probe.get("probe_id")!=old.get("last_probe_id") and not hint)
            hypotheses[key] = {"strength": "supported_hypothesis" if repeated else old.get("strength", "possible"),
                               "last_probe_id": probe.get("probe_id") if repeated else old.get("last_probe_id"), "confirmed": False}
    next_state["action_hypotheses"] = hypotheses
    gap = localize_gap_feedback(gap, contract, response_language)
    next_state["gap_summary"] = gap
    # New gap processing never initiates prerequisite descent or assigns mastery.
    payload = {**derived_validation(gap), "gap_summary": gap, "answer": gap["feedback"],
               "student_intent": "request_hint" if hint else "answer_attempt" if gap["has_valid_evidence"] else "clarification",
               "is_answer_attempt": not hint and gap.get("turn_has_evidence", False), "is_correct_answer": gap["task_complete"] and not hint,
               "evidence_is_correct": gap["task_complete"], "turn_complete": gap["task_complete"],
               "should_stop_hinting": gap["task_complete"], "learning_state": next_state,
               "workflow_transition": transition, "learning_event_type": "support_requested" if hint else "action_evidence",
               "learning_outcome": outcome, "source_task_evaluation": True,
               "possible_misconception_id": "", "confirmed_misconception_id": "",
               "misconception_id": None, "misconception_check": {}}
    return payload, next_state


def prerequisite_probe_allowed(state: dict, target_grade: str) -> bool:
    """Never infer grade descent from a wrong answer or one supported failure.

    These are evidence records for reviewed probes, not an instruction to create
    or activate a probe. Unknown/missing grade evidence fails closed.
    """
    records = state.get("prerequisite_evidence", [])
    g6 = any(r.get("grade") == "6" and r.get("action_id") and r.get("evidence_state") == "contradicted" for r in records)
    if target_grade == "5":return g6
    if target_grade != "4" or not g6:return False
    targeted = [r for r in records if r.get("grade") == "5" and r.get("kind") == "targeted_probe" and r.get("failed") is True and r.get("probe_id")]
    return any(r.get("grade") == "5" and r.get("kind") == "independent_check" and r.get("failed") is True
               and r.get("supported") is False and r.get("after_probe_id") in {p['probe_id'] for p in targeted}
               for r in records)


def localize_gap_feedback(gap: dict, contract: dict, language: str | None) -> dict:
    """Static safe feedback; never add a translation/model call."""
    translations = {
        "Chinese": {
            "missing_labels": "请为这部分的数量补上名称或单位。",
            "reversed_order": "请检查这部分题目要求的数量顺序。",
            "contradiction": "请检查这部分的数值和解释是否一致。",
            "missing_explanation": "请用自己的思路解释这部分的关系。",
            "missing_representation": "你可以请 MathBridge 展示或解释这部分要求的模型。然后在答题框中用自己的话描述模型，按题目要求的顺序说明数量、标签、单位及它们之间的关系。",
            "missing": "请展示这部分的解题过程。", "ambiguous": "请说明这部分各个数量表示什么。",
            "no_evidence": "请展示你尝试的第一步。", "complete": "本次作答已完成，请继续下一项规定的学习检查。",
        },
        "Spanish": {
            "missing_labels": "Añade los nombres de las cantidades o sus unidades en esta parte.",
            "reversed_order": "Revisa el orden de las cantidades que pide esta parte.",
            "contradiction": "Revisa si los valores y la explicación de esta parte son coherentes.",
            "missing_explanation": "Explica la relación de esta parte con tus propias ideas.",
            "missing_representation": "Puedes pedir a MathBridge que muestre o explique el modelo solicitado. Después, descríbelo con tus propias palabras en el cuadro de respuesta, incluyendo las cantidades, etiquetas, unidades y su relación, en el orden solicitado.",
            "missing": "Muestra tu procedimiento para esta parte.", "ambiguous": "Aclara qué representa cada cantidad en esta parte.",
            "no_evidence": "Muestra el primer paso que intentaste.", "complete": "Este intento está completo. Continúa con la siguiente comprobación indicada.",
        },
    }
    mode = str(language or "English")
    target = "Chinese" if "Chinese" in mode else "Spanish" if "Spanish" in mode else ""
    goal = "complete" if gap['task_complete'] else gap['safe_feedback_goal']
    label = next((a['label'] for a in contract['actions'] if a['action_id']==gap['next_action_id']), '')
    english = ("This attempt is complete. Continue with the next reviewed step." if gap['task_complete'] else
               ((label + ": ") if label and gap.get('has_valid_evidence') else '') + _FEEDBACK.get(goal, _FEEDBACK['ambiguous']))
    if not target:return {**gap, "feedback": english}
    goal = "complete" if gap['task_complete'] else gap['safe_feedback_goal']
    label = next((a['label'] for a in contract['actions'] if a['action_id']==gap['next_action_id']), '')
    translated = (label+": " if label and goal!='no_evidence' else '') + translations[target].get(goal, translations[target]['ambiguous'])
    return {**gap, "feedback": 'English: '+english+'\n\n'+('Español' if target=='Spanish' else '中文')+': '+translated if 'English/' in mode else translated}
