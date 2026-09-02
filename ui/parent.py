import json
import os
import re
from typing import Any

import streamlit as st
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from ai.insights import generate_parent_summary
from config import LLM_MODEL
from memory.student_memory import load_student

try:
    from ai.llm_runtime import install_global_llm_queue
    install_global_llm_queue()
except Exception:
    pass


_BOX = '''
<div style="background:{bg};border-radius:16px;padding:20px;min-height:170px;">
  <h4 style="margin:0 0 8px">{header}</h4>
  <p style="color:#374151;margin:0;line-height:1.55;">{body}</p>
</div>
'''


def _child_to_student_id(child) -> str | None:
    '''Convert a linked child record into a student memory id.

    Supported formats:
    - {"name": "Alex", "memory_file": "alex.json"}
    - {"student_id": "alex"}
    - "alex"
    - "alex.json"
    '''
    if isinstance(child, dict):
        if child.get("student_id"):
            return str(child["student_id"]).strip()

        memory_file = str(child.get("memory_file", "")).strip()
        if memory_file.endswith(".json"):
            return memory_file[:-5]

        if child.get("name"):
            return str(child["name"]).strip().lower()

    if isinstance(child, str):
        value = child.strip()
        if value.endswith(".json"):
            return value[:-5]
        return value.lower()

    return None


def _get_linked_child_ids() -> list[str]:
    children = st.session_state.get("children") or []

    child_ids = []
    for child in children:
        student_id = _child_to_student_id(child)

        if student_id and student_id != "demo_users":
            child_ids.append(student_id)

    return list(dict.fromkeys(child_ids))


@st.cache_data(show_spinner=False, ttl=600)
def _cached_parent_summary(student_json: str, student_id: str) -> dict:
    return generate_parent_summary(
        json.loads(student_json),
        student_id=student_id,
    )


def _student_json_for_agent(student: dict) -> str:
    compact = {
        "student_id": student.get("student_id"),
        "name": student.get("name"),
        "current_topic": student.get("current_topic"),
        "current_signals": student.get("current_signals") or {},
        "signals_history": (student.get("signals_history") or [])[-5:],
        "mastery": student.get("mastery") or {},
        "mastery_history": (student.get("mastery_history") or [])[-5:],
        "sessions": (student.get("sessions") or [])[-3:],
        "weekly_summary": student.get("weekly_summary") or {},
        "context_profile": student.get("context_profile") or student.get("learner_profile") or {},
    }

    return json.dumps(
        compact,
        ensure_ascii=False,
        sort_keys=True,
    )



_PARENT_PRACTICE_PROMPT = """\
You are the MathBridge Home Practice Agent.

Create one short parent-guided math practice set for the child using the latest
student record supplied to you.

Audience and purpose:
- The audience is a parent/caregiver, not a math teacher.
- The parent wants to know what the child is working on and what to practice at
  home for about 10 minutes.
- Do NOT show TEKS codes, module numbers, micro-skill IDs, formal curriculum
  language, diagnostic labels, mastery scores, or prerequisite grade labels.
- If the latest learning evidence points to an underlying prerequisite, quietly
  target that underlying idea in plain family language.

Practice-set rules:
- Create exactly 4 questions unless the latest evidence clearly calls for only 3.
- Sequence: warm-up, two focused practice questions, one independent check.
- Use simple, child-friendly numbers and everyday contexts.
- Keep total practice time around 8-10 minutes.
- Every question must have a mathematically correct, exact answer.
- Keep the answer key separate from the child questions.
- Give a one-sentence explanation for each answer so the parent can check the
  child's reasoning.
- Include one parent cue explaining what reasoning to listen for.
- Do not claim that these questions are STAAR or teacher-approved unless the
  supplied record explicitly says so.
- Do not copy a saved validator/answer from an unrelated problem.
- Return ONLY valid JSON.

Return exactly this shape:
{
  "focus": "plain-language focus for the family",
  "estimated_minutes": 10,
  "parent_intro": "one short instruction to the parent",
  "questions": [
    {"number": 1, "label": "Warm-up", "question": "question only"},
    {"number": 2, "label": "Practice", "question": "question only"},
    {"number": 3, "label": "Practice", "question": "question only"},
    {"number": 4, "label": "Check understanding", "question": "question only"}
  ],
  "answer_key": [
    {"number": 1, "answer": "exact answer", "explanation": "short explanation"},
    {"number": 2, "answer": "exact answer", "explanation": "short explanation"},
    {"number": 3, "answer": "exact answer", "explanation": "short explanation"},
    {"number": 4, "answer": "exact answer", "explanation": "short explanation"}
  ],
  "what_to_listen_for": "reasoning the parent should listen for",
  "encouragement": "one short sentence the parent can say"
}
"""


def _parse_json_object(raw_content: Any) -> dict:
    raw = str(raw_content or "").strip()
    cleaned = re.sub(
        r"^```(?:json)?\\s*|\\s*```$",
        "",
        raw,
        flags=re.IGNORECASE,
    )
    try:
        payload = json.loads(cleaned)
    except json.JSONDecodeError:
        first = cleaned.find("{")
        last = cleaned.rfind("}")
        if first >= 0 and last > first:
            try:
                payload = json.loads(cleaned[first:last + 1])
            except json.JSONDecodeError:
                payload = {}
        else:
            payload = {}
    return payload if isinstance(payload, dict) else {}


def _normalize_practice_set(payload: dict) -> dict:
    if not isinstance(payload, dict):
        return {}

    raw_questions = payload.get("questions")
    raw_answers = payload.get("answer_key")
    if not isinstance(raw_questions, list) or not isinstance(raw_answers, list):
        return {}

    questions = []
    for index, item in enumerate(raw_questions[:5], start=1):
        if not isinstance(item, dict):
            continue
        question = _clean_text(item.get("question"))
        if not question:
            continue
        try:
            number = int(item.get("number") or index)
        except (TypeError, ValueError):
            number = index
        questions.append({
            "number": number,
            "label": _clean_text(item.get("label")) or "Practice",
            "question": question,
        })

    answers = []
    for index, item in enumerate(raw_answers[:5], start=1):
        if not isinstance(item, dict):
            continue
        answer = _clean_text(item.get("answer"))
        if not answer:
            continue
        try:
            number = int(item.get("number") or index)
        except (TypeError, ValueError):
            number = index
        answers.append({
            "number": number,
            "answer": answer,
            "explanation": _clean_text(item.get("explanation")),
        })

    if len(questions) < 3:
        return {}

    answer_numbers = {item["number"] for item in answers}
    if any(item["number"] not in answer_numbers for item in questions):
        return {}

    try:
        minutes = int(payload.get("estimated_minutes") or 10)
    except (TypeError, ValueError):
        minutes = 10

    return {
        "focus": _clean_text(payload.get("focus")) or "Today's math practice",
        "estimated_minutes": max(5, min(15, minutes)),
        "parent_intro": _clean_text(payload.get("parent_intro")) or (
            "Let your child try each question first, then ask them to explain their thinking."
        ),
        "questions": questions,
        "answer_key": answers,
        "what_to_listen_for": _clean_text(payload.get("what_to_listen_for")) or (
            "Listen for whether your child explains what the numbers mean before calculating."
        ),
        "encouragement": _clean_text(payload.get("encouragement")) or (
            "Show me how you were thinking, even if you are not sure yet."
        ),
    }


def _fallback_practice_set(student: dict) -> dict:
    """Deterministic emergency fallback only if the practice agent is unavailable."""
    signals = student.get("current_signals") or {}
    diagnosis = signals.get("skill_diagnosis") or {}
    missing = diagnosis.get("missing_prerequisite_skills") or []
    if not isinstance(missing, list):
        missing = [missing]
    focus_text = " ".join([
        str(diagnosis.get("target_skill") or ""),
        str(signals.get("concept") or ""),
        str(student.get("current_topic") or ""),
        " ".join(str(item) for item in missing),
    ]).casefold()

    if "ratio" in focus_text or "rate" in focus_text:
        return {
            "focus": "Finding how much for one unit",
            "estimated_minutes": 10,
            "parent_intro": "Let your child solve first. Ask what each number means before checking the answer.",
            "questions": [
                {"number": 1, "label": "Warm-up", "question": "4 juice boxes cost $8. How much does 1 juice box cost?"},
                {"number": 2, "label": "Practice", "question": "A car travels 150 miles in 3 hours. How many miles does it travel in 1 hour?"},
                {"number": 3, "label": "Practice", "question": "18 notebooks cost $36. What is the cost of 1 notebook?"},
                {"number": 4, "label": "Check understanding", "question": "A machine makes 28 parts in 7 minutes. How many parts does it make per minute?"},
            ],
            "answer_key": [
                {"number": 1, "answer": "$2 per juice box", "explanation": "Divide $8 by 4 juice boxes: 8 ÷ 4 = 2."},
                {"number": 2, "answer": "50 miles per hour", "explanation": "Divide 150 miles by 3 hours: 150 ÷ 3 = 50."},
                {"number": 3, "answer": "$2 per notebook", "explanation": "Divide $36 by 18 notebooks: 36 ÷ 18 = 2."},
                {"number": 4, "answer": "4 parts per minute", "explanation": "Divide 28 parts by 7 minutes: 28 ÷ 7 = 4."},
            ],
            "what_to_listen_for": "Listen for whether your child explains which quantity should become 1 and why the division makes sense.",
            "encouragement": "I care more about how you explain your thinking than how fast you answer.",
        }

    if "fraction" in focus_text:
        return {
            "focus": "Understanding and comparing fractions",
            "estimated_minutes": 10,
            "parent_intro": "Let your child draw a quick picture when that helps explain the fraction.",
            "questions": [
                {"number": 1, "label": "Warm-up", "question": "Which is larger: 1/2 or 1/4?"},
                {"number": 2, "label": "Practice", "question": "What is 1/4 + 2/4?"},
                {"number": 3, "label": "Practice", "question": "A pizza has 8 equal slices. You eat 3 slices. What fraction of the pizza did you eat?"},
                {"number": 4, "label": "Check understanding", "question": "Which is larger: 3/4 or 5/8? Explain how you know."},
            ],
            "answer_key": [
                {"number": 1, "answer": "1/2", "explanation": "With the same whole, halves are larger pieces than fourths."},
                {"number": 2, "answer": "3/4", "explanation": "The denominator stays 4; add the numerators: 1 + 2 = 3."},
                {"number": 3, "answer": "3/8", "explanation": "Three of the eight equal slices were eaten."},
                {"number": 4, "answer": "3/4", "explanation": "3/4 = 6/8, and 6/8 is greater than 5/8."},
            ],
            "what_to_listen_for": "Listen for whether your child talks about equal-size parts and explains what the numerator and denominator mean.",
            "encouragement": "Draw it if that helps you show me why.",
        }

    if "division" in focus_text:
        return {
            "focus": "Making and interpreting equal groups",
            "estimated_minutes": 10,
            "parent_intro": "Ask your child what the total and the groups mean before they divide.",
            "questions": [
                {"number": 1, "label": "Warm-up", "question": "12 stickers are shared equally among 3 children. How many stickers does each child get?"},
                {"number": 2, "label": "Practice", "question": "20 markers are placed equally into 5 boxes. How many markers go in each box?"},
                {"number": 3, "label": "Practice", "question": "24 cookies are packed with 6 cookies in each bag. How many bags are needed?"},
                {"number": 4, "label": "Check understanding", "question": "35 cards are put into groups of 5. How many groups are made?"},
            ],
            "answer_key": [
                {"number": 1, "answer": "4 stickers", "explanation": "12 ÷ 3 = 4."},
                {"number": 2, "answer": "4 markers", "explanation": "20 ÷ 5 = 4."},
                {"number": 3, "answer": "4 bags", "explanation": "24 ÷ 6 = 4."},
                {"number": 4, "answer": "7 groups", "explanation": "35 ÷ 5 = 7."},
            ],
            "what_to_listen_for": "Listen for whether your child knows whether the question asks for group size or number of groups.",
            "encouragement": "Tell me what the groups mean before you calculate.",
        }

    return {
        "focus": "Explaining the meaning of numbers in a math problem",
        "estimated_minutes": 10,
        "parent_intro": "Let your child solve, then ask them to explain what each number represents.",
        "questions": [
            {"number": 1, "label": "Warm-up", "question": "5 notebooks cost $15. How much does 1 notebook cost?"},
            {"number": 2, "label": "Practice", "question": "18 pencils are shared equally among 6 students. How many pencils does each student get?"},
            {"number": 3, "label": "Practice", "question": "A box has 3 red balls and 6 blue balls. What is the ratio of red balls to blue balls?"},
            {"number": 4, "label": "Check understanding", "question": "24 stickers are placed into groups of 4. How many groups are made?"},
        ],
        "answer_key": [
            {"number": 1, "answer": "$3 per notebook", "explanation": "15 ÷ 5 = 3."},
            {"number": 2, "answer": "3 pencils", "explanation": "18 ÷ 6 = 3."},
            {"number": 3, "answer": "3:6, or 1:2", "explanation": "Compare 3 red balls with 6 blue balls; 3:6 simplifies to 1:2."},
            {"number": 4, "answer": "6 groups", "explanation": "24 ÷ 4 = 6."},
        ],
        "what_to_listen_for": "Listen for whether your child explains what each number means and why they chose an operation.",
        "encouragement": "Explain your thinking to me before we check the answer.",
    }


def _generate_practice_set(student: dict) -> dict:
    if not os.getenv("OPENAI_API_KEY"):
        return _fallback_practice_set(student)

    try:
        compact_student = json.loads(_student_json_for_agent(student))
        llm = ChatOpenAI(
            model=LLM_MODEL,
            temperature=0.2,
            api_key=os.getenv("OPENAI_API_KEY"),
        )
        response = llm.invoke([
            SystemMessage(content=_PARENT_PRACTICE_PROMPT),
            HumanMessage(content=json.dumps(compact_student, ensure_ascii=False, indent=2)),
        ])
        normalized = _normalize_practice_set(_parse_json_object(response.content))
        if normalized:
            return normalized
    except Exception as exc:
        print("PARENT PRACTICE ERROR:", repr(exc), flush=True)

    return _fallback_practice_set(student)


@st.cache_data(show_spinner=False, ttl=600)
def _cached_practice_set(student_json: str) -> dict:
    return _generate_practice_set(json.loads(student_json))


def _parent_status(student: dict, report: dict) -> dict:
    signals = student.get("current_signals") or {}
    diagnosis = signals.get("skill_diagnosis") or {}
    home = report.get("contextualized_home_practice") or {}

    return {
        "doing_well": _clean_text(report.get("what_went_well")) or (
            "Your child has been participating in recent math practice."
        ),
        "still_practicing": _clean_text(report.get("needs_support")) or (
            "More practice will help the current math idea feel more comfortable."
        ),
        "recent_focus": _clean_text(
            report.get("focus_plain_language")
            or diagnosis.get("target_skill")
            or signals.get("concept")
            or student.get("current_topic")
        ) or "Recent math practice",
        "parent_question": _clean_text(
            home.get("suggested_parent_question")
            or report.get("try_at_home")
            or diagnosis.get("next_diagnostic_question")
            or signals.get("next_support")
        ) or "Ask your child: What does each number in this problem mean?",
        "listen_for": _clean_text(home.get("what_to_listen_for")) or (
            "Listen for whether your child explains the reasoning, not only the final answer."
        ),
    }


def _render_parent_overview(student: dict, report: dict) -> None:
    name = _clean_text(student.get("name")) or "Your child"
    status = _parent_status(student, report)

    st.subheader(f"How {name} Is Doing")
    st.caption(
        "A simple family view of recent tutoring activity. "
        "You do not need to know the course standards to use this page."
    )

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            _BOX.format(bg="#dcfce7", header="✅ Going well", body=status["doing_well"]),
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            _BOX.format(bg="#fef9c3", header="🎯 Still practicing", body=status["still_practicing"]),
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            _BOX.format(bg="#dbeafe", header="🧭 Recent focus", body=status["recent_focus"]),
            unsafe_allow_html=True,
        )


def _render_parent_help(student: dict, report: dict) -> None:
    name = _clean_text(student.get("name")) or "your child"
    status = _parent_status(student, report)

    st.subheader(f"How You Can Help {name} Today")
    st.caption(
        "You do not need to teach a full lesson. Ask one question, let your child think, "
        "and listen to the explanation."
    )

    c1, c2 = st.columns(2)
    with c1:
        with st.container(border=True):
            st.markdown("#### What to ask")
            st.write(status["parent_question"])
    with c2:
        with st.container(border=True):
            st.markdown("#### What to listen for")
            st.write(status["listen_for"])

    st.info(
        "If your child gets stuck, ask what each number means or invite them to draw a quick picture before you give an operation."
    )


def _render_home_practice(student: dict) -> None:
    practice = _cached_practice_set(_student_json_for_agent(student))

    st.subheader("10-Minute Home Practice")
    st.caption(
        "Let your child attempt the questions before opening the parent answer key."
    )

    top1, top2 = st.columns([2, 1])
    with top1:
        st.markdown(f"### {practice.get('focus') or 'Today’s math practice'}")
        st.write(practice.get("parent_intro") or "")
    with top2:
        with st.container(border=True):
            st.caption("Estimated time")
            st.markdown(f"### {practice.get('estimated_minutes', 10)} minutes")

    for item in practice.get("questions") or []:
        with st.container(border=True):
            st.caption(_clean_text(item.get("label")) or "Practice")
            st.markdown(f"#### {item.get('number')}. {_clean_text(item.get('question'))}")

    listen = _clean_text(practice.get("what_to_listen_for"))
    if listen:
        st.info(f"👂 **What to listen for:** {listen}")

    encouragement = _clean_text(practice.get("encouragement"))
    if encouragement:
        st.caption(f"💛 You can say: “{encouragement}”")

    with st.expander("🔒 Show Parent Answer Key", expanded=False):
        st.caption("Keep this section closed while your child is working.")
        answer_map = {
            int(item.get("number") or 0): item
            for item in (practice.get("answer_key") or [])
            if isinstance(item, dict)
        }
        for question in practice.get("questions") or []:
            number = int(question.get("number") or 0)
            answer = answer_map.get(number, {})
            with st.container(border=True):
                st.markdown(
                    f"**{number}. {_clean_text(answer.get('answer')) or 'Answer not available'}**"
                )
                explanation = _clean_text(answer.get("explanation"))
                if explanation:
                    st.write(explanation)

def render():
    student_ids = _get_linked_child_ids()

    if not student_ids:
        st.warning(
            "No child is linked to this parent account. "
            "Add a children field for this account in data/memory/demo_users.json."
        )
        st.code(
            '''"children": [
  {
    "name": "Alex",
    "memory_file": "alex.json"
  }
]''',
            language="json",
        )
        return

    student_records = {
        student_id: load_student(student_id)
        for student_id in student_ids
    }

    active_student_id = st.session_state.get(
        "active_student_id",
        st.session_state.get("student_id", student_ids[0]),
    )

    if active_student_id in student_ids:
        default_index = student_ids.index(active_student_id)
    else:
        default_index = 0

    selected_student_id = st.selectbox(
        "Select a child",
        options=student_ids,
        index=default_index,
        format_func=lambda student_id: (
            student_records[student_id].get(
                "name",
                student_id.capitalize(),
            )
        ),
        key="parent_child_selector",
    )

    student_id = selected_student_id
    student = student_records[student_id]
    report = _cached_parent_summary(
        _student_json_for_agent(student),
        student_id,
    )

    st.caption(
        f"Viewing report from: data/memory/{student_id}.json"
    )

    st.subheader(f"Parent View: {student.get('name', student_id.capitalize())}")
    st.caption(
        "A family-friendly view of recent learning, what to do at home, "
        "and a short practice set with answers for the parent."
    )

    headline = _clean_text(report.get("headline"))
    if headline:
        st.info(headline)

    _render_parent_overview(student, report)

    st.divider()

    _render_parent_help(student, report)

    st.divider()

    _render_home_practice(student)

    st.divider()

    st.markdown(
        f'''
        <div style="background:#f9fafb;border:1px solid #d1d5db;border-radius:16px;
                    padding:20px;margin-top:20px;">
          <h4 style="margin:0 0 8px">💛 Encouragement Note</h4>
          <p style="color:#374151;margin:0;line-height:1.55;">{_clean_text(report["encouragement"])}</p>
        </div>
        ''',
        unsafe_allow_html=True,
    )

    with st.expander("What this family summary is based on"):
        st.write(report["basis"])


def _clean_text(value) -> str:
    text = str(value or "").strip()

    replacements = {
        "Â": "",
        "â€™": "'",
        "â€˜": "'",
        "â€œ": '"',
        "â€": '"',
        "â€“": "-",
        "â€”": "—",
    }

    for old, new in replacements.items():
        text = text.replace(old, new)

    return " ".join(text.split())
