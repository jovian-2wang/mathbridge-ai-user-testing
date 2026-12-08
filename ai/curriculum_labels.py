"""Readable names from the same approved records as course tasks."""
import re
import streamlit as st
from ai.source_task_repository import get_runtime_micro_skills
CODE = re.compile(r"\b(?:G\d+\.)?M\d+\.(?:T\d+\.L\d+\.E\d+|R\d+)\b", re.I)

@st.cache_data(ttl=300, show_spinner=False)
def approved_skill_records(ids: tuple[str, ...]) -> dict[str, dict]:
    return {str(row['micro_skill_id']).upper(): row for row in get_runtime_micro_skills(ids)}

def readable_topic(value, *, micro_skill_id="", fallback="Recent math practice"):
    text = str(value or '').strip()
    ids = {m.group().upper() for m in CODE.finditer(text)}
    if micro_skill_id:
        ids.add(str(micro_skill_id).upper())
    if not ids:
        return fallback if text.casefold() in {'', 'new math topic', 'recent math practice'} else text
    try:
        records = approved_skill_records(tuple(sorted(ids)))
    except Exception:
        records = {}
    def label(code):
        row = records.get(code.upper(), {})
        return str(row.get('lesson_title') or row.get('micro_skill_label') or fallback).strip()
    if text.casefold() in {'', 'new math topic', 'recent math practice'} and micro_skill_id:
        return label(micro_skill_id)
    return CODE.sub(lambda m: label(m.group()), text)
