"""Read teacher practice from approved skill links and verified STAAR originals in Supabase."""
from __future__ import annotations

import hashlib
import io
import threading
import re
from contextlib import closing
from functools import lru_cache
from typing import Any

from ai.curriculum_repository import CurriculumRepositoryError, _client


_G6_MICRO_SKILL_RE = re.compile(r"\bG6\.M\d+\.R\d+\b", re.IGNORECASE)
_APPROVED = "approved"


class StaarMatcherError(RuntimeError):
    """Raised when approved STAAR recommendation records cannot be read."""


def _first_exact_g6_micro_skill(*values: Any) -> str:
    for value in values:
        if isinstance(value, str):
            match = _G6_MICRO_SKILL_RE.search(value.strip())
            if match:
                return match.group(0).upper()

        elif isinstance(value, dict):
            preferred_keys = (
                "micro_skill_id",
                "target_micro_skill_id",
                "current_micro_skill_id",
                "active_micro_skill_id",
                "target_skill",
            )
            found = _first_exact_g6_micro_skill(
                *(value.get(key) for key in preferred_keys)
            )
            if found:
                return found

    return ""


def resolve_target_micro_skill_id(
    *,
    student: dict | None = None,
    signals: dict | None = None,
    diagnosis: dict | None = None,
) -> str:
    """Resolve a real structured Grade 6 micro-skill ID; never infer from prose."""
    student = student if isinstance(student, dict) else {}
    signals = signals if isinstance(signals, dict) else {}
    diagnosis = diagnosis if isinstance(diagnosis, dict) else {}

    current_signals = (
        student.get("current_signals")
        if isinstance(student.get("current_signals"), dict)
        else {}
    )
    current_diagnosis = (
        current_signals.get("skill_diagnosis")
        if isinstance(current_signals.get("skill_diagnosis"), dict)
        else {}
    )

    return _first_exact_g6_micro_skill(
        diagnosis,
        signals,
        current_diagnosis,
        current_signals,
        student.get("current_micro_skill_id"),
        student.get("active_micro_skill_id"),
        student.get("target_micro_skill_id"),
    )


# PDFium is process-global; Streamlit can render several teacher sessions in parallel.
_pdf_lock = threading.Lock()


@lru_cache(maxsize=4)
def _exam_pdf(bucket, path, digest):
    data = _client().storage.from_(bucket).download(path)
    if hashlib.sha256(data).hexdigest() != digest:
        raise StaarMatcherError("Original exam differs from its indexed edition.")
    return data


@lru_cache(maxsize=64)
def _question_png(bucket, path, digest, page, top, bottom):
    import pypdfium2 as pdfium
    from PIL import ImageOps
    data = _exam_pdf(bucket, path, digest)
    with _pdf_lock, pdfium.PdfDocument(data) as pdf:
        if not 1 <= page <= len(pdf):
            raise StaarMatcherError("Invalid original exam page.")
        with closing(pdf[page - 1]) as sheet:
            height = sheet.get_height()
            if not 0 <= top < bottom <= height:
                raise StaarMatcherError("Invalid question bounds.")
            with closing(sheet.render(scale=2, crop=(0, height-bottom, 0, top))) as bitmap:
                image = bitmap.to_pil().convert("RGB")
    bounds = ImageOps.invert(image.convert("L")).getbbox()
    if not bounds:
        raise StaarMatcherError("Original question region is blank.")
    output = io.BytesIO()
    ImageOps.expand(image.crop(bounds), border=12, fill="white").save(output, "PNG")
    return output.getvalue()


def list_teacher_bank():
    """The entire released-question catalog, independent of student and skill links."""
    client = _client()
    result = []
    while True:
        batch = (client.table("curriculum_teacher_staar_bank")
                 .select("source_id,sha256,assessment_year,item_number,pdf_page,top_pt,bottom_pt,teks_code,form_kind,official_form_url")
                 .order("assessment_year", desc=True).order("source_id").order("item_number")
                 .range(len(result), len(result) + 499).execute().data)
        result.extend(batch)
        if len(batch) < 500:
            return result


def _teacher_form(row):
    source = (_client().table("curriculum_sources").select("payload")
              .eq("source_id", row["source_id"]).execute().data)
    src = source[0]["payload"] if source else {}
    source_kind = {"released": "released_test", "practice": "sample_or_practice",
                   "sampler": "sample_or_practice"}.get(row.get("form_kind", "released"))
    if row.get("form_kind") == "online":
        form = src.get("teacher_readonly_form") or {}
        if (src.get("provider") != "TEA STAAR" or not row.get("sha256") or row["sha256"] != src.get("sha256")
                or not row.get("official_form_url") or form.get("official_form_url") != row["official_form_url"]
                or form.get("assessment_year") != row["assessment_year"]
                or form.get("storage_bucket") != src.get("storage_bucket")
                or not form.get("storage_path") or not re.fullmatch(r"[0-9a-f]{64}", str(form.get("sha256")))
                or not 1 <= row["item_number"] <= form.get("page_count", 0)):
            raise StaarMatcherError("The read-only copy of this release is not available.")
        return form
    if (not source_kind or src.get("provider") != "TEA STAAR" or src.get("assessment_reference_type") != source_kind
            or not row["sha256"] or row["sha256"] != src.get("sha256")):
        raise StaarMatcherError("The indexed exam edition is unavailable.")
    return src


def teacher_bank_material(row):
    """The selected original and its complete read-only paper, both from private storage."""
    form = _teacher_form(row)
    args = form["storage_bucket"], form["storage_path"], form["sha256"]
    if row.get("form_kind") == "online":
        page = row["item_number"]  # The archived release has one numbered item per page.
        top, bottom = form["question_top_pt"], form["question_bottom_pt"]
    else:
        page, top, bottom = row["pdf_page"], row["top_pt"], row["bottom_pt"]
    return _question_png(*args, page, top, bottom), _exam_pdf(*args), page


def teacher_bank_question(row):
    return teacher_bank_material(row)[0]


def bank_matches_for_missed_skill(skill, teks_codes, bank):
    """Prefer reviewed item links; otherwise identify related practice by verified TEKS."""
    if not _G6_MICRO_SKILL_RE.fullmatch(skill):
        return []
    client = _client()
    links = (client.table("curriculum_staar_micro_skill_links").select("staar_item_id,priority")
             .eq("micro_skill_id", skill).eq("teacher_review_status", "approved")
             .eq("runtime_enabled", True).execute().data)
    priorities = {link["staar_item_id"]: link["priority"] for link in links}
    direct = {}
    if priorities:
        items = (client.table("curriculum_staar_items").select("staar_item_id,assessment_year,item_number")
                 .in_("staar_item_id", list(priorities)).eq("grade_level", 6)
                 .eq("teacher_review_status", "approved").eq("runtime_enabled", True).execute().data)
        direct = {(r["assessment_year"], r["item_number"]): priorities[r["staar_item_id"]] for r in items}
    def normalized(code):
        return re.sub(r"[()\s]", "", str(code)).upper()
    standards = {normalized(c) for c in teks_codes if c}
    found = []
    for row in bank:
        key = row["assessment_year"], row["item_number"]
        released = row.get("form_kind", "released") in {"released", "online"}
        reviewed = released and key in direct
        if reviewed or normalized(row["teks_code"]) in standards:
            found.append({**row, "direct": reviewed})
    def display_order(row):
        key = row["assessment_year"], row["item_number"]
        return (not row["direct"], row.get("form_kind") == "online",
                direct[key] if row["direct"] else 0, -row["assessment_year"], row["item_number"])
    return sorted(found, key=display_order)


def get_runtime_staar_recommendations(micro_skill_id: str, *, limit: int = 6):
    """Select by approved skill first. Apply the limit only after loading real questions."""
    skill = str(micro_skill_id or "").strip().upper()
    if not _G6_MICRO_SKILL_RE.fullmatch(skill):
        return []
    client = _client()
    links = (client.table("curriculum_staar_micro_skill_links").select("staar_item_id,priority")
             .eq("micro_skill_id", skill).eq("teacher_review_status", "approved")
             .eq("runtime_enabled", True).order("priority").order("staar_item_id").execute().data)
    ids = list(dict.fromkeys(link["staar_item_id"] for link in links))
    if not ids:
        return []
    rows = (client.table("curriculum_staar_items")
            .select("staar_item_id,assessment_year,item_number,teks_code,payload")
            .in_("staar_item_id", ids).eq("teacher_review_status", "approved")
            .eq("runtime_enabled", True).execute().data)
    originals = {r["staar_item_id"]: (r, r["payload"]["teacher_original"]) for r in rows
                 if isinstance((r.get("payload") or {}).get("teacher_original"), dict)}
    if not originals:
        return []
    source_ids = list({loc["source_id"] for _, loc in originals.values() if loc.get("source_id")})
    if not source_ids:
        return []
    sources = {r["source_id"]: r["payload"] for r in client.table("curriculum_sources")
               .select("source_id,payload").in_("source_id", source_ids).execute().data}
    result = []
    failed = False
    for ident in ids:
        if ident not in originals:
            continue
        item, loc = originals[ident]
        src = sources.get(loc.get("source_id")) or {}
        if (src.get("provider") != "TEA STAAR" or src.get("assessment_reference_type") != "released_test"
                or not loc.get("sha256") or loc["sha256"] != src.get("sha256")):
            failed = True
            continue
        try:
            png = _question_png(src["storage_bucket"], src["storage_path"], loc["sha256"],
                                loc["page"], loc["top_pt"], loc["bottom_pt"])
        except Exception as exc:
            print(f"STAAR original unavailable: {ident} ({type(exc).__name__})", flush=True)
            failed = True
            continue
        result.append({"staar_item_id": ident, "year": item["assessment_year"],
                       "question_number": item["item_number"], "teks": item.get("teks_code"),
                       "micro_skill_id": skill, "image": png, "page": loc["page"]})
        if len(result) >= max(1,min(12, int(limit))):
            break
    if failed and not result:
        raise StaarMatcherError("The original exam source could not be loaded.")
    return result


def recommend_staar_for_learning_state(
    *,
    student: dict | None = None,
    signals: dict | None = None,
    diagnosis: dict | None = None,
    limit: int = 6,
) -> list[dict[str, Any]]:
    micro_skill_id = resolve_target_micro_skill_id(
        student=student,
        signals=signals,
        diagnosis=diagnosis,
    )
    if not micro_skill_id:
        return []

    return get_runtime_staar_recommendations(
        micro_skill_id,
        limit=limit,
    )


__all__ = [
    "StaarMatcherError",
    "get_runtime_staar_recommendations",
    "recommend_staar_for_learning_state",
    "resolve_target_micro_skill_id",
]
