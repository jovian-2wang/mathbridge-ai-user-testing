import json
import os
import re
import time
from contextlib import contextmanager
from contextvars import ContextVar
from copy import deepcopy
from datetime import date, datetime, timezone
from difflib import SequenceMatcher
from functools import lru_cache
from pathlib import Path

import numpy as np
from langchain_openai import OpenAIEmbeddings

from config import MEMORY_DIR


SKILL_BUCKETS_PATH = MEMORY_DIR / "skill_buckets.json"
SKILL_MATCH_CACHE_PATH = MEMORY_DIR.parent / ".cache" / "skill_bucket_embeddings.npz"
SKILL_MATCH_META_PATH = MEMORY_DIR.parent / ".cache" / "skill_bucket_embeddings.json"

EMBEDDING_MODEL = os.getenv(
    "MATHBRIDGE_EMBEDDING_MODEL",
    "text-embedding-3-small",
)
USE_SKILL_EMBEDDINGS = os.getenv(
    "MATHBRIDGE_USE_SKILL_EMBEDDINGS",
    "1",
).strip().lower() not in {"0", "false", "no"}

SKILL_MATCH_THRESHOLD = 0.32



EXCLUDED_MEMORY_FILES = {
    "demo_users.json",
    "skill_buckets.json",
}


class StudentMemoryConflictError(RuntimeError):
    """Raised when stale student memory would overwrite a newer database row."""


def _running_on_cloud_run() -> bool:
    """Cloud Run injects K_SERVICE for every service revision."""
    return bool(str(os.getenv("K_SERVICE") or "").strip())


def _clean_secret_value(value, default: str = "") -> str:
    """Normalize values from Streamlit Secrets or environment variables."""
    if value is None:
        return str(default or "")

    text = str(value).strip()

    # Environment variables are sometimes pasted with wrapping quotes. TOML
    # secrets should not need this, but it makes local debugging safer.
    if len(text) >= 2 and text[0] == text[-1] and text[0] in {"'", '"'}:
        text = text[1:-1].strip()

    return text


def _get_secret_or_env(name: str, default: str = "") -> str:
    """
    Read a setting from environment variables or Streamlit Secrets.

    Streamlit Cloud normally exposes st.secrets during app runtime. Local
    development can keep using .env / shell environment variables.
    """
    value = os.getenv(name)

    if value:
        return _clean_secret_value(value, default)

    try:
        import streamlit as st

        if name in st.secrets:
            return _clean_secret_value(st.secrets.get(name), default)
    except Exception:
        pass

    return _clean_secret_value(default)


def _supabase_config() -> tuple[str, str, str]:
    raw_backend = _get_secret_or_env("MATHBRIDGE_DATA_BACKEND", "auto").strip().lower()
    url = _get_secret_or_env("SUPABASE_URL", "").strip()
    key = (
        _get_secret_or_env("SUPABASE_SERVICE_KEY", "").strip()
        or _get_secret_or_env("SUPABASE_SERVICE_ROLE_KEY", "").strip()
        or _get_secret_or_env("SUPABASE_SECRET_KEY", "").strip()
    )
    return raw_backend, url, key


def _effective_memory_backend(raw_backend: str, url: str, key: str) -> str:
    """
    Select the actual memory backend.

    Round 15.2 removes the easiest setup failure: if Supabase URL and service
    key are present, the app uses Supabase even when MATHBRIDGE_DATA_BACKEND
    was forgotten. Set MATHBRIDGE_DATA_BACKEND="json" only for explicit
    local JSON fallback.
    """
    backend = str(raw_backend or "auto").strip().lower()

    if backend == "supabase":
        return "supabase"

    if backend in {"json", "local", "file", "filesystem"}:
        return "json"

    if url and key:
        return "supabase"

    return "json"


_BACKEND_STATUS_LOGGED = False


def _mask_url(url: str) -> str:
    if not url:
        return "missing"
    if ".supabase.co" in url:
        prefix = url.split(".supabase.co", 1)[0]
        return f"{prefix[:18]}...supabase.co"
    return f"{url[:18]}..." if len(url) > 18 else url


def _log_backend_status_once():
    """Print a safe backend summary to Streamlit Cloud logs once per process."""
    global _BACKEND_STATUS_LOGGED

    if _BACKEND_STATUS_LOGGED:
        return

    backend, url, key = _supabase_config()
    print(
        "[MathBridge memory backend] "
        f"MATHBRIDGE_DATA_BACKEND={backend!r}; "
        f"effective_backend={_effective_memory_backend(backend, url, key)!r}; "
        f"SUPABASE_URL={_mask_url(url)}; "
        f"SUPABASE_SERVICE_KEY_loaded={'yes' if bool(key) else 'no'}; "
        "strict_debug=true",
        flush=True,
    )
    _BACKEND_STATUS_LOGGED = True


def _use_supabase_backend() -> bool:
    """
    Decide whether Supabase is the selected backend.

    Local development may explicitly use JSON. In Cloud Run, however, local
    container files are not shared across instances and are not durable, so
    Supabase is mandatory. This fails closed instead of silently splitting one
    student's data across different containers.
    """
    _log_backend_status_once()

    backend, url, key = _supabase_config()
    effective_backend = _effective_memory_backend(backend, url, key)

    if _running_on_cloud_run() and effective_backend != "supabase":
        raise RuntimeError(
            "MathBridge is running on Google Cloud Run, where Supabase must be "
            "the authoritative student-memory backend. Set "
            "MATHBRIDGE_DATA_BACKEND=supabase and configure SUPABASE_URL plus "
            "SUPABASE_SERVICE_KEY. Local JSON fallback is disabled on Cloud Run."
        )

    if effective_backend != "supabase":
        return False

    missing = []
    if not url:
        missing.append("SUPABASE_URL")
    if not key:
        missing.append("SUPABASE_SERVICE_KEY")

    if missing:
        raise RuntimeError(
            "MathBridge is configured to use Supabase, but these Streamlit "
            f"Secrets are missing: {', '.join(missing)}. Add them in "
            "Streamlit Cloud → Manage app → Settings → Secrets, then Reboot app."
        )

    return True


@lru_cache(maxsize=1)
def _supabase_client_cached(url: str, key: str):
    import atexit

    import httpx
    from supabase import ClientOptions, create_client

    options = ClientOptions()
    # Keep the SDK's PostgREST timeout while avoiding shared HTTP/2 stream errors.
    http_client = httpx.Client(
        http1=True,
        http2=False,
        timeout=options.postgrest_client_timeout,
        follow_redirects=True,
    )
    options.httpx_client = http_client
    try:
        client = create_client(url, key, options=options)
    except BaseException:
        http_client.close()
        raise
    # This transport has the same process lifetime as the cached Supabase client.
    atexit.register(http_client.close)
    return client


def _supabase_client():
    backend, url, key = _supabase_config()
    effective_backend = _effective_memory_backend(backend, url, key)

    if effective_backend != "supabase":
        raise RuntimeError(
            "Supabase client requested, but the effective memory backend is not 'supabase'."
        )

    if not url or not key:
        raise RuntimeError(
            "Supabase is selected, but SUPABASE_URL or SUPABASE_SERVICE_KEY is missing."
        )

    try:
        return _supabase_client_cached(url, key)
    except Exception as exc:
        raise RuntimeError(
            "Could not create Supabase client. Check SUPABASE_URL and "
            "SUPABASE_SERVICE_KEY in Streamlit Secrets."
        ) from exc


def _supabase_read_student(student_id: str) -> dict | None:
    try:
        response = (
            _supabase_client()
            .table("student_memory")
            .select("memory,version")
            .eq("student_id", student_id)
            .limit(1)
            .execute()
        )
        rows = response.data or []

        if not rows:
            return None

        memory = rows[0].get("memory")
        if not isinstance(memory, dict):
            return None

        result = dict(memory)
        # Internal optimistic-lock token. It is deliberately not stored inside
        # the JSON memory payload itself.
        result["_storage_version"] = int(rows[0].get("version") or 1)
        return result

    except Exception as exc:
        raise RuntimeError(
            f"Supabase read failed for student_id={student_id!r} from table "
            "student_memory. Check table name, SQL setup, URL, and service key. "
            "The production schema must include student_memory.version."
        ) from exc


def _supabase_write_student(
    student_id: str,
    data: dict,
    *,
    create_if_missing: bool = False,
) -> bool:
    """Persist student memory with optimistic concurrency control.

    Existing rows are updated only when their database version still matches
    the version that was loaded by this request. This prevents a stale session
    from silently overwriting newer signals/mastery written by another device
    or Cloud Run instance.
    """
    try:
        expected_version = data.get("_storage_version")
        stored_memory = dict(data)
        stored_memory.pop("_storage_version", None)
        now = datetime.now(timezone.utc).isoformat()

        if expected_version is None:
            if not create_if_missing:
                raise StudentMemoryConflictError(
                    f"No storage version is available for student_id={student_id!r}; "
                    "reload the student before writing."
                )

            payload = {
                "student_id": student_id,
                "memory": stored_memory,
                "version": 1,
                "updated_at": now,
            }
            response = (
                _supabase_client()
                .table("student_memory")
                .insert(payload)
                .execute()
            )
            rows = response.data or []
            data["_storage_version"] = int(
                (rows[0].get("version") if rows else None) or 1
            )
        else:
            expected_version = int(expected_version)
            next_version = expected_version + 1
            payload = {
                "memory": stored_memory,
                "version": next_version,
                "updated_at": now,
            }
            response = (
                _supabase_client()
                .table("student_memory")
                .update(payload)
                .eq("student_id", student_id)
                .eq("version", expected_version)
                .execute()
            )
            rows = response.data or []
            if not rows:
                raise StudentMemoryConflictError(
                    "Concurrent student-memory update detected for "
                    f"student_id={student_id!r}. A newer session has already "
                    "saved this student. The stale write was blocked to prevent "
                    "data loss; reload the latest student state before retrying."
                )
            data["_storage_version"] = next_version

        print(
            f"[MathBridge memory backend] wrote student_memory for {student_id!r} "
            f"at version={data.get('_storage_version')}",
            flush=True,
        )
        return True

    except StudentMemoryConflictError:
        raise
    except Exception as exc:
        # Duplicate-key during first insert is also a concurrency conflict: a
        # second request created the same student's row first. Do not upsert it.
        message = str(exc).lower()
        if create_if_missing and (
            "duplicate" in message
            or "23505" in message
            or "unique" in message
        ):
            raise StudentMemoryConflictError(
                "Concurrent student-memory creation detected for "
                f"student_id={student_id!r}. Reload the latest student state "
                "before retrying."
            ) from exc

        raise RuntimeError(
            f"Supabase write failed for student_id={student_id!r} into table "
            "student_memory. Check SQL table, column names, service key, and "
            "RLS/policies. The production schema must include "
            "student_memory.version."
        ) from exc


def _supabase_write_profile(student_id: str, context_profile: dict) -> bool:
    try:
        payload = {
            "student_id": student_id,
            "profile": context_profile,
            "updated_at": datetime.now(timezone.utc).isoformat(),
        }

        (
            _supabase_client()
            .table("student_profiles")
            .upsert(payload, on_conflict="student_id")
            .execute()
        )
        print(
            f"[MathBridge memory backend] wrote student_profiles for {student_id!r}",
            flush=True,
        )
        return True

    except Exception as exc:
        raise RuntimeError(
            f"Supabase profile write failed for student_id={student_id!r} into table "
            "student_profiles. Check SQL table and column names."
        ) from exc


def _supabase_insert_session(student_id: str, session_record: dict) -> bool:
    try:
        payload = {
            "student_id": student_id,
            "session_data": session_record,
        }

        (
            _supabase_client()
            .table("student_sessions")
            .insert(payload)
            .execute()
        )
        print(
            f"[MathBridge memory backend] inserted student_sessions for {student_id!r}",
            flush=True,
        )
        return True

    except Exception as exc:
        raise RuntimeError(
            f"Supabase session insert failed for student_id={student_id!r} into table "
            "student_sessions. Check SQL table and column names."
        ) from exc


def _supabase_list_student_ids() -> tuple[str, ...]:
    try:
        response = (
            _supabase_client()
            .table("student_memory")
            .select("student_id")
            .order("student_id")
            .execute()
        )

        rows = response.data or []
        ids = [
            str(row.get("student_id", "")).strip()
            for row in rows
            if str(row.get("student_id", "")).strip()
        ]

        return tuple(sorted(set(ids)))

    except Exception as exc:
        raise RuntimeError(
            "Supabase list student ids failed from table student_memory. "
            "Check SQL setup and service key."
        ) from exc


def get_memory_backend_debug_status() -> dict:
    """
    Safe status helper for temporary debugging. It never returns the service key.
    """
    backend, url, key = _supabase_config()
    effective_backend = _effective_memory_backend(backend, url, key)
    status = {
        "backend": backend,
        "effective_backend": effective_backend,
        "supabase_url_loaded": bool(url),
        "supabase_url_preview": _mask_url(url),
        "supabase_service_key_loaded": bool(key),
        "strict_debug": True,
    }

    if effective_backend == "supabase" and url and key:
        try:
            response = (
                _supabase_client()
                .table("student_memory")
                .select("student_id")
                .limit(1)
                .execute()
            )
            status["supabase_connection"] = "ok"
            status["student_memory_query_rows"] = len(response.data or [])
        except Exception as exc:
            status["supabase_connection"] = "failed"
            status["error_type"] = type(exc).__name__
            status["error"] = str(exc)

    return status


def _normalize_student_record(student_id: str, data: dict | None) -> dict:
    """
    Keep older JSON / database rows backward-compatible with the current app.

    Supabase stores one full JSON memory object in student_memory.memory.
    This helper makes sure missing fields from older demo files do not break
    teacher, parent, or class overview pages.
    """
    base = _default(student_id)

    if not isinstance(data, dict):
        return base

    normalized = {
        **base,
        **data,
    }

    normalized["student_id"] = str(
        normalized.get("student_id") or student_id
    )
    normalized["name"] = str(
        normalized.get("name") or student_id.capitalize()
    )

    if isinstance(data.get("mastery"), dict):
        normalized["mastery"] = {
            **base["mastery"],
            **data["mastery"],
        }

    for key in (
        "sessions",
        "mastery_history",
        "signals_history",
        "insights",
    ):
        if not isinstance(normalized.get(key), list):
            normalized[key] = list(base.get(key, []))

    if not isinstance(normalized.get("current_signals"), dict):
        normalized["current_signals"] = {}

    if not isinstance(normalized.get("weekly_summary"), dict):
        normalized["weekly_summary"] = dict(base["weekly_summary"])

    normalized["context_profile"] = get_context_profile(normalized)

    # Supabase session rows are now the only place for lightweight session/login logs.
    # Keep student_memory focused on the current learning state and signal history.
    # These keys were introduced by an earlier round and made memory look like
    # another session log, so remove them during normalization.
    normalized.pop("latest_session_summary", None)
    normalized.pop("recent_session_summaries", None)

    return normalized

ENGAGEMENT_WEIGHTS = {
    "active": 1.0,
    "engaged": 1.0,
    "persistent": 1.0,
    "moderate": 0.35,
    "steady": 0.35,
    "needs scaffold": -0.6,
    "needs scaffolding": -0.6,
    "frustrated": -0.8,
    "disengaged": -1.0,
    "low": -1.0,
}

ENGAGEMENT_HISTORY_WINDOW = 4


def _clean_list(value) -> list[str]:
    """Normalize comma-separated strings or lists into a clean string list."""
    if value is None:
        return []

    if isinstance(value, str):
        items = value.split(",")
    elif isinstance(value, (list, tuple, set)):
        items = value
    else:
        items = [value]

    cleaned = []
    seen = set()

    for item in items:
        text = str(item or "").strip()
        if not text:
            continue

        key = text.lower()
        if key in seen:
            continue

        seen.add(key)
        cleaned.append(text)

    return cleaned


def _default_context_profile() -> dict:
    """
    Default learner/course/context profile for the contextualization layer.

    This is intentionally broader than a simple preference form. It mirrors
    the demo goal: adapt tutoring from learner context, curriculum scope,
    real-life contexts, and instructional strategy.
    """
    return {
        "learner": {
            "grade_level": "6",
            "language_preference": "English",
            "reading_level": "Grade 6",
            "math_confidence": "medium",
            "learning_style": [
                "visual",
                "step-by-step",
                "real-life examples",
            ],
        },
        "interests": [
            "basketball",
            "baking",
            "games",
        ],
        "real_world_contexts": [
            "shopping",
            "food",
            "sports",
            "classroom supplies",
        ],
        "learning_needs": [
            "word problems",
            "fractions",
            "unit rates",
        ],
        "curriculum_scope": {
            "grade": "6",
            "unit": "Ratios, rates, and fraction reasoning",
            "current_objective": (
                "Use division reasoning, visual models, and unit-rate "
                "thinking to solve Grade 6 math problems."
            ),
        },
        "contextualization_strategy": {
            "tone": "friendly Socratic tutor",
            "example_style": (
                "Connect abstract math to familiar real-life scenarios when "
                "it naturally supports the problem."
            ),
            "visual_style": "Use diagrams before abstract equations.",
            "avoid": [
                "revealing final answers too early",
                "forced personalization",
                "overly abstract explanations",
            ],
        },
    }


def get_context_profile(student: dict | None) -> dict:
    """
    Return a normalized contextualization profile.

    Existing older JSON files may not contain context_profile yet. This helper
    provides a stable default and also accepts the earlier learner_profile name
    if it exists.
    """
    default = _default_context_profile()

    if not isinstance(student, dict):
        student = {}

    raw = student.get("context_profile")

    # Backward compatibility with an earlier simple preference-layer name.
    if not isinstance(raw, dict):
        raw = student.get("learner_profile")

    if not isinstance(raw, dict):
        raw = {}

    learner = {
        **default["learner"],
        **(raw.get("learner") if isinstance(raw.get("learner"), dict) else {}),
    }

    learner["learning_style"] = _clean_list(
        learner.get("learning_style")
    ) or list(default["learner"]["learning_style"])

    curriculum_scope = {
        **default["curriculum_scope"],
        **(
            raw.get("curriculum_scope")
            if isinstance(raw.get("curriculum_scope"), dict)
            else {}
        ),
    }

    strategy = {
        **default["contextualization_strategy"],
        **(
            raw.get("contextualization_strategy")
            if isinstance(raw.get("contextualization_strategy"), dict)
            else {}
        ),
    }

    strategy["avoid"] = _clean_list(
        strategy.get("avoid")
    ) or list(default["contextualization_strategy"]["avoid"])

    # Missing legacy data gets defaults; an explicitly empty selection is a
    # saved preference. Preserve the mode through the same normalization used
    # for reads, conflict comparisons and writes.
    interests = _clean_list(raw["interests"]) if "interests" in raw else list(default["interests"])
    mode = raw.get("personalization_mode")
    if mode not in {"original", "use_interests"}:
        mode = "use_interests" if interests else "original"

    return {
        "learner": learner,
        "interests": interests,
        "personalization_mode": mode,
        "real_world_contexts": _clean_list(
            raw.get("real_world_contexts", default["real_world_contexts"])
        ) or list(default["real_world_contexts"]),
        "learning_needs": _clean_list(
            raw.get("learning_needs", default["learning_needs"])
        ) or list(default["learning_needs"]),
        "curriculum_scope": curriculum_scope,
        "contextualization_strategy": strategy,
    }


def update_context_profile(student_id: str, context_profile: dict) -> dict:
    """
    Persist the learner/course/context profile for one student.
    """
    student = load_student(student_id)

    desired_profile = get_context_profile(
        {
            "context_profile": context_profile,
        }
    )

    # Opening chat submits this form too. Unchanged settings need no write.
    if get_context_profile(student) == desired_profile:
        return student
    student["context_profile"] = desired_profile

    try:
        _write(student_id, student)
    except StudentMemoryConflictError:
        # A duplicate submit may have already saved exactly these settings.
        # Return fresh state; never replay the stale full student record.
        latest = load_student(student_id)
        if get_context_profile(latest) == desired_profile:
            return latest
        raise
    # A rejected stale submission must not update the profile mirror either.
    if _use_supabase_backend():
        _supabase_write_profile(student_id, student["context_profile"])
    return student



DEFAULT_SKILL_BUCKETS = {
    "Fraction comparison": {
        "description": "Compare fractions and reason about which fraction is larger or smaller.",
        "examples": [
            "compare fractions",
            "which fraction is larger",
            "which fraction is smaller",
            "comparing fractions with different denominators",
            "use common denominators to compare fractions",
        ],
    },
    "Equivalent fractions": {
        "description": "Recognize and generate equivalent fractions.",
        "examples": [
            "equivalent fractions",
            "rewrite fractions with the same value",
            "generate equivalent fractions",
            "rename fractions",
            "same value fractions",
        ],
    },
    "Fraction addition": {
        "description": "Add and subtract fractions using common denominators.",
        "examples": [
            "fraction addition",
            "adding fractions",
            "subtracting fractions",
            "common denominator",
            "least common denominator",
            "least common multiple",
        ],
    },
    "Dividing fractions": {
        "description": "Divide fractions using visual models, measurement division, and reciprocal reasoning.",
        "examples": [
            "dividing fractions",
            "division of fractions",
            "divide fractions",
            "how many unit fraction groups fit inside a fraction",
            "multiply by reciprocal",
            "reciprocal algorithm for fraction division",
            "measurement division with fractions",
            "counting one-eighth pieces in three-fourths",
        ],
    },
    "Ratios": {
        "description": "Understand, simplify, and reason about ratios and equivalent ratios.",
        "examples": [
            "ratio",
            "ratios",
            "equivalent ratios",
            "simplify a ratio",
            "compare two quantities",
            "part to part comparison",
            "ratio table",
        ],
    },
    "Unit rates": {
        "description": "Find rates per one unit, such as miles per hour or price per item.",
        "examples": [
            "unit rate",
            "unit rates",
            "rate per one",
            "miles per hour",
            "price per item",
            "cost per one",
            "distance per hour",
            "quantity per unit",
            "for each",
            "per hour",
        ],
    },
    "Fraction-decimal relationships": {
        "description": "Connect fractions and decimals as equivalent representations.",
        "examples": [
            "fractions and decimals",
            "fraction to decimal",
            "decimal equivalent",
            "convert fraction to decimal",
            "convert decimal to fraction",
            "tenths and hundredths",
            "1/2 equals 0.5",
            "3/4 equals 0.75",
        ],
    },
    "Data and statistics": {
        "description": "Analyze data using measures such as mean, median, mode, and range.",
        "examples": [
            "mode",
            "mean",
            "median",
            "range",
            "average",
            "data set",
            "frequency",
            "most common value",
        ],
    },
    "Word problems": {
        "description": "Represent and solve real-world math problems with equations or models.",
        "examples": [
            "word problem",
            "story problem",
            "real-world problem",
            "write an equation for the situation",
            "model a situation",
            "solve a contextual problem",
        ],
    },
}


def _student_file_path(student_id: str) -> Path:
    return MEMORY_DIR / f"{student_id}.json"


def _memory_json_fingerprint() -> tuple[tuple[str, int, int], ...]:
    """Return a lightweight fingerprint for real student memory files."""
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)

    entries = []

    for path in sorted(MEMORY_DIR.glob("*.json")):
        if path.name in EXCLUDED_MEMORY_FILES:
            continue

        try:
            stat = path.stat()
        except FileNotFoundError:
            continue

        entries.append(
            (
                path.name,
                int(stat.st_mtime_ns),
                int(stat.st_size),
            )
        )

    return tuple(entries)


@lru_cache(maxsize=128)
def _load_student_raw_cached(
    student_id: str,
    mtime_ns: int,
    size: int,
) -> str:
    """Read a student JSON file only when its mtime/size changes."""
    path = _student_file_path(student_id)
    return path.read_text(encoding="utf-8")


def _load_student_from_file(
    student_id: str,
    create_if_missing: bool = True,
) -> dict:
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    path = _student_file_path(student_id)

    if not path.exists():
        data = _default(student_id)
        if create_if_missing:
            _write_to_file(student_id, data)
        return data

    stat = path.stat()
    raw = _load_student_raw_cached(
        student_id,
        int(stat.st_mtime_ns),
        int(stat.st_size),
    )

    return _normalize_student_record(
        student_id,
        json.loads(raw),
    )


_student_read_scope = ContextVar("student_read_scope", default=None)


@contextmanager
def student_read_scope(*, enabled: bool = True):
    """A private snapshot for one Streamlit script run, never another session."""
    if not enabled:
        yield
        return
    scope = {
        "records": {},
        "reads": 0,
        "hits": 0,
        "writes": 0,
        "read_seconds": 0.0,
        "write_seconds": 0.0,
    }
    token = _student_read_scope.set(scope)
    started = time.perf_counter()
    try:
        yield
    finally:
        _student_read_scope.reset(token)
        if os.getenv("MATHBRIDGE_STREAMLIT_TIMINGS", "0") == "1":
            print(
                f"[STREAMLIT_STUDENT] elapsed_ms={(time.perf_counter() - started) * 1000:.1f} "
                f"reads={scope['reads']} snapshot_hits={scope['hits']} "
                f"writes={scope['writes']} "
                f"read_ms={scope['read_seconds'] * 1000:.1f} "
                f"write_ms={scope['write_seconds'] * 1000:.1f}",
                flush=True,
            )


def _invalidate_student_snapshot(student_id: str):
    scope = _student_read_scope.get()
    if scope is not None:
        scope["records"].pop(student_id, None)


def _refresh_student_snapshot(student_id: str, data: dict) -> None:
    """Keep the current Streamlit rerun on the just-written student version."""
    scope = _student_read_scope.get()
    if scope is not None:
        scope["records"][student_id] = deepcopy(data)


def load_student(student_id: str) -> dict:
    scope = _student_read_scope.get()
    if scope is None:
        return _load_student_uncached(student_id)
    records = scope["records"]
    if student_id not in records:
        scope["reads"] += 1
        read_started = time.perf_counter()
        records[student_id] = _load_student_uncached(student_id)
        scope["read_seconds"] += time.perf_counter() - read_started
    else:
        scope["hits"] += 1
    # Callers currently receive independent reads and may mutate their records.
    # Keep those mutations out of the shared read-only snapshot.
    return deepcopy(records[student_id])


def _load_student_uncached(student_id: str) -> dict:
    """
    Load one student's cumulative memory.

    Cloud path:
    - If MATHBRIDGE_DATA_BACKEND="supabase" and Supabase secrets exist,
      read from Supabase student_memory.

    Local fallback:
    - If Supabase is not configured, keep using data/memory/{student_id}.json.
    """
    if _use_supabase_backend():
        data = _supabase_read_student(student_id)

        if data is not None:
            return _normalize_student_record(student_id, data)

        # Seed Supabase from the existing demo JSON if it exists; otherwise
        # create the normal default student record.
        seeded = _load_student_from_file(
            student_id,
            create_if_missing=False,
        )
        seeded = _normalize_student_record(student_id, seeded)
        _supabase_write_student(student_id, seeded, create_if_missing=True)
        return seeded

    return _load_student_from_file(
        student_id,
        create_if_missing=True,
    )


@lru_cache(maxsize=16)
def _list_student_ids_cached(
    fingerprint: tuple[tuple[str, int, int], ...],
) -> tuple[str, ...]:
    """Return real student ids without re-reading unchanged JSON files."""
    student_ids = []

    for filename, _mtime_ns, _size in fingerprint:
        path = MEMORY_DIR / filename

        try:
            data = json.loads(path.read_text(encoding="utf-8"))

            if not isinstance(data, dict):
                continue

            if (
                "student_id" in data
                or "sessions" in data
                or "mastery" in data
                or "current_signals" in data
            ):
                student_ids.append(path.stem)

        except Exception:
            continue

    return tuple(sorted(student_ids))


def list_student_ids():
    """
    Return real student ids.

    Supabase mode reads student ids from the database. If the database is empty
    during first setup, we fall back to local demo JSON ids so teacher/class
    pages can still show Alex, Liam, and Maya and seed them on first load.
    """
    if _use_supabase_backend():
        ids = _supabase_list_student_ids()

        if ids:
            return list(ids)

    return list(
        _list_student_ids_cached(
            _memory_json_fingerprint()
        )
    )


def _compact_session_event(student_id: str, session_record: dict) -> dict:
    """Keep student_sessions lightweight: login/session metadata only, no chat content."""
    now = datetime.now(timezone.utc).isoformat()

    event_type = (
        session_record.get("event_type")
        or session_record.get("save_source")
        or "student_session"
    )

    login_time = (
        session_record.get("login_time_utc")
        or session_record.get("login_time")
        or session_record.get("timestamp")
        or now
    )

    compact = {
        "date": session_record.get("date", str(date.today())),
        "student_id": student_id,
        "event_type": event_type,
        "login_time_utc": login_time,
        "role": session_record.get("role"),
        "username": session_record.get("username"),
        "source": session_record.get("source", "student_page"),
    }

    return {
        key: value
        for key, value in compact.items()
        if value is not None and value != ""
    }


def save_session(student_id: str, session_data: dict):
    """Persist one session event.

    Supabase mode keeps public.student_sessions as a lightweight session/login
    log only, so it does not need to read student_memory first.
    """
    session_record = {
        "date": str(date.today()),
        **session_data,
    }

    if _use_supabase_backend():
        compact_record = _compact_session_event(
            student_id=student_id,
            session_record=session_record,
        )
        _supabase_insert_session(student_id, compact_record)
        return

    student = load_student(student_id)
    sessions = student.setdefault("sessions", [])
    sessions.append(session_record)
    _write(student_id, student)

def _build_weekly_summary(
    student_id: str,
    student: dict,
    signals: dict,
) -> dict:
    """Build the parent-facing summary without performing any storage I/O."""
    name = student.get("name", student_id.capitalize())

    concept = (
        signals.get("concept")
        or student.get("current_topic")
        or "the current math topic"
    )

    misconception = signals.get("misconception")
    next_support = signals.get("next_support")
    engagement = str(signals.get("engagement", "")).lower()

    if "active" in engagement or "engaged" in engagement:
        what_went_well = (
            f"{name} stayed engaged while practicing {concept} "
            "and continued working through the problem with support."
        )
    else:
        what_went_well = (
            f"{name} practiced {concept} and used tutoring support "
            "to work through the problem."
        )

    if misconception:
        needs_support = (
            f"Based on this session, {name} may need more practice with: "
            f"{misconception}."
        )
    else:
        needs_support = (
            f"No clear misconception was detected in the latest interaction. "
            f"Continue checking understanding of {concept} with more examples."
        )

    try_at_home = (
        next_support
        or f"Ask {name} to explain each step aloud while practicing {concept}."
    )

    return {
        "topics": concept,
        "what_went_well": what_went_well,
        "needs_support": needs_support,
        "try_at_home": try_at_home,
        "encouragement": (
            f"Great persistence, {name}! Keep encouraging careful reasoning "
            "and step-by-step explanations. This summary is based on recent "
            "tutoring interactions, not a formal assessment."
        ),
    }


def update_signals(student_id: str, signals: dict):
    """Persist one tutor turn with one student_memory write.

    current_signals, signals_history, and the parent weekly summary all derive
    from the same turn, so they are updated atomically in one read-modify-write.
    """
    student = load_student(student_id)

    stabilized_signals = _stabilize_engagement_signals(
        student=student,
        signals=signals,
    )

    student["current_signals"] = stabilized_signals

    history = student.setdefault("signals_history", [])
    history.append(
        {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            **stabilized_signals,
        }
    )

    # Weekly summary uses only the latest signals + existing student metadata.
    # Build it before the same write instead of doing read -> write -> read -> write.
    student["weekly_summary"] = _build_weekly_summary(
        student_id,
        student,
        stabilized_signals,
    )

    _write(student_id, student)


def update_weekly_summary(student_id: str):
    """Ensure the latest parent-facing summary is present.

    update_signals() already writes this summary in the same transaction. This
    function remains for compatibility with existing callers and becomes a
    no-op when the summary is already current.
    """
    student = load_student(student_id)
    signals = student.get("current_signals") or {}

    if not signals:
        return

    desired_summary = _build_weekly_summary(
        student_id,
        student,
        signals,
    )

    if student.get("weekly_summary") == desired_summary:
        return

    student["weekly_summary"] = desired_summary
    _write(student_id, student)


def update_mastery(
    student_id: str,
    signals: dict | None = None,
) -> dict:
    """
    Update one mastery skill after a completed tutoring session.

    This is a preliminary heuristic estimate, not a formal assessment.
    """
    student = load_student(student_id)

    if signals is None:
        signals = student.get("current_signals") or {}
    else:
        signals = _stabilize_engagement_signals(
            student=student,
            signals=signals,
        )

    concept = str(signals.get("concept") or "").strip()
    mastery = student.setdefault("mastery", {})

    if not concept:
        return {
            "updated": False,
            "reason": "No concept was recorded.",
        }

    skill, match_info = _match_mastery_skill(concept, mastery)

    if skill is None:
        return {
            "updated": False,
            "reason": f"No mastery category matched concept: {concept}",
            "match_info": match_info,
        }

    # If the skill bucket exists but this student's JSON does not yet have it,
    # initialize it conservatively at 50.
    old_score = int(mastery.get(skill, 50))

    if skill not in mastery:
        mastery[skill] = old_score

    delta, evidence = _calculate_mastery_delta(signals)

    if match_info:
        method = match_info.get("method", "unknown")
        confidence = match_info.get("confidence")
        if confidence is not None:
            evidence.append(
                f"Skill matched by {method} with confidence {confidence:.2f}."
            )
        else:
            evidence.append(
                f"Skill matched by {method}."
            )

    new_score = round(max(0.0, min(100.0, old_score + delta)), 1)
    if float(new_score).is_integer():
        new_score = int(new_score)
    mastery[skill] = new_score

    history = student.setdefault("mastery_history", [])
    history.append(
        {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "concept": concept,
            "skill": skill,
            "old_score": old_score,
            "delta": delta,
            "new_score": new_score,
            "evidence": evidence,
            "match_info": match_info,
        }
    )

    _write(student_id, student)

    return {
        "updated": True,
        "concept": concept,
        "skill": skill,
        "old_score": old_score,
        "delta": delta,
        "new_score": new_score,
        "evidence": evidence,
        "match_info": match_info,
    }


@lru_cache(maxsize=8)
def _load_skill_buckets_cached(
    mtime_ns: int,
    size: int,
) -> dict:
    """Load and normalize skill buckets only when the file changes."""
    try:
        loaded = json.loads(
            SKILL_BUCKETS_PATH.read_text(encoding="utf-8")
        )

        if isinstance(loaded, dict) and loaded:
            return _normalize_skill_buckets(loaded)

    except Exception:
        pass

    return DEFAULT_SKILL_BUCKETS


def _load_skill_buckets() -> dict:
    """
    Load skill buckets from data/memory/skill_buckets.json.

    If the file is missing or malformed, use a built-in default so the app
    remains stable during demos. The normalized result is cached by file
    mtime/size so update_mastery does not re-read the same config on each run.
    """

    if SKILL_BUCKETS_PATH.exists():
        try:
            stat = SKILL_BUCKETS_PATH.stat()
            return _load_skill_buckets_cached(
                int(stat.st_mtime_ns),
                int(stat.st_size),
            )
        except Exception:
            pass

    return DEFAULT_SKILL_BUCKETS


def _normalize_skill_buckets(raw: dict) -> dict:
    normalized = {}

    for skill, value in raw.items():
        skill_name = str(skill).strip()
        if not skill_name:
            continue

        if isinstance(value, dict):
            description = str(value.get("description", "")).strip()
            examples = value.get("examples", [])
        elif isinstance(value, list):
            description = ""
            examples = value
        else:
            description = str(value)
            examples = []

        clean_examples = [
            str(example).strip()
            for example in examples
            if str(example).strip()
        ]

        normalized[skill_name] = {
            "description": description,
            "examples": clean_examples,
        }

    return normalized or DEFAULT_SKILL_BUCKETS


def _bucket_text(skill: str, bucket: dict) -> str:
    examples = bucket.get("examples", [])
    description = bucket.get("description", "")

    return "\n".join(
        [
            f"Skill: {skill}",
            f"Description: {description}",
            "Examples:",
            *[f"- {example}" for example in examples],
        ]
    )


def _match_mastery_skill(
    concept: str,
    mastery: dict,
) -> tuple[str | None, dict]:
    """
    Map the LLM concept description to a mastery skill bucket.

    Preferred path:
    - Use embeddings to compare the Diagnostician Agent's concept string to
      skill bucket descriptions/examples.

    Safe fallback:
    - Use lightweight token/fuzzy overlap if embeddings are unavailable.
    """

    skill_buckets = _load_skill_buckets()

    if not skill_buckets:
        return None, {
            "method": "none",
            "reason": "No skill buckets are available.",
        }

    embedding_match = _match_skill_by_embedding(
        concept=concept,
        skill_buckets=skill_buckets,
    )

    if embedding_match is not None:
        skill, confidence = embedding_match
        return skill, {
            "method": "embedding",
            "confidence": confidence,
        }

    fallback_match = _match_skill_by_fallback(
        concept=concept,
        skill_buckets=skill_buckets,
        mastery=mastery,
    )

    if fallback_match is not None:
        skill, confidence, method = fallback_match
        return skill, {
            "method": method,
            "confidence": confidence,
        }

    return None, {
        "method": "fallback",
        "reason": "No skill bucket was similar enough.",
    }


def _match_skill_by_embedding(
    concept: str,
    skill_buckets: dict,
) -> tuple[str, float] | None:
    if not USE_SKILL_EMBEDDINGS:
        return None

    if not os.getenv("OPENAI_API_KEY"):
        return None

    try:
        skills = list(skill_buckets.keys())
        bucket_texts = [
            _bucket_text(skill, skill_buckets[skill])
            for skill in skills
        ]

        bucket_embeddings = _load_or_build_skill_embeddings(
            skills=skills,
            bucket_texts=bucket_texts,
        )

        if bucket_embeddings is None:
            return None

        embedder = OpenAIEmbeddings(
            model=EMBEDDING_MODEL,
            api_key=os.getenv("OPENAI_API_KEY"),
        )

        query_text = f"Student concept: {concept}"
        query_embedding = np.array(
            embedder.embed_query(query_text),
            dtype="float32",
        )

        query_norm = np.linalg.norm(query_embedding)

        if query_norm == 0:
            return None

        query_embedding = query_embedding / query_norm
        scores = bucket_embeddings @ query_embedding

        best_index = int(np.argmax(scores))
        confidence = float(scores[best_index])

        if confidence < SKILL_MATCH_THRESHOLD:
            return None

        return skills[best_index], confidence

    except Exception:
        return None


def _load_or_build_skill_embeddings(
    skills: list[str],
    bucket_texts: list[str],
) -> np.ndarray | None:
    MEMORY_DIR.parent.joinpath(".cache").mkdir(parents=True, exist_ok=True)

    fingerprint_payload = {
        "model": EMBEDDING_MODEL,
        "skills": skills,
        "bucket_texts": bucket_texts,
    }
    fingerprint = json.dumps(
        fingerprint_payload,
        ensure_ascii=False,
        sort_keys=True,
    )

    if SKILL_MATCH_CACHE_PATH.exists() and SKILL_MATCH_META_PATH.exists():
        try:
            meta = json.loads(
                SKILL_MATCH_META_PATH.read_text(encoding="utf-8")
            )

            if meta.get("fingerprint") == fingerprint:
                data = np.load(SKILL_MATCH_CACHE_PATH)
                embeddings = data["embeddings"].astype("float32")
                return _normalize_matrix(embeddings)
        except Exception:
            pass

    embedder = OpenAIEmbeddings(
        model=EMBEDDING_MODEL,
        api_key=os.getenv("OPENAI_API_KEY"),
    )

    embeddings = np.array(
        embedder.embed_documents(bucket_texts),
        dtype="float32",
    )

    np.savez_compressed(
        SKILL_MATCH_CACHE_PATH,
        embeddings=embeddings,
    )

    SKILL_MATCH_META_PATH.write_text(
        json.dumps(
            {
                "fingerprint": fingerprint,
                "model": EMBEDDING_MODEL,
                "skills": skills,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    return _normalize_matrix(embeddings)


def _normalize_matrix(matrix: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(
        matrix,
        axis=1,
        keepdims=True,
    )
    norms[norms == 0] = 1.0
    return matrix / norms


def _match_skill_by_fallback(
    concept: str,
    skill_buckets: dict,
    mastery: dict,
) -> tuple[str, float, str] | None:
    concept_tokens = set(_tokenize_skill_text(concept))

    if not concept_tokens:
        return None

    best_skill = None
    best_score = 0.0

    for skill, bucket in skill_buckets.items():
        bucket_tokens = set(
            _tokenize_skill_text(
                _bucket_text(skill, bucket)
            )
        )

        if not bucket_tokens:
            continue

        overlap = len(concept_tokens & bucket_tokens)
        coverage = overlap / max(1, len(concept_tokens))
        jaccard = overlap / max(1, len(concept_tokens | bucket_tokens))
        fuzzy = SequenceMatcher(
            None,
            concept.lower(),
            skill.lower(),
        ).ratio()

        # Prefer exact existing mastery label overlap when available, but still
        # allow new Grade 6 buckets like Unit rates to be initialized.
        label_bonus = 0.15 if skill in mastery else 0.0

        score = (0.65 * coverage) + (0.25 * fuzzy) + (0.10 * jaccard) + label_bonus

        if score > best_score:
            best_score = score
            best_skill = skill

    if best_skill is None:
        return None

    # Lower threshold than embedding because this is fallback and the buckets
    # include explicit examples.
    if best_score < 0.42:
        return None

    return best_skill, float(best_score), "fallback_token_fuzzy"


def _tokenize_skill_text(text: str) -> list[str]:
    text = text.lower()
    text = text.replace("÷", " divide ")
    text = text.replace("×", " times ")
    text = text.replace("-", " ")

    raw_tokens = re.findall(r"\d+/\d+|[a-zA-Z0-9]+", text)

    stop_words = {
        "a", "an", "the", "is", "are", "am", "to", "of", "in", "on",
        "at", "for", "from", "by", "with", "and", "or", "but", "as",
        "such", "using", "use", "student", "concept", "skill",
    }

    aliases = {
        "fractions": "fraction",
        "dividing": "divide",
        "division": "divide",
        "divided": "divide",
        "ratios": "ratio",
        "rates": "rate",
        "quarters": "quarter",
        "eighths": "eighth",
        "halves": "half",
        "miles": "mile",
        "hours": "hour",
        "decimals": "decimal",
        "problems": "problem",
        "groups": "group",
        "comparing": "compare",
        "comparison": "compare",
        "equivalent": "equivalent",
        "average": "mean",
    }

    tokens = []

    for token in raw_tokens:
        token = token.strip().lower()
        token = aliases.get(token, token)

        if token in stop_words:
            continue

        if len(token) > 4 and token.endswith("ing"):
            token = token[:-3]

        if len(token) > 3 and token.endswith("s"):
            token = token[:-1]

        token = aliases.get(token, token)

        if len(token) < 2 and not token.isdigit():
            continue

        tokens.append(token)

    return tokens


def _canonical_engagement_label(label: str | None) -> str:
    text = str(label or "").strip().lower()

    if not text:
        return "Moderate"

    if any(token in text for token in ("active", "engaged", "persistent")):
        return "Active"

    if any(
        token in text
        for token in (
            "low",
            "needs scaffold",
            "needs scaffolding",
            "frustrated",
            "disengaged",
        )
    ):
        return "Low"

    if "moderate" in text or "steady" in text:
        return "Moderate"

    return "Moderate"


def _engagement_score(label: str | None) -> float:
    canonical = _canonical_engagement_label(label).lower()
    return ENGAGEMENT_WEIGHTS.get(canonical, 0.0)


def _engagement_label_from_score(score: float) -> str:
    if score >= 0.55:
        return "Active"
    if score <= -0.45:
        return "Low"
    return "Moderate"


def _recent_engagement_labels(student: dict) -> list[str]:
    history = student.get("signals_history") or []

    labels: list[str] = []
    for record in history[-ENGAGEMENT_HISTORY_WINDOW:]:
        if not isinstance(record, dict):
            continue
        label = record.get("raw_engagement") or record.get("engagement")
        if label:
            labels.append(_canonical_engagement_label(label))

    return labels


def _smoothed_engagement(
    current_label: str | None,
    recent_labels: list[str] | None = None,
) -> tuple[str, float]:
    labels = [
        _canonical_engagement_label(label)
        for label in list(recent_labels or [])[-ENGAGEMENT_HISTORY_WINDOW:]
    ]
    labels.append(_canonical_engagement_label(current_label))

    weights = [0.15, 0.20, 0.25, 0.40]
    weights = weights[-len(labels):]

    total_weight = sum(weights) or 1.0
    score = sum(
        _engagement_score(label) * weight
        for label, weight in zip(labels, weights)
    ) / total_weight

    return _engagement_label_from_score(score), round(float(score), 3)


def _stabilize_engagement_signals(
    student: dict,
    signals: dict | None,
) -> dict:
    stabilized = dict(signals or {})

    raw_engagement = stabilized.get("engagement") or "Moderate"
    recent_labels = _recent_engagement_labels(student)
    smoothed_label, smoothed_score = _smoothed_engagement(
        current_label=raw_engagement,
        recent_labels=recent_labels,
    )

    stabilized["raw_engagement"] = _canonical_engagement_label(raw_engagement)
    stabilized["engagement"] = smoothed_label
    stabilized["engagement_score"] = smoothed_score

    return stabilized


def _calculate_mastery_delta(
    signals: dict,
) -> tuple[float, list[str]]:
    """
    Produce a conservative score change from -3 to +3.

    Engagement is treated as a smoothed score rather than a single hard label,
    so Moderate has a small effect and one noisy turn does not swing mastery.
    """
    delta = 0.0
    evidence = []

    misconception = signals.get("misconception")
    has_misconception = _has_meaningful_misconception(misconception)

    if has_misconception:
        delta -= 2.0
        evidence.append("A possible misconception was detected.")
    else:
        delta += 2.0
        evidence.append("No clear misconception was detected.")

    hint_count = _extract_hint_count(signals.get("hints_used"))

    if hint_count == 0:
        delta += 1.0
        evidence.append("The student completed the interaction without hints.")
    elif hint_count is not None and hint_count >= 3:
        delta -= 1.0
        evidence.append(
            f"The student requested substantial support ({hint_count} hints)."
        )
    elif hint_count is not None:
        evidence.append(
            f"The student used {hint_count} hint(s)."
        )

    try:
        engagement_score = float(
            signals.get("engagement_score")
            if signals.get("engagement_score") is not None
            else _engagement_score(signals.get("engagement"))
        )
    except (TypeError, ValueError):
        engagement_score = _engagement_score(signals.get("engagement"))

    engagement_label = _engagement_label_from_score(engagement_score)

    if engagement_score >= 0.55:
        delta += 1.0
        evidence.append("The student remained actively engaged.")
    elif engagement_score >= 0.20:
        delta += 0.5
        evidence.append("The student showed steady moderate engagement.")
    elif engagement_score <= -0.45:
        delta -= 1.0
        evidence.append("The student may need additional support.")
    else:
        evidence.append("Engagement was neutral in this session.")

    evidence.append(
        f"Engagement was smoothed as {engagement_label} "
        f"(score {engagement_score:.2f})."
    )

    delta = round(max(-3.0, min(3.0, delta)), 1)

    if float(delta).is_integer():
        delta = int(delta)

    return delta, evidence


def _extract_hint_count(value) -> int | None:
    if value is None:
        return None

    match = re.search(r"\d+", str(value))

    if not match:
        return None

    return int(match.group())


def _has_meaningful_misconception(value) -> bool:
    if value is None:
        return False

    text = str(value).strip().lower()

    if not text:
        return False

    no_misconception_values = {
        "none",
        "null",
        "n/a",
        "no",
        "—",
        "no misconception",
        "none detected",
        "no clear misconception detected",
        "no clear misconception detected.",
    }

    if text in no_misconception_values:
        return False

    if text.startswith("no clear misconception"):
        return False

    return True


def _clear_memory_caches():
    _load_student_raw_cached.cache_clear()
    _list_student_ids_cached.cache_clear()
    _load_skill_buckets_cached.cache_clear()


def _write_to_file(student_id: str, data: dict):
    MEMORY_DIR.mkdir(parents=True, exist_ok=True)
    path = _student_file_path(student_id)

    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)

    _clear_memory_caches()


def _write(student_id: str, data: dict):
    """Persist student memory to the selected backend.

    Supabase writes use optimistic locking and never fall back to local JSON.
    After a successful write, the current Streamlit rerun snapshot is refreshed
    with the new storage version so later reads in the same turn do not perform
    another Supabase SELECT.
    """
    _invalidate_student_snapshot(student_id)
    data = _normalize_student_record(student_id, data)
    write_started = time.perf_counter()

    if _use_supabase_backend():
        # Keep Supabase student_memory as the current student state only.
        # Detailed session/login logs belong in public.student_sessions.
        data.pop("latest_session_summary", None)
        data.pop("recent_session_summaries", None)
        data["sessions"] = []

        if _supabase_write_student(student_id, data):
            scope = _student_read_scope.get()
            if scope is not None:
                scope["writes"] += 1
                scope["write_seconds"] += time.perf_counter() - write_started
            _refresh_student_snapshot(student_id, data)
            return

    local_data = dict(data)
    local_data.pop("_storage_version", None)
    _write_to_file(student_id, local_data)

    scope = _student_read_scope.get()
    if scope is not None:
        scope["writes"] += 1
        scope["write_seconds"] += time.perf_counter() - write_started
    _refresh_student_snapshot(student_id, local_data)


def _default(student_id: str) -> dict:
    return {
        "student_id": student_id,
        "name": student_id.capitalize(),
        "current_topic": "Fractions",
        "context_profile": _default_context_profile(),
        "sessions": [],
        "mastery_history": [],
        "current_signals": {},
        "signals_history": [],
        "mastery": {
            "Fraction comparison": 85,
            "Equivalent fractions": 48,
            "Fraction addition": 35,
            "Dividing fractions": 50,
            "Ratios": 50,
            "Unit rates": 50,
            "Fraction-decimal relationships": 50,
            "Data and statistics": 50,
            "Word problems": 58,
        },
        "weekly_summary": {
            "topics": "fractions: comparison and addition",
            "what_went_well": (
                "Improved at identifying which fraction is larger "
                "using drawings."
            ),
            "needs_support": (
                "Still needs practice understanding equivalent fractions."
            ),
            "try_at_home": (
                "Use pizza slices, drawings, or measuring cups "
                "to compare equal parts."
            ),
            "encouragement": (
                "Great persistence this week! Encourage your child "
                "to explain their thinking out loud."
            ),
        },
        "insights": [
            {
                "title": "Misconception Alert",
                "body": (
                    "Student may be adding numerators and denominators "
                    "directly when adding fractions."
                ),
            },
            {
                "title": "Instructional Suggestion",
                "body": (
                    "Use visual area models before moving to symbolic "
                    "fraction addition."
                ),
            },
            {
                "title": "Grouping Suggestion",
                "body": (
                    "Consider small-group practice with students showing "
                    "similar misconception patterns."
                ),
            },
        ],
    }
