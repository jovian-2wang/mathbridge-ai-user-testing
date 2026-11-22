"""Safe, log-only deployment diagnostics; never include config or credentials."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path
from types import CodeType, FunctionType


def _contains_legacy_warning(code):
    return any(
        (isinstance(value, str) and "DEBUG: llm_svg was requested" in value)
        or (isinstance(value, CodeType) and _contains_legacy_warning(value))
        for value in code.co_consts
    )


@lru_cache(maxsize=1)
def log_loaded_release(student_module):
    """Inspect loaded bytecode as well as disk, once per application process."""
    source = Path(student_module.__file__)
    print("[MATHBRIDGE_RELEASE] " + json.dumps({
        "release": "topic2-original-reference-v7",
        "student_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest()[:16],
        "loaded_reuse_helper": callable(getattr(student_module, "reusable_course_visual", None)),
        "loaded_legacy_empty_svg_warning": any(
            _contains_legacy_warning(value.__code__)
            for value in vars(student_module).values()
            if isinstance(value, FunctionType)
            and value.__module__ == student_module.__name__
        ),
    }), flush=True)
