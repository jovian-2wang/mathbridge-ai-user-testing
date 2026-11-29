"""Safe, log-only deployment diagnostics; never include config or credentials."""

from functools import lru_cache
import hashlib
import inspect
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
    from ai.visuals import geometry_handoff
    from ai.visuals import measured_diagrams
    from ai.visuals import svg_arithmetic
    from ai.hints import tutor_chain
    from ai.visuals import visual_planner
    from ai.visuals import scene_layout
    from ai.visuals import scene_contract
    from ai import evidence_contract
    from memory import student_memory
    source = Path(student_module.__file__)
    print("[MATHBRIDGE_RELEASE] " + json.dumps({
        "release": "scene-relations-and-profile-ownership-v3",
        "student_source_sha256": hashlib.sha256(source.read_bytes()).hexdigest()[:16],
        "drawing_source_sha256": {
            module.__name__: hashlib.sha256(Path(module.__file__).read_bytes()).hexdigest()[:16]
            for module in (geometry_handoff, measured_diagrams, svg_arithmetic, tutor_chain, visual_planner, scene_layout, scene_contract, evidence_contract, student_memory)
        },
        "browser_layout_sha256": hashlib.sha256((source.parent / "assets" / "svg_label_layout.js").read_bytes()).hexdigest()[:16],
        "loaded_shared_arithmetic": "apply_arithmetic" in inspect.unwrap(visual_planner.validate_visual_candidate).__code__.co_names,
        "loaded_reuse_helper": callable(getattr(student_module, "reusable_course_visual", None)),
        "loaded_legacy_empty_svg_warning": any(
            _contains_legacy_warning(value.__code__)
            for value in vars(student_module).values()
            if isinstance(value, FunctionType)
            and value.__module__ == student_module.__name__
        ),
    }), flush=True)
