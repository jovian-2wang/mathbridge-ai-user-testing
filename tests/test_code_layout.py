"""Resource and import contracts that must survive moving runtime packages."""
import ast
import json
from pathlib import Path

from ai.hints import instructional_support_repository as hints
from ai.hints import tutor_chain
from ai.visuals import visual_representation_selector as selector

ROOT = Path(__file__).resolve().parents[1]


def test_hint_and_visual_policy_reads_survive_package_moves():
    policy = selector._load_policy()
    assert policy and policy['disclosure_relation_types']
    assert tutor_chain._visual_disclosure_relation_ids() == ', '.join(
        str(value) for value in policy['disclosure_relation_types'] if str(value).strip()
    )
    assert hints.TEXTBOOK_HINT_PATH == ROOT / 'data/curriculum_runtime/textbook_hint_references.json'
    assert hints._bundled_hint_index(), 'Moving the hint code must not silently drop the bundled catalog'


def test_application_code_does_not_import_archived_modules():
    paths = [ROOT / 'app.py', ROOT / 'runtime_release.py']
    paths += [p for folder in ('ai', 'ui', 'memory') for p in (ROOT / folder).rglob('*.py')]
    for path in paths:
        for node in ast.walk(ast.parse(path.read_text())):
            names = ([n.name for n in node.names] if isinstance(node, ast.Import)
                     else [node.module or ''] if isinstance(node, ast.ImportFrom) else [])
            assert not any(n == 'archive' or n.startswith('archive.') for n in names), path


def test_student_and_review_use_the_same_relocated_modules():
    from ui import student
    from ai.visuals import tutor_visual_review, visual_planner
    assert student.get_tutor_response_payload_with_context is tutor_chain.get_tutor_response_payload_with_context
    assert student.validate_visual_candidate is visual_planner.validate_visual_candidate
    assert tutor_visual_review.validate_visual_candidate is visual_planner.validate_visual_candidate
