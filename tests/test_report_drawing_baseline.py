"""Captured pre-rollback failures: complete authored SVG survives the baseline.

These checks verify transport and coordinates, not generated teaching quality.
That requires fresh student-session screenshots.
"""
import json
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET

import pytest

from ai.hints.tutor_chain import _normalize_tutor_visual_candidate, _tutor_response_format
from ai.visuals.visual_planner import _clean_svg, validate_visual_candidate

CASES = json.loads((Path(__file__).parent / 'fixtures/report_restore_grade6.json').read_text())


@pytest.mark.parametrize('case', CASES, ids=lambda case: case['label'])
def test_complete_authored_diagrams_are_not_lost_to_later_ownership_contracts(case):
    with patch('ai.visuals.visual_planner.record_svg_stages'), \
         patch('langchain_openai.ChatOpenAI.invoke', side_effect=AssertionError('No drawing call')):
        result = validate_visual_candidate(_normalize_tutor_visual_candidate({
            **case, 'show_visual': True,
        }))
    assert result['needs_visual'], result
    before = ET.fromstring(_clean_svg(case['svg']))
    after = ET.fromstring(result['visual_data']['svg'])
    # These captures have no applicable baseline completion. Their authored
    # geometry and labels must survive, including the displaced number-line case.
    coordinates = {'x', 'y', 'x1', 'x2', 'y1', 'y2', 'cx', 'cy', 'r',
                   'width', 'height', 'points', 'd', 'transform'}
    def members(root):
        return [(n.tag, {k:v for k,v in n.attrib.items() if k in coordinates}, n.text)
                for n in root.iter() if n is not root]
    assert members(after) == members(before)


def test_restored_visual_wire_keeps_understanding_and_grading_contracts():
    schema = _tutor_response_format()['json_schema']['schema']
    assert {'problem_understanding', 'free_turn'} <= schema['properties'].keys()
    visual = schema['properties']['visual_output']['properties']
    assert not {'scene_layout', 'scene_subjects', 'reference_transforms'} & visual.keys()
    assert set(visual['example']['properties']) == {'scope', 'text'}
    refs = {item['$ref'].split('/')[-1] for item in visual['local_geometry']['items']['anyOf']}
    assert 'number_line_ticks' in refs
    assert not {'axis_displacement', 'triangle_marks', 'prism_layers'} & refs
    assert {'explanation', 'question'} == schema['$defs']['hint']['properties'].keys()


def test_current_hint_keeps_one_example_and_formula_with_restored_drawing():
    from ai.hints.tutor_chain import _parse_json_response
    sections = {'explanation': {'en': 'Meaning of the relationship.', 'zh': '关系的含义。', 'es': ''},
                'question': {'en': 'What is your next step?', 'zh': '下一步是什么？', 'es': ''}}
    example = {'en': 'One shared example.', 'zh': '同一份例子。', 'es': ''}
    result = _parse_json_response(json.dumps({
        'answer': sections, 'formula_reference_id': 'none',
        'custom_formula': {'latex':'a=b+c', 'symbols':[
            {'symbol':'a', 'meaning':{'en':'total quantity', 'zh':'总量', 'es':''}}]},
        'visual_output': {'show_visual':True, 'example':{'scope':'current_problem','text':example},
                         'svg':'<svg viewBox="0 0 100 100"><rect x="10" y="10" width="80" height="80"/></svg>',
                         'matched_hint':sections},
    }), 'English/Chinese')
    for hint in (result['answer'], result['tutor_visual_output']['matched_hint']):
        assert hint.count(example['en']) == hint.count(example['zh']) == 1
        assert 'a=b+c' in hint and 'total quantity' in hint and '总量' in hint
        assert hint.index('Meaning of the relationship.') < hint.index('a=b+c') < hint.index(example['en'])


@pytest.mark.parametrize('svg', ['', '<svg viewBox="0 0 720 360"><circle cx="80" cy="80" r="20"/></svg>'])
def test_course_review_never_retries_a_model_when_old_ownership_is_absent(svg):
    from ai.visuals.tutor_visual_review import review_tutor_visual_candidate
    with patch('ai.visuals.visual_planner.record_svg_stages'), \
         patch('ai.visuals.tutor_visual_review._repair', side_effect=AssertionError('No repair call')), \
         patch.dict('os.environ', {'OPENAI_API_KEY': 'test'}):
        result = review_tutor_visual_candidate({'show_visual': True, 'svg': svg})
    assert result['visual_review']['repair_attempts'] == 0
    assert result['needs_visual'] is bool(svg)


@pytest.mark.parametrize('numerator,denominator', [(1, 4), (3, 4), (5, 6), (7, 3)])
def test_baseline_fraction_bars_preserve_numerator_and_equal_wholes(numerator, denominator):
    payload = dict(show_visual=True,
        svg='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 360"><g id="bars"/></svg>',
        local_geometry=[dict(kind='fraction_bars', target_id='bars', x=20, y=80,
                             width=660, height=60, row_gap=20, whole_gap=15,
                             bars=[dict(numerator=numerator, denominator=denominator, fill='#ff0000')])])
    with patch('ai.visuals.visual_planner.record_svg_stages'):
        result = validate_visual_candidate(payload)
    assert result['needs_visual']
    root = ET.fromstring(result['visual_data']['svg'])
    cells = root.findall('.//{*}rect')
    assert len(cells) == ((numerator + denominator - 1) // denominator) * denominator
    assert sum(n.get('fill') == '#ff0000' for n in cells) == numerator
    assert len({n.get('width') for n in cells}) == 1
