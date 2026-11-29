import contextlib
import io
import json
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET

from ai.visuals.visual_planner import _clean_svg, validate_visual_candidate


def test_real_contextual_silhouette_survives_the_existing_render_chain():
    payload = json.loads((Path(__file__).parent / 'fixtures/interest_muffin_live.json').read_text())
    with patch('ai.visuals.visual_planner.record_svg_stages'), \
            patch('langchain_openai.ChatOpenAI.invoke', side_effect=AssertionError('No extra call')), \
            contextlib.redirect_stdout(io.StringIO()):
        result = validate_visual_candidate(payload)
    assert result['needs_visual'], result
    root = ET.fromstring(result['visual_data']['svg'])
    source = ET.fromstring(payload['svg'])
    prototype = root.find('.//*[@id="m1"]')
    assert len(prototype.findall('{*}path')) == 2
    assert len(prototype.findall('{*}circle')) == 1
    instances = root.findall('.//{*}use')
    assert len(instances) == 11
    assert all(n.get('href') == '#m1' for n in instances)
    for i in range(1, 13):
        assert root.find(f'.//*[@id="m{i}"]').get('transform') == source.find(f'.//*[@id="m{i}"]').get('transform')


def test_internal_references_preserve_identity_without_leaving_broken_attributes():
    svg = '''<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink">
      <defs><g id="subject"><path d="M0 0L10 0L5 10Z"/></g></defs>
      <use id="a" href="#subject"/><use id="b" xlink:href='#subject'/>
      <use id="remote" href="https://example.com/image.svg#subject"/>
      <image href="data:image/svg+xml;base64,abc"/>
      <a href="https://example.com"><text x="1" y="2">A link</text></a>
    </svg>'''
    cleaned = _clean_svg(svg)
    root = ET.fromstring(cleaned)
    assert root.find('.//*[@id="a"]').get('href') == '#subject'
    assert root.find('.//*[@id="b"]').get('href') == '#subject'
    assert root.find('.//*[@id="remote"]').get('href') is None
    assert root.find('.//{*}image').get('href') is None
    assert root.find('.//{*}a').get('href') is None
    assert ET.tostring(ET.fromstring(_clean_svg(cleaned))) == ET.tostring(root)


def test_subject_features_follow_local_prototype_identity_not_labels_or_other_objects():
    import copy
    payload = json.loads((Path(__file__).parent / 'fixtures/interest_muffin_live.json').read_text())
    root = ET.fromstring(payload['svg'])
    root.find('.//*[@id="m1"]/{*}path').set('id', 'subject-contour')
    payload['svg'] = ET.tostring(root, encoding='unicode')
    payload['scene_subjects'] = [{'scope': 'current_problem', 'name': 'authored subject',
                                  'group_id': 'm2', 'features': [
                                      {'id': 'subject-contour', 'description': 'recognizable contour'}]}]
    with patch('ai.visuals.visual_planner.record_svg_stages'), contextlib.redirect_stdout(io.StringIO()):
        assert validate_visual_candidate(payload)['needs_visual']
        missing = copy.deepcopy(payload)
        missing['scene_subjects'][0]['features'][0]['id'] = 'missing-feature'
        assert not validate_visual_candidate(missing)['needs_visual']
        unrelated = copy.deepcopy(payload)
        unrelated['scene_subjects'][0]['group_id'] = 'heading'
        assert not validate_visual_candidate(unrelated)['needs_visual']
