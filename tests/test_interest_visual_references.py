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
    assert not root.findall('.//{*}use')
    for i in range(1, 13):
        instance = root.find(f'.//*[@id="m{i}"]')
        assert instance.get('transform') == source.find(f'.//*[@id="m{i}"]').get('transform')
        assert len(instance.findall('.//{*}path')) == 2
        assert len(instance.findall('.//{*}circle')) == 1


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
    assert root.find('.//*[@id="a"]//{*}path').get('d') == 'M0 0L10 0L5 10Z'
    assert root.find('.//*[@id="b"]//{*}path').get('d') == 'M0 0L10 0L5 10Z'
    assert root.find('.//*[@id="remote"]') is None
    assert root.find('.//{*}image').get('href') is None
    assert root.find('.//{*}a').get('href') is None
    assert ET.tostring(ET.fromstring(_clean_svg(cleaned))) == ET.tostring(root)


def test_reference_resolution_preserves_nested_transform_order_and_owned_geometry():
    svg='''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 360">
    <defs><g id="source" transform="scale(2)"><path id="outline" d="M0 0L20 0L10 20Z"/>
      <circle cx="8" cy="5" r="2"/></g>
      <g id="nested"><use href="#source" x="3" y="4"/></g></defs>
    <g id="part" data-scene-object="translate"><g id="collection">
      <use id="first" href="#nested" x="100" y="80" transform="rotate(10)" fill="#abc"/>
      <use id="second" href="#source" x="200" y="80" fill="#def"/></g>
      <text id="amount" x="150" y="50" data-label-kind="outside" data-label-owner="collection">Two units</text>
    </g></svg>'''
    with patch('ai.visuals.visual_planner.record_svg_stages'), contextlib.redirect_stdout(io.StringIO()):
        result=validate_visual_candidate({'show_visual':True,'svg':svg,'scene_layout':{'version':2},'local_geometry':[]})
    assert result['needs_visual'],result
    root=ET.fromstring(result['visual_data']['svg'])
    assert root.find('.//*[@id="first"]').get('transform') == 'rotate(10) translate(100 80)'
    assert root.find('.//*[@id="second"]').get('fill') == '#def'
    assert len(root.find('.//*[@id="collection"]').findall('.//{*}path')) == 2
    assert not root.findall('.//{*}use')
    ids=[n.get('id') for n in root.iter() if n.get('id')]
    assert len(ids)==len(set(ids))
    layout=json.loads(root.get('data-scene-layout'))
    assert next(l for l in layout['labels'] if l['target_id']=='amount')['owner_id']=='collection'


def test_cyclic_or_missing_local_references_are_not_silently_partial_pictures():
    for body in ['<g id="a"><use href="#a"/></g>', '<use href="#missing"/>']:
        assert _clean_svg('<svg xmlns="http://www.w3.org/2000/svg">'+body+'</svg>') == ''
