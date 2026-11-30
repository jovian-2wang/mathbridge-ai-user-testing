import contextlib
import io
import json
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET

from ai.visuals.visual_planner import _clean_svg, validate_visual_candidate


def test_repeated_leaf_glyphs_keep_their_style_frame_and_collection_membership():
    from ai.hints.tutor_chain import _normalize_tutor_visual_candidate
    payload=json.loads((Path(__file__).parent/'fixtures/interest_nested_collection_live.json').read_text())
    with patch('ai.visuals.visual_planner.record_svg_stages'):
        result=validate_visual_candidate(_normalize_tutor_visual_candidate(payload))
    assert result['needs_visual'],result
    root=ET.fromstring(result['visual_data']['svg'])
    wrapper=root.find('.//*[@id="pages"]')
    original=ET.fromstring(payload['svg']).find('.//*[@id="pages"]')
    assert len(wrapper)==24 and wrapper.attrib==original.attrib
    assert all(n.get('data-scene-unit')=='true' for n in wrapper)
    assert [[child.attrib for child in n] for n in wrapper]==[[child.attrib for child in n] for n in original]
    for bad_svg in [payload['svg'].replace('id="p01"','id="p01" data-label-kind="edge"'),
                    payload['svg'].replace('x="48" y="72" width="24"','data-math-x="48" x="48" y="72" width="24"')]:
        with patch('ai.visuals.visual_planner.record_svg_stages'):
            bad=validate_visual_candidate(_normalize_tutor_visual_candidate({**payload,'svg':bad_svg}))
        assert not bad['needs_visual']


def test_live_expression_pairs_feed_one_prism_boundary_and_retain_label_incidence():
    from ai.hints.tutor_chain import _normalize_tutor_visual_candidate
    payload=json.loads((Path(__file__).parent/'fixtures/interest_prism_expression_pairs_live.json').read_text())
    with patch('ai.visuals.visual_planner.record_svg_stages'), patch('langchain_openai.ChatOpenAI.invoke',side_effect=AssertionError('No extra call')):
        result=validate_visual_candidate(_normalize_tutor_visual_candidate(payload))
    assert result['needs_visual'],result
    root=ET.fromstring(result['visual_data']['svg'])
    assert root.find('.//*[@id="block_top"]').get('points')=='135,149 263,149 318,209 190,209'
    assert len(root.findall('.//{*}polygon'))==3
    assert len(root.find('.//*[@data-layer-grid="true"]').findall('{*}line'))==5
    assert len(root.find('.//*[@data-layer-sides="true"]').findall('{*}line'))==2
    edges=[n for n in root.findall('.//{*}text') if n.get('data-label-kind')=='edge']
    assert [(n.get('data-label-owner'),n.get('data-label-vertices')) for n in edges]==[('block_top','0,1'),('block_top','1,2')]


def test_region_callout_keeps_its_actual_closed_shape_owner():
    from ai.hints.tutor_chain import _normalize_tutor_visual_candidate
    payload=json.loads((Path(__file__).parent/'fixtures/interest_segment_indices_live.json').read_text())
    with patch('ai.visuals.visual_planner.record_svg_stages'):
        result=validate_visual_candidate(_normalize_tutor_visual_candidate(payload))
    assert result['needs_visual'],result
    root=ET.fromstring(result['visual_data']['svg'])
    labels=json.loads(root.get('data-scene-layout'))['labels']
    assert all(l['kind']=='outside' for l in labels if l['owner_id'] in {'percentBar','percentPart'})
    assert len(root.findall('.//*[@data-scene-unit="true"]'))==20


def test_explicit_prism_members_transfer_across_groups_but_not_across_objects():
    from ai.hints.tutor_chain import _normalize_tutor_visual_candidate
    payload=json.loads((Path(__file__).parent/'fixtures/interest_prism_external_members_live.json').read_text())
    # The captured old response predates this explicit ownership contract.
    # Add declarations only; do not change any authored coordinates or labels.
    spec=payload['local_geometry'][0]
    spec.update(boundary_id='solid_body_shape',derived_ids=['front_vertical','bottom_edge','side_bottom','side_top','back_vertical'])
    with patch('ai.visuals.visual_planner.record_svg_stages'):
        result=validate_visual_candidate(_normalize_tutor_visual_candidate(payload))
    assert result['needs_visual'],result
    root=ET.fromstring(result['visual_data']['svg'])
    assert all(root.find('.//*[@id="'+i+'"]') is None for i in spec['derived_ids'])
    assert root.find('.//*[@id="width_edge"]') is not None
    assert root.find('.//*[@id="solid_body_shape"]') is not None
    spec['derived_ids'].append('heading')
    with patch('ai.visuals.visual_planner.record_svg_stages'):
        rejected=validate_visual_candidate(_normalize_tutor_visual_candidate(payload))
    assert not rejected['needs_visual']


def test_captured_prism_transfers_exact_extruded_faces_to_one_constructor():
    from ai.hints.tutor_chain import _normalize_tutor_visual_candidate
    payload=json.loads((Path(__file__).parent/'fixtures/interest_prism_owned_faces_live.json').read_text())
    with patch('ai.visuals.visual_planner.record_svg_stages'):
        result=validate_visual_candidate(_normalize_tutor_visual_candidate(payload))
    assert result['needs_visual'],result
    root=ET.fromstring(result['visual_data']['svg'])
    assert len(root.findall('.//{*}polygon'))==3
    assert len(root.find('.//*[@data-layer-grid="true"]').findall('{*}line'))==5
    assert len(root.find('.//*[@data-layer-sides="true"]').findall('{*}line'))==2
    assert root.find('.//*[@id="top_face"]').get('points')=='210,105 440,105 515,147 285,147'
    assert root.find('.//*[@id="front_face"]') is None
    assert root.find('.//*[@id="heading"]') is not None
    bad={**payload,'svg':payload['svg'].replace('data-label-owner="top_face"','data-label-owner="front_face"')}
    with patch('ai.visuals.visual_planner.record_svg_stages'):
        rejected=validate_visual_candidate(_normalize_tutor_visual_candidate(bad))
    assert not rejected['needs_visual']


def test_captured_explicit_sector_closure_keeps_pizza_structure():
    from ai.hints.tutor_chain import _normalize_tutor_visual_candidate
    payload=json.loads((Path(__file__).parent/'fixtures/interest_explicit_sector_closure_live.json').read_text())
    with patch('ai.visuals.visual_planner.record_svg_stages'):
        result=validate_visual_candidate(_normalize_tutor_visual_candidate(payload))
    assert result['needs_visual'],result
    root=ET.fromstring(result['visual_data']['svg'])
    assert root.find('.//*[@id="pizza2_unshaded"]').get('d').endswith(' Z')
    assert root.find('.//*[@id="pizza1_crust"]').get('r')=='72'
    assert len(root.find('.//*[@id="pizza2_toppings"]'))==2


def test_complete_canvas_missing_only_root_close_preserves_authored_cakes():
    from ai.visuals.visual_planner import normalize_svg_syntax
    payload=json.loads((Path(__file__).parent/'fixtures/interest_complete_root_live.json').read_text())
    with patch('ai.visuals.visual_planner.record_svg_stages'):
        result=validate_visual_candidate(payload)
    assert result['needs_visual'],result
    root=ET.fromstring(result['visual_data']['svg'])
    assert all(root.find('.//*[@id="'+key+'"]') is not None for key in ('cake1body','cake2body','cake1frosting','cake2frosting'))
    assert normalize_svg_syntax('<svg><g>')=='<svg><g>'
    assert normalize_svg_syntax('<svg><rect')=='<svg><rect'
    assert normalize_svg_syntax('<svg></svg><svg>')=='<svg></svg><svg>'


def test_captured_fraction_underlay_does_not_hide_the_unselected_half():
    payload=json.loads((Path(__file__).parent/'fixtures/interest_fraction_paint_live.json').read_text())
    with patch('ai.visuals.visual_planner.record_svg_stages'):
        result=validate_visual_candidate(payload)
    assert result['needs_visual'],result
    root=ET.fromstring(result['visual_data']['svg'])
    assert root.find('.//*[@id="pie1_filling"]').get('fill')=='none'
    assert root.find('.//*[@id="pie1_shaded"]').get('fill')=='#F6B44B'
    assert root.find('.//*[@id="pie2_filling"]').get('fill')=='#FFF1C7'
    assert root.find('.//*[@id="pie1_crust"]').get('stroke')=='#8C4F2B'


def test_empty_transport_fragment_recovers_explicit_subject_instances_only():
    from ai.visuals.scene_contract import bind_example_region
    payload=json.loads((Path(__file__).parent/'fixtures/interest_embedded_example_live.json').read_text())
    bound=bind_example_region(payload['svg'],payload['example'],payload['scene_subjects'])
    assert bind_example_region(bound,payload['example'],payload['scene_subjects'])==bound
    root=ET.fromstring(bound)
    for role,count in [('current_problem',15),('teaching_example',6)]:
        region=root.find('.//*[@data-scene-role="'+role+'"]')
        assert len(region.findall('.//{*}use'))==count
    with patch('ai.visuals.visual_planner.record_svg_stages'):
        result=validate_visual_candidate({**payload,'svg':bound})
    assert result['needs_visual'],result
    import pytest
    conflict=json.loads(json.dumps(payload['scene_subjects']))
    conflict[1]['recognition']['structure_ids'].append('bone_proto')
    with pytest.raises(ValueError,match='conflicting scopes'):
        bind_example_region(payload['svg'],payload['example'],conflict)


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


def test_example_prose_has_one_owner_in_both_visible_response_paths():
    from ai.hints.tutor_chain import _parse_json_response
    localized=lambda text:dict.fromkeys(('en','es','zh'),text)
    sections={'explanation':localized('Reason'), 'example':localized('Unowned stale example'),
              'question':localized('Your turn?')}
    for scope in ('current_problem','teaching_example'):
        raw={'answer':dict(sections),'visual_output':{
            'matched_hint':dict(sections),'example':{'scope':scope,'text':localized('The owned scene example')}}}
        with patch('langchain_openai.ChatOpenAI.invoke',side_effect=AssertionError('No extra call')):
            result=_parse_json_response(json.dumps(raw),'English')
        for text in (result['answer'],result['tutor_visual_output']['matched_hint']):
            assert 'The owned scene example' in text
            assert 'Unowned stale example' not in text


def test_separate_example_requires_pictured_non_nested_regions():
    import pytest
    from ai.visuals.scene_contract import validate_example_scene
    example={'scope':'teaching_example','text':{'en':'An independent example'}}
    valid='<svg><g data-scene-role="current_problem"><circle r="4"/></g><g data-scene-role="teaching_example"><path d="M0 0L4 4"/></g></svg>'
    validate_example_scene(valid,example)
    validate_example_scene('<svg><g><circle r="4"/></g></svg>',{'scope':'current_problem'})
    for invalid in [valid.replace('teaching_example','current_problem'),
                    valid.replace('<path d="M0 0L4 4"/>','<text>Only a caption</text>'),
                    '<svg><g data-scene-role="current_problem"><g data-scene-role="teaching_example"><circle r="4"/></g></g></svg>']:
        with pytest.raises(ValueError):validate_example_scene(invalid,example)


def test_owned_example_fragment_joins_without_moving_or_copying_either_scene():
    from ai.hints.tutor_chain import _normalize_tutor_visual_candidate
    main='''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 360">
      <g id="original" data-scene-object="translate"><rect id="given" x="80" y="60" width="180" height="40"/></g></svg>'''
    fragment='''<g id="example" data-scene-object="translate"><path id="analogy" d="M80 230L200 230L200 270Z"/></g>'''
    normalized=_normalize_tutor_visual_candidate({'show_visual':True,'svg':main,
        'example':{'scope':'teaching_example','text':{'en':'An owned example'},'svg':fragment},
        'scene_layout':{'version':2},'local_geometry':[]})
    with patch('ai.visuals.visual_planner.record_svg_stages'), \
            patch('langchain_openai.ChatOpenAI.invoke',side_effect=AssertionError('No extra call')):
        result=validate_visual_candidate(normalized)
    assert result['needs_visual'],result
    root=ET.fromstring(result['visual_data']['svg'])
    assert root.find('.//*[@id="given"]').attrib==ET.fromstring(main).find('.//*[@id="given"]').attrib
    assert root.find('.//*[@id="analogy"]').get('d')=='M80 230L200 230L200 270Z'
    assert len(root.findall('.//*[@id="analogy"]'))==1
    assert root.find('.//*[@id="example"]').get('transform') is None
    assert root.find('.//*[@id="original"]').get('transform') is None


def test_parent_ownership_follows_the_authored_subject_not_an_invented_id():
    from ai.visuals.scene_contract import lower_scene
    svg='''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 360">
      <g id="scene" data-scene-object="translate"><g id="subject" transform="translate(40 20)">
        <path d="M40 60L80 60L70 90L50 90Z"/><circle cx="60" cy="55" r="22"/>
        <text id="label" x="60" y="120" data-label-kind="outside" data-label-owner="parent">A group</text>
      </g></g></svg>'''
    lowered,scene,_=lower_scene(svg,{'version':2},[])
    assert next(l for l in scene['labels'] if l['target_id']=='label')['owner_id']=='subject'
    assert ET.fromstring(lowered).find('.//*[@id="subject"]').get('transform')=='translate(40 20)'


def test_physical_subject_interior_is_not_frozen_as_a_page_caption():
    from ai.visuals.scene_contract import lower_scene
    svg='''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 360">
      <g id="scene" data-scene-object="translate"><g id="subject">
        <path id="surface" d="M30 125L70 125L82 137L170 137L170 230L30 230Z" fill="purple"/>
        <circle cx="100" cy="174" r="22" fill="white"/>
        <text id="symbol" x="100" y="215" data-label-kind="inside" data-label-owner="surface">?</text>
      </g></g></svg>'''
    lowered,scene,_=lower_scene(svg,{'version':2},[])
    assert scene['labels'][0]['kind']=='inside'
    assert scene['labels'][0]['owner_id']=='surface'
    assert ET.fromstring(lowered).find('.//*[@id="symbol"]').get('y')=='215'


def test_captured_diameter_fraction_and_solid_dimensions_complete_without_llm():
    for fixture in ['interest_circle_diameters_live.json','interest_segment_owners_live.json']:
        payload=json.loads((Path(__file__).parent/'fixtures'/fixture).read_text())
        with patch('ai.visuals.visual_planner.record_svg_stages'), \
                patch('langchain_openai.ChatOpenAI.invoke',side_effect=AssertionError('No extra call')):
            result=validate_visual_candidate(payload)
        assert result['needs_visual'],result
        root=ET.fromstring(result['visual_data']['svg'])
        if fixture=='interest_circle_diameters_live.json':
            for owner in ('half_fraction','quarter_fraction'):
                assert len(root.find(f'.//*[@id="{owner}"]').findall('{*}line'))==4
        else:
            scene=json.loads(root.get('data-scene-layout'))
            dimensions=[l for l in scene['labels'] if l['target_id'] in {'scene-node-2','scene-node-3','scene-node-4'}]
            assert len(dimensions)==3 and all(l['kind']=='point' for l in dimensions)
            assert [l['anchor'][0] for l in dimensions]==[[460,88],[655.5,124],[700,198]]


def test_example_handoff_is_idempotent_for_an_already_embedded_owned_subtree():
    from ai.visuals.scene_contract import bind_example_region
    import pytest
    fragment='<g id="analogy" transform="translate(0 180)"><rect id="unit" x="5" y="8" width="20" height="10"/></g>'
    example={'scope':'teaching_example','svg':fragment}
    canvas='<svg><g id="given"><circle cx="20" cy="30" r="10"/></g>'+fragment.replace('id="analogy"','id="embedded"')+'</svg>'
    first=bind_example_region(canvas,example)
    assert bind_example_region(first,example)==first
    root=ET.fromstring(first)
    assert len(root.findall('.//*[@id="unit"]'))==1
    assert root.find('.//*[@id="embedded"]') is not None
    assert root.find('.//*[@id="analogy"]').get('transform')=='translate(0 180)'
    assert root.find('.//*[@id="given"]/circle').get('r')=='10'
    with pytest.raises(ValueError):
        bind_example_region(first,{'scope':'teaching_example','svg':fragment.replace('width="20"','width="40"')})


def test_fraction_completion_reads_the_authored_frame_and_retains_subject_contours():
    for width,height in [(180,46),(70,70),(135,60)]:
        # A changing arithmetic frame, not an independent descriptor size,
        # owns both the partitions and the read-only contextual contour.
        svg=f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 360">
        <g id="scene" data-scene-object="translate">
          <rect id="frame" x="100" y="100" width="1" height="1" data-math-width="{width}" data-math-height="{height}" fill="#fff"/>
          <g id="cells"/>
          <path id="contour" d="M100 100 Q130 80 160 100" stroke="#f48" stroke-width="8" fill="none"/>
          <text id="label" x="140" y="190" data-label-kind="outside" data-label-owner="frame">3/5</text>
        </g></svg>'''
        descriptor={'kind':'fraction_bars','target_id':'cells','row_target_ids':['cells'],
                    'frame_ids':['frame'],'whole_gap':8,'bars':[{'numerator':3,'denominator':5,'fill':'#4477aa'}]}
        with patch('ai.visuals.visual_planner.record_svg_stages'), \
                patch('langchain_openai.ChatOpenAI.invoke',side_effect=AssertionError('No extra call')):
            result=validate_visual_candidate({'show_visual':True,'svg':svg,'scene_layout':{'version':2},'local_geometry':[descriptor]})
        assert result['needs_visual'],result
        root=ET.fromstring(result['visual_data']['svg'])
        cells=root.find('.//*[@id="cells"]').findall('.//{*}rect')
        assert len(cells)==5
        assert sum(c.get('fill')=='#4477aa' for c in cells)==3
        assert all(float(c.get('width'))==width/5 and float(c.get('height'))==height for c in cells)
        assert ET.tostring(root.find('.//*[@id="contour"]'))==ET.tostring(ET.fromstring(svg).find('.//*[@id="contour"]'))
        assert float(root.find('.//*[@id="frame"]').get('width'))==width


def test_live_nested_ratio_units_are_counted_without_adding_another_tape():
    from copy import deepcopy
    payload=json.loads((Path(__file__).parent/'fixtures/interest_baskets_live.json').read_text())
    with patch('ai.visuals.visual_planner.record_svg_stages'), \
            patch('langchain_openai.ChatOpenAI.invoke',side_effect=AssertionError('No extra call')):
        result=validate_visual_candidate(payload)
        invalid=deepcopy(payload);invalid['local_geometry'][0]['rows'][1]['count']=4
        rejected=validate_visual_candidate(invalid)
    assert result['needs_visual'],result
    source=ET.fromstring(payload['svg']);root=ET.fromstring(result['visual_data']['svg'])
    for group in ('rowA','rowB'):
        old=source.find(f'.//*[@id="{group}"]');new=root.find(f'.//*[@id="{group}"]')
        assert len(new.findall('.//{*}rect'))==len(old.findall('.//{*}rect'))
        for before,after in zip(old.findall('.//{*}rect'),new.findall('.//{*}rect')):
            assert before.attrib==after.attrib
        assert not new.findall('{*}rect')
    assert not rejected['needs_visual']


def test_authored_multiline_heading_retains_one_annotation_owner():
    from ai.visuals.scene_contract import lower_scene
    svg='''<svg><g id="heading"><text x="24" y="30" font-size="22">Title</text>
    <text x="24" y="55" font-size="16">Subtitle</text></g>
    <g id="drawing" data-scene-object="translate"><circle cx="100" cy="150" r="20"/></g></svg>'''
    lowered,scene,_=lower_scene(svg,{'version':2},[])
    assert len(scene['objects'])==2
    assert len(scene['labels'])==1
    assert scene['labels'][0]['target_id']=='heading'
    root=ET.fromstring(lowered)
    assert [n.get('y') for n in root.find('.//*[@id="heading"]').iter() if n.tag.endswith('text')]==['30','55']
    _,explicit,_=lower_scene(svg.replace('id="heading"','id="heading" data-scene-object="fixed"'),{'version':2},[])
    assert len(explicit['objects'])==2 and len(explicit['labels'])==1


def test_live_example_and_original_keep_their_nested_read_frames():
    from ai.hints.tutor_chain import _normalize_tutor_visual_candidate
    payload=json.loads((Path(__file__).parent/'fixtures/interest_cakes_live.json').read_text())
    with patch('ai.visuals.visual_planner.record_svg_stages'), \
            patch('langchain_openai.ChatOpenAI.invoke',side_effect=AssertionError('No extra call')):
        result=validate_visual_candidate(_normalize_tutor_visual_candidate(payload))
    assert result['needs_visual'],result
    root=ET.fromstring(result['visual_data']['svg'])
    for key,n,d in [('current',3,5),('example',1,2)]:
        frame=root.find(f'.//*[@id="{key}_frame_a"]')
        assert (float(frame.get('width')),float(frame.get('height')))==(260,90)
        row=root.find(f'.//*[@id="{key}_row_a"]')
        cells=row.findall('./{*}g/{*}rect')
        assert len(cells)==d
        assert sum(c.get('fill').lower()==payload['local_geometry'][0 if key=='current' else 1]['bars'][0]['fill'].lower() for c in cells)==n
        assert root.find(f'.//*[@id="{key}_cake_a"]/{{*}}path') is not None


def test_fixed_annotation_panel_retains_its_paint_and_separates_text_ownership():
    from ai.visuals.scene_contract import lower_scene
    svg='''<svg><g id="panel" data-label-kind="fixed"><rect id="background" x="50" y="60" width="200" height="40" rx="8" fill="#fff"/>
    <text id="note" x="150" y="85" text-anchor="middle">An explanatory note</text></g></svg>'''
    lowered,scene,_=lower_scene(svg,{'version':2},[])
    root=ET.fromstring(lowered)
    assert root.find('.//*[@id="background"]').attrib==ET.fromstring(svg).find('.//*[@id="background"]').attrib
    assert scene['objects'][0]['target_id']=='panel'
    assert scene['objects'][0]['mobility']=='fixed'
    assert len(scene['labels'])==1 and scene['labels'][0]['target_id']=='note'


def test_canvas_plane_has_root_ownership_without_moving_authored_subjects():
    payload=json.loads((Path(__file__).parent/'fixtures/interest_canvas_scope_live.json').read_text())
    from ai.visuals.scene_contract import lower_scene
    original=ET.fromstring(payload['svg'])
    lowered,scene,_=lower_scene(payload['svg'],{'version':2},[])
    root=ET.fromstring(lowered)
    background=root.find('{*}rect')
    assert background is not None and background.get('width')=='720'
    assert not any(root.find(f'.//*[@id="{o["target_id"]}"]').findall('.//{*}rect[@width="720"]') for o in scene['objects'])
    for name in ['muffinCollection','plateCollection']:
        before=original.find(f'.//*[@id="{name}"]');after=root.find(f'.//*[@id="{name}"]')
        shapes={'rect','ellipse','use','path'}
        assert [n.attrib for n in before.iter() if n.tag.rsplit('}',1)[-1] in shapes]==[n.attrib for n in after.iter() if n.tag.rsplit('}',1)[-1] in shapes]
    assert len(root.findall('.//{*}use'))==12
    assert len(root.findall('.//{*}ellipse'))==6
    # Geometry that merely resembles a canvas is not re-owned through a
    # transform, inherited style, mathematical relationship, or foreground.
    for attrs,prefix,rect_attrs in [('transform="translate(5 0)"','',''),('opacity="0.4"','',''),('', '<text x="10" y="10">Note</text>',''),('', '', 'data-math-width="w"')]:
        svg=f'<svg viewBox="10 20 500 250"><g data-label-kind="fixed" {attrs}>{prefix}<rect x="10" y="20" width="500" height="250" fill="#fff" {rect_attrs}/><text x="30" y="50">Heading</text></g></svg>'
        compiled,_,_=lower_scene(svg,{'version':2},[])
        assert ET.fromstring(compiled).find('{*}rect') is None
    shifted=payload['svg'].replace('0 0 720 360','10 20 720 360').replace('x="0" y="0" width="720"','x="10" y="20" width="720"')
    compiled,_,_=lower_scene(shifted,{'version':2},[])
    assert ET.fromstring(compiled).find('{*}rect').get('x')=='10'


def test_measured_fraction_surface_does_not_expand_over_structural_bands():
    from ai.hints.tutor_chain import _normalize_tutor_visual_candidate
    payload=json.loads((Path(__file__).parent/'fixtures/interest_fraction_surface_live.json').read_text())
    with patch('ai.visuals.visual_planner.record_svg_stages'), \
            patch('langchain_openai.ChatOpenAI.invoke',side_effect=AssertionError('No extra call')):
        result=validate_visual_candidate(_normalize_tutor_visual_candidate(payload))
    assert result['needs_visual'],result
    root=ET.fromstring(result['visual_data']['svg'])
    for prefix,top in [('orig',198),('ex',48)]:
        for name in ('one','two'):
            frame=root.find(f'.//*[@id="{prefix}_frame_{name}"]')
            cells=root.find(f'.//*[@id="{prefix}_row_{name}"]').findall('.//{*}rect')
            assert float(frame.get('height'))==62
            assert all(float(c.get('y'))==top+10 and float(c.get('height'))==52 for c in cells)
            assert any(c.get('fill')=='#FFF1C9' for c in cells)
            assert root.find(f'.//*[@id="{prefix}_cake_{name}"]/{{*}}rect[@height="10"]') is not None

    # The populated mathematical surface needs no redundant outer-frame name.
    for descriptor in payload['local_geometry']:
        descriptor['frame_ids']=['absent-'+str(i) for i in range(len(descriptor['bars']))]
    with patch('ai.visuals.visual_planner.record_svg_stages'):
        missing=validate_visual_candidate(_normalize_tutor_visual_candidate(payload))
        for descriptor in payload['local_geometry']:descriptor['frame_ids']=None
        omitted=validate_visual_candidate(_normalize_tutor_visual_candidate(payload))
    assert missing['needs_visual'] and omitted['needs_visual']
    for candidate in (missing,omitted):
        cells=ET.fromstring(candidate['visual_data']['svg']).find('.//*[@id="orig_row_one"]').findall('.//{*}rect')
        assert all(float(c.get('y'))==208 and float(c.get('height'))==52 for c in cells)


def test_scalar_number_notation_is_consistent_across_svg_shapes():
    root=ET.fromstring(_clean_svg('<svg width="seven hundred twenty" height="360"><rect x="twenty" y="30" width="ninety" height="one hundred thirty"/><circle cx="one hundred" cy="twenty" r="eighteen"/><text x="10" y="thirty">ninety items</text></svg>'))
    assert root.get('width')=='720'
    assert root.find('{*}rect').get('width')=='90'
    assert root.find('{*}rect').get('height')=='130'
    assert root.find('{*}circle').get('r')=='18'
    assert root.find('{*}text').text=='ninety items'


def test_live_equivalent_attributes_preserve_all_fifteen_compound_subjects():
    payload=json.loads((Path(__file__).parent/'fixtures/interest_equivalent_attributes_live.json').read_text())
    with patch('ai.visuals.visual_planner.record_svg_stages'), \
            patch('langchain_openai.ChatOpenAI.invoke', side_effect=AssertionError('No extra call')):
        result=validate_visual_candidate(payload)
    assert result['needs_visual'],result
    root=ET.fromstring(result['visual_data']['svg'])
    for i in range(1,16):
        instance=root.find(f'.//*[@id="c{i}"]')
        assert instance is not None and len(instance.findall('.//{*}path'))==3
    assert root.find('.//*[@id="heading"]/{*}text').get('y')=='30'


def test_equivalent_syntax_never_resolves_conflicting_geometry_or_ownership():
    import pytest
    from ai.visuals.visual_planner import normalize_svg_syntax
    for attrs in ['x="20" x="21"','data-label-owner="a" data-label-owner="b"']:
        with pytest.raises(ET.ParseError):
            ET.fromstring(normalize_svg_syntax('<svg><text '+attrs+'/></svg>'))
    svg='<svg><text x="20" x="20.0" data-label-owner="a" data-label-owner="a">x &gt; y</text></svg>'
    normalized=normalize_svg_syntax(svg)
    assert normalize_svg_syntax(normalized)==normalized
    assert ET.fromstring(normalized).find('text').attrib=={'x':'20','data-label-owner':'a'}


def test_example_binding_uses_the_same_equivalent_coordinate_normalization():
    from ai.visuals.scene_contract import bind_example_region
    result=bind_example_region('<svg><g id="original"/></svg>',{
        'scope':'teaching_example','svg':'<g id="example"><text y="thirty" y="30">example</text></g>'})
    assert ET.fromstring(result).find('.//*[@id="example"]/text').get('y')=='30'


def test_live_repeated_subjects_keep_their_authored_coordinate_expressions():
    payload=json.loads((Path(__file__).parent/'fixtures/interest_transform_arguments_live.json').read_text())
    with patch('ai.visuals.visual_planner.record_svg_stages'), \
            patch('langchain_openai.ChatOpenAI.invoke', side_effect=AssertionError('No extra call')):
        result=validate_visual_candidate(payload)
    assert result['needs_visual'],result
    root=ET.fromstring(result['visual_data']['svg'])
    for i in range(15):
        fish=root.find(f'.//*[@id="fish{i+1}"]')
        assert fish.get('transform')==f'translate({70+52*(i%5)} {88+38*(i//5)})'
        assert len(fish.findall('.//{*}polygon'))==2
    for i in range(5):
        bowl=root.find(f'.//*[@id="bowl{i+1}"]')
        assert bowl.get('transform')==f'translate({75+125*i} 215)'
        assert bowl.find('.//{*}path').get('d')=='M4 8 Q18 30 32 8 L29 25 Q18 34 7 25 Z'


def test_transform_notation_keeps_nested_arithmetic_and_rejects_ambiguous_arguments():
    import pytest
    from ai.visuals.scene_contract import transform_template
    raw='translate((x+2*step) (y+sin(pi/2))) rotate({angle} 0 0)'
    canonical='translate({(x+2*step)} {(y+sin(pi/2))}) rotate({angle} 0 0)'
    assert transform_template(raw)==canonical
    assert transform_template(canonical)==canonical
    for raw in ['translate(x + y)','translate(x y','scale(1 2 3)','translate(x) junk(2)']:
        with pytest.raises(ValueError):transform_template(raw)


def test_live_complete_subject_exposes_only_its_declared_ratio_units():
    payload=json.loads((Path(__file__).parent/'fixtures/interest_containing_ratio_live.json').read_text())
    with patch('ai.visuals.visual_planner.record_svg_stages'):
        result=validate_visual_candidate(payload)
    assert result['needs_visual'],result
    root=ET.fromstring(result['visual_data']['svg']);source=ET.fromstring(payload['svg'])
    for name,count in [('red_tray',2),('blue_tray',3)]:
        node=root.find(f'.//*[@id="{name}"]');original=source.find(f'.//*[@id="{name}"]')
        assert node.find('{*}rect').attrib==original.find('{*}rect').attrib
        assert len(node.findall('{*}circle'))==2
        assert len(node.findall('./{*}g/{*}rect'))==count


def test_live_group_captions_keep_structural_membership_with_missing_names():
    payload=json.loads((Path(__file__).parent/'fixtures/interest_group_captions_live.json').read_text())
    with patch('ai.visuals.visual_planner.record_svg_stages'):
        result=validate_visual_candidate(payload)
    assert result['needs_visual'],result
    root=ET.fromstring(result['visual_data']['svg']);scene=json.loads(root.get('data-scene-layout'))
    labels=[n for n in root.findall('.//{*}text') if ''.join(n.itertext()).startswith('Group ')]
    assert len(labels)==3
    for label in labels:
        relation=next(l for l in scene['labels'] if l['target_id']==label.get('id'))
        assert relation['owner_id']=='group_trays' and relation['kind']=='fixed'
    assert [n.get('x') for n in labels]==['135','360','585']


def test_live_example_fraction_cannot_bypass_value_or_equal_whole_ownership():
    from ai.hints.tutor_chain import _normalize_tutor_visual_candidate
    payload=json.loads((Path(__file__).parent/'fixtures/interest_fraction_example_mismatch_live.json').read_text())
    with patch('ai.visuals.visual_planner.record_svg_stages'), patch('langchain_openai.ChatOpenAI.invoke',side_effect=AssertionError('No extra call')):
        result=validate_visual_candidate(_normalize_tutor_visual_candidate(payload))
        assert not result['needs_visual']
        assert 'no unique mathematical owner' in result['scene_layout_failure']
        payload['example']['local_geometry']=[{'kind':'fraction_bars','target_id':'example_comparison',
            'comparison_id':'example_comparison','row_target_ids':['ex_cells_one','ex_cells_two'],
            'frame_ids':None,'whole_gap':0,'bars':[{'numerator':1,'denominator':2,'fill':'#f6c85f'},
                {'numerator':3,'denominator':4,'fill':'#f6c85f'}]}]
        result=validate_visual_candidate(_normalize_tutor_visual_candidate(payload))
        assert not result['needs_visual']
        assert 'unequal authored whole surfaces' in result['scene_layout_failure']
        payload['example']['local_geometry'][0]['bars'][1]['numerator']=2
        result=validate_visual_candidate(_normalize_tutor_visual_candidate(payload))
        assert not result['needs_visual']
        assert 'fraction label disagrees' in result['scene_layout_failure']


def test_example_uses_same_constructor_and_final_cell_verification_as_original():
    from ai.hints.tutor_chain import _normalize_tutor_visual_candidate
    # Author equal reference wholes but wrong seed paint. The mathematical
    # value owns reconstruction; the actual final cells must corroborate it.
    fragment='<g id="example">'
    bars=[];rows=[]
    for index,(numerator,denominator) in enumerate([(1,2),(3,4)]):
        key=f'row{index}';rows.append(key);y=140+index*90
        bars.append({'numerator':numerator,'denominator':denominator,'fill':'#F6C85F'})
        fragment+=f'<g id="cake{index}" data-scene-object="translate"><g id="{key}">'
        for cell in range(denominator):
            fragment+=f'<rect x="{60+cell*60}" y="{y}" width="60" height="40" data-math-x="60+{cell}*wholeW/{denominator}" data-math-width="wholeW/{denominator}" data-math-height="wholeH" fill="#F4F1DE"/>'
        fragment+=f'</g><rect id="outline{index}" x="60" y="{y}" width="{60*denominator}" height="40" data-math-width="wholeW" data-math-height="wholeH" fill="none" stroke="#333333"/><text x="60" y="{y+65}" data-label-kind="outside" data-label-owner="cake{index}">{numerator}/{denominator}</text></g>'
    fragment+='</g>'
    payload={'show_visual':True,'scene_layout':{'version':2},'local_geometry':[],
        'svg':'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 360" data-math-vars="wholeW=240;wholeH=40"><g id="original" data-scene-object="translate"><circle id="given" cx="500" cy="80" r="25"/></g></svg>',
        'example':{'scope':'teaching_example','text':{'en':'Equal whole fraction comparison'},'svg':fragment,
            'local_geometry':[{'kind':'fraction_bars','target_id':'pair','comparison_id':'pair',
                'row_target_ids':rows,'frame_ids':None,'whole_gap':0,'bars':bars}]}}
    with patch('ai.visuals.visual_planner.record_svg_stages'), patch('langchain_openai.ChatOpenAI.invoke',side_effect=AssertionError('No extra call')):
        result=validate_visual_candidate(_normalize_tutor_visual_candidate(payload))
    assert result['needs_visual'],result
    root=ET.fromstring(result['visual_data']['svg'])
    for key,bar in zip(rows,bars):
        cells=root.find(f'.//*[@id="{key}"]').findall('.//{*}rect')
        assert len(cells)==bar['denominator']
        assert sum(c.get('fill').lower()=='#f6c85f' for c in cells)==bar['numerator']
        assert abs(sum(float(c.get('width')) for c in cells)-240)<.001
    assert root.find('.//*[@id="given"]').get('cx')=='500'
    assert all(float(root.find(f'.//*[@id="outline{i}"]').get('width'))==240 for i in range(2))
    payload['example']['local_geometry'][0]['row_target_ids'][0]='original'
    normalized=_normalize_tutor_visual_candidate(payload)
    assert not normalized['svg'] and 'own fragment' in normalized['reason']


def test_live_fraction_surface_preserves_subject_contours_and_completes_all_scopes():
    from ai.hints.tutor_chain import _normalize_tutor_visual_candidate
    payload=json.loads((Path(__file__).parent/'fixtures/interest_fraction_subject_surface_live.json').read_text())
    normalized=_normalize_tutor_visual_candidate(payload);original=ET.fromstring(normalized['svg'])
    with patch('ai.visuals.visual_planner.record_svg_stages'), patch('langchain_openai.ChatOpenAI.invoke',side_effect=AssertionError('No extra call')):
        result=validate_visual_candidate(normalized)
    assert result['needs_visual'],result
    root=ET.fromstring(result['visual_data']['svg'])
    for name,n,d in [('orig_row_a',3,5),('orig_row_b',2,3),('ex_row_a',1,2),('ex_row_b',1,4)]:
        before=original.find(f'.//*[@id="{name}"]');after=root.find(f'.//*[@id="{name}"]')
        assert after.find('{*}path').attrib==before.find('{*}path').attrib
        assert after.find('{*}circle').attrib==before.find('{*}circle').attrib
        cells=after.findall('.//{*}rect');fill='#4dabf7' if name.startswith('orig') else '#ef476f'
        assert len(cells)==d and sum(c.get('fill').lower()==fill for c in cells)==n
        assert all(c.get('fill').lower() in {fill,'#ffd166'} for c in cells)
        assert abs(sum(float(c.get('width')) for c in cells)-72)<.001


def test_fraction_grid_reconciles_rounding_within_owned_envelope_only():
    svg='''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 360"><g id="whole" data-scene-object="translate"><g id="cells" data-countable-grid="true"><rect x="560" y="70" width="43.333" height="58" fill="#9ed8a5"/><rect x="603.333" y="70" width="43.333" height="58" fill="#9ed8a5"/><rect x="646.666" y="70" width="43.334" height="58" fill="#fff4d6"/></g></g></svg>'''
    payload={'show_visual':True,'svg':svg,'scene_layout':{'version':2},'local_geometry':[
        {'kind':'fraction_grid','target_id':'cells','numerator':2,'denominator':3,'rows':1,'columns':3,
         'fill':'#9ed8a5','empty_fill':'#fff4d6','cell_ids':[]}]}
    with patch('ai.visuals.visual_planner.record_svg_stages'):
        result=validate_visual_candidate(payload)
        invalid=validate_visual_candidate({**payload,'svg':svg.replace('width="43.334"','width="43.8"')})
    assert result['needs_visual'],result
    cells=ET.fromstring(result['visual_data']['svg']).findall('.//{*}rect')
    assert len({c.get('width') for c in cells})==1
    assert abs(sum(float(c.get('width')) for c in cells)-130)<1e-9
    assert sum(c.get('fill')=='#9ed8a5' for c in cells)==2
    assert not invalid['needs_visual']


def test_broken_example_identity_is_rejected_not_treated_as_an_absent_drawing():
    from ai.hints.tutor_chain import _normalize_tutor_visual_candidate
    payload={'show_visual': True, 'svg':'<svg viewBox="0 0 720 360"/>',
             'example':{'scope':'teaching_example',
                        'svg':'<g id="example"><rect id="actual" width="100" height="50"/></g>',
                        'local_geometry':[{'kind':'fraction_bars', 'row_target_ids':['missing']} ]}}
    with patch('ai.visuals.visual_planner.record_svg_stages'), \
            patch('langchain_openai.ChatOpenAI.invoke',side_effect=AssertionError('No extra call')):
        candidate = _normalize_tutor_visual_candidate(payload)
        result = validate_visual_candidate(candidate)
    assert not result['needs_visual']
    assert result['geometry_rejected'] and result['failure_kind']=='handoff'
    assert 'own fragment' in result['reason']


def test_fraction_relation_ownership_is_independent_of_grid_or_bar_representation():
    from copy import deepcopy
    from ai.hints.tutor_chain import _normalize_tutor_visual_candidate
    payload=json.loads((Path(__file__).parent/'fixtures/interest_fraction_grid_live.json').read_text())
    with patch('ai.visuals.visual_planner.record_svg_stages'):
        result=validate_visual_candidate(_normalize_tutor_visual_candidate(payload))
        assert result['needs_visual'],result
        root=ET.fromstring(result['visual_data']['svg'])
        for name,n,d in [('ex_grid_left',1,2),('ex_grid_right',3,4),('orig_grid_left',3,5),('orig_grid_right',2,3)]:
            cells=root.find(f'.//*[@id="{name}"]').findall('.//{*}rect')
            selected='#F7C948' if name.startswith('ex_') else '#63C7B2'
            assert len(cells)==d and sum(c.get('fill').upper()==selected for c in cells)==n
            assert abs(sum(float(c.get('width')) for c in cells)-250)<1e-8
        conflicting=deepcopy(payload)
        conflicting['example']['local_geometry'][1]['numerator']=2
        rejected=validate_visual_candidate(_normalize_tutor_visual_candidate(conflicting))
        assert rejected['geometry_rejected'] and 'disagrees' in rejected['reason']
        missing=deepcopy(payload);missing['example']['local_geometry']=[]
        rejected=validate_visual_candidate(_normalize_tutor_visual_candidate(missing))
        assert rejected['geometry_rejected'] and 'unique mathematical owner' in rejected['reason']
