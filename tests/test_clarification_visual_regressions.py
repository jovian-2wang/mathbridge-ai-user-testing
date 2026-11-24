import copy
import json
from pathlib import Path
from unittest.mock import patch
from xml.etree import ElementTree as ET

import pytest
from ai.visuals.measured_diagrams import LITERAL, _same_measurement
from ai.visuals.visual_planner import validate_visual_candidate

CASES = json.loads((Path(__file__).parent/'fixtures/clarification_visual_regressions.json').read_text())
NS = '{http://www.w3.org/2000/svg}'


def render(case):
    with patch('ai.visuals.visual_planner.record_svg_stages'), \
         patch('langchain_openai.ChatOpenAI.invoke', side_effect=AssertionError('Unexpected model call')):
        return validate_visual_candidate(case['payload'], **case['kwargs'])


def test_saved_empty_ratio_group_completes_shared_units_without_changing_paint():
    result=render(CASES[0]);assert result['needs_visual'], result
    root=ET.fromstring(result['visual_data']['svg']);cells=root.findall('.//'+NS+'rect')
    assert len(cells)==8
    assert [n.get('fill') for n in cells]==['#60a5fa']*3+['#f59e0b']*5
    assert {float(n.get('width')) for n in cells}=={42}
    assert {float(n.get('height')) for n in cells}=={48}


@pytest.mark.parametrize('counts,widths', [([2,7],[37,29]),([5,9],[23,41])])
def test_separate_empty_comparison_groups_keep_one_shared_unit(counts,widths):
    case=copy.deepcopy(CASES[0]);spec=case['payload']['local_geometry'][0]
    case['payload']['svg']='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 360"><g id="a"/><g id="b"/></svg>'
    case['payload']['local_geometry']=[dict(spec,target_id=ident,y=60+100*i,unit_width=widths[i],rows=[dict(count=counts[i],fill=spec['rows'][i]['fill'])]) for i,ident in enumerate(('a','b'))]
    result=render(case);assert result['needs_visual'],result
    cells=ET.fromstring(result['visual_data']['svg']).findall('.//'+NS+'rect')
    assert len(cells)==sum(counts)
    assert {float(n.get('width')) for n in cells}=={min(widths)}


def test_uncompleted_owned_group_is_never_a_successful_title_only_diagram():
    case=copy.deepcopy(CASES[0]);case['payload']['local_geometry'][0]['rows'][0]['count']=0
    result=render(case)
    assert result['needs_visual'] is False
    assert result['geometry_rejected'] and result['failure_kind']=='handoff'


@pytest.mark.parametrize('text,expected', [
    ('请在同一条从0到1的数轴上标出2/7和4/5。',['0','1','2/7','4/5']),
    ('范围−3.5到8，点为1 / 7。',['−3.5','8','1 / 7']),
    ('Compare 13/17 and 5/6 from 0 to 1.',['13/17','5/6','0','1']),
    ('x12 var3 abc4 12/3/4',[]),
])
def test_numeric_tokens_work_in_chinese_without_extracting_identifier_digits(text,expected):
    assert [m.group() for m in LITERAL.finditer(text)]==expected


def test_saved_chinese_axis_places_points_using_the_actual_shared_scale():
    result=render(CASES[1]);assert result['needs_visual'],result
    group=ET.fromstring(result['visual_data']['svg']).find(NS+'g')
    axis=group.find(NS+'line');left=float(axis.get('x1'));length=float(axis.get('x2'))-left
    values=[0,2/7,4/5,1]
    assert [(float(n.get('cx'))-left)/length for n in group.findall(NS+'circle')]==pytest.approx(values)
    labels={n.text:n for n in group.findall(NS+'text')}
    assert float(labels['0'].get('x'))==pytest.approx(left)
    assert float(labels['1'].get('x'))==pytest.approx(left+length)


def test_saved_line_owner_preserves_existing_axis_style_and_all_elements():
    case=CASES[2];result=render(case);assert result['needs_visual'],result
    before=ET.fromstring(case['payload']['svg']);after=ET.fromstring(result['visual_data']['svg'])
    assert len(list(before.iter()))==len(list(after.iter()))
    for a,b in zip(before.iter(),after.iter()):
        assert a.tag==b.tag and a.text==b.text
        for key in ('fill','stroke','stroke-width','stroke-dasharray','font-size','font-family','x','y','x1','y1','x2','y2','cx','cy','r'):
            if a.get(key) is not None:
                if key in ('x','y','x1','y1','x2','y2','cx','cy','r'):assert float(a.get(key))==pytest.approx(float(b.get(key)))
                else:assert a.get(key)==b.get(key)


def test_authored_axis_labels_can_extend_beyond_metadata_box_inside_canvas():
    case=copy.deepcopy(CASES[2])
    case['payload']['local_geometry'][0]['box']={'x':70,'y':160,'width':600,'height':50}
    result=render(case)
    assert result['needs_visual'],result


def test_existing_axis_is_verified_instead_of_silently_accepting_wrong_points():
    case=copy.deepcopy(CASES[2])
    case['payload']['svg']=case['payload']['svg'].replace('data-math-cx="x27" cx="250"','cx="300"')
    result=render(case)
    assert not result['needs_visual'] and result['failure_kind']=='handoff'


def test_redraw_point_order_and_explicit_endpoint_inclusion_do_not_change_the_problem():
    original=['axis_marks',['0','1','2/7','4/5'],'0','1']
    assert _same_measurement(original,['axis_marks',['4/5','2/7'],'0','1'])
    assert not _same_measurement(original,['axis_marks',['2/7','3/5'],'0','1'])
    assert not _same_measurement(original,['axis_marks',['2/7','4/5'],'0','2'])
    case=copy.deepcopy(CASES[2]);case['kwargs']['previous_measurement']=original
    assert render(case)['needs_visual']
