"""The live pipeline verifies authored measurements; it does not select templates."""
import pytest
from unittest.mock import patch
from ai.visuals.visual_planner import validate_visual_candidate

@pytest.mark.parametrize('kind', ['axis_marks','ratio_units','fraction_addends','rate_segment'])
def test_legacy_empty_measurement_owner_does_not_construct_a_replacement_scene(kind):
    spec=dict(kind=kind,target_id='math',inputs=[dict(value='2',label='2',fill='teal')],
              minimum='0',maximum='5',box=dict(x=20,y=20,width=400,height=200),
              orientation='horizontal',guides=False)
    svg='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 500 300"><g id="math"/></svg>'
    with patch('ai.visuals.visual_planner.record_svg_stages'), patch('langchain_openai.ChatOpenAI.invoke',side_effect=AssertionError('extra model call')):
        result=validate_visual_candidate(dict(show_visual=True,svg=svg,local_geometry=[spec]),problem_text='Place 2 from 0 to 5')
    assert not result['needs_visual']
    assert result['measurement_rejected']
