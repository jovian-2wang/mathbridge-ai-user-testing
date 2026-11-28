import unittest
from unittest.mock import patch
from xml.etree import ElementTree as ET
from ai.visuals.tutor_visual_review import review_tutor_visual_candidate
from ai.visuals.tutor_visual_review import presentation_issues
from ai.visuals.visual_color_palette import colorize_svg_if_monochrome


class TutorVisualReviewTests(unittest.TestCase):
    def test_valid_diagram_does_not_call_repair_model(self):
        raw={'show_visual':True,'svg':'<svg viewBox="0 0 720 480"><polygon points="100,100 200,100 150,200"/></svg>'}
        with patch('ai.visuals.tutor_visual_review._repair') as repair, patch('ai.visuals.visual_planner.record_svg_stages'):
            result=review_tutor_visual_candidate(raw)
        self.assertTrue(result['needs_visual']);repair.assert_not_called()

    def test_incorrect_equal_angles_are_repaired_once_and_revalidated(self):
        raw={'show_visual':True,'svg':'<svg viewBox="0 0 720 480"><g id="t"/></svg>',
             'local_geometry':[{'kind':'triangle_marks','target_id':'t','construction':'from_vertices',
                'vertices':[{'x':360,'y':78},{'x':100,'y':290},{'x':620,'y':290}],
                'angle_marks':[{'vertex':i,'count':1,'radius':20} for i in range(3)]}]}
        repaired={**raw,'local_geometry':[{**raw['local_geometry'][0],'angle_marks':[]}]}
        with patch.dict('os.environ',{'OPENAI_API_KEY':'test'}), patch('ai.visuals.tutor_visual_review._repair',return_value=repaired) as repair, patch('ai.visuals.visual_planner.record_svg_stages'):
            result=review_tutor_visual_candidate(raw,problem_text='Name the three angles.')
        self.assertTrue(result['needs_visual']);self.assertEqual(repair.call_count,1)
        self.assertEqual(result['local_repair_actions'],['triangle_marks'])

    def test_invalid_repair_is_never_published(self):
        raw={'show_visual':True,'svg':'not svg'}
        with patch.dict('os.environ',{'OPENAI_API_KEY':'test'}), patch('ai.visuals.tutor_visual_review._repair',return_value=raw) as repair, patch('ai.visuals.visual_planner.record_svg_stages'):
            result=review_tutor_visual_candidate(raw)
        self.assertFalse(result['needs_visual']);self.assertEqual(repair.call_count,1)

    def test_font_estimates_are_deferred_to_measured_layout_without_a_model_call(self):
        raw={'show_visual':True,'svg':'<svg viewBox="0 0 720 480"><text x="710" y="200" font-size="20">Side length</text></svg>'}
        with patch.dict('os.environ',{'OPENAI_API_KEY':'test'}), patch('ai.visuals.tutor_visual_review._repair',side_effect=TimeoutError), patch('ai.visuals.visual_planner.record_svg_stages'):
            result=review_tutor_visual_candidate(raw)
        self.assertTrue(result['needs_visual']);self.assertTrue(result['visual_review']['browser_layout_checks'])
        self.assertEqual(result['visual_review']['repair_attempts'],0)
        self.assertEqual(result['visual_review']['remaining_issues'],[])

    def test_direct_triangle_arcs_cannot_bypass_geometry_review(self):
        raw={'show_visual':True,'svg':'<svg viewBox="0 0 720 480"><polygon points="100,100 200,100 150,200"/><path d="M100 110 A20 20 0 0 1 120 120"/></svg>'}
        fixed={'show_visual':True,'svg':'<svg viewBox="0 0 720 480"><polygon points="100,100 200,100 150,200"/></svg>'}
        with patch.dict('os.environ',{'OPENAI_API_KEY':'test'}), patch('ai.visuals.tutor_visual_review._repair',return_value=fixed) as repair, patch('ai.visuals.visual_planner.record_svg_stages'):
            result=review_tutor_visual_candidate(raw)
        self.assertTrue(result['needs_visual']);self.assertEqual(repair.call_count,1)
        with patch.dict('os.environ',{'OPENAI_API_KEY':'test'}), patch('ai.visuals.tutor_visual_review._repair',return_value=raw), patch('ai.visuals.visual_planner.record_svg_stages'):
            result=review_tutor_visual_candidate(raw)
        self.assertFalse(result['needs_visual'])

    def test_percentage_canvas_background_is_never_recolored(self):
        svg='<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 640 260"><rect width="100%" height="100%" fill="white"/><line x1="100" y1="100" x2="200" y2="200" stroke="black"/></svg>'
        root=ET.fromstring(colorize_svg_if_monochrome(svg))
        self.assertEqual(root[0].get('fill'),'white')
        self.assertNotEqual(root[1].get('stroke'),'black')


if __name__=='__main__':unittest.main()
