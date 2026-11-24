import unittest

from ai.visuals.visual_planner import FREE_LLM_VISUAL_QUALITY_CONTRACT
from ai.visuals.visual_quality_gate_v1_1 import evaluate_visual_quality


class CanvasBackgroundQualityTests(unittest.TestCase):
    def check_svg(self, content, viewbox="0 0 720 360"):
        return evaluate_visual_quality(
            svg=f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{viewbox}">{content}</svg>',
            contract=FREE_LLM_VISUAL_QUALITY_CONTRACT,
        )

    def test_canvas_title_is_not_a_shape_label(self):
        result = self.check_svg('''
            <rect x="0" y="0" width="720" height="360" fill="#f8fafc"/>
            <text x="360" y="60" text-anchor="middle" font-size="25">Compare the side lengths</text>
            <rect x="100" y="138" width="150" height="52" fill="#93c5fd"/>
            <text x="175" y="171" text-anchor="middle" font-size="19">3 in.</text>
        ''')
        self.assertTrue(result.passed, result.violations)

    def test_background_does_not_mask_long_label_in_smaller_shape(self):
        result = self.check_svg('''
            <rect width="720" height="360" fill="#f8fafc"/>
            <rect x="70" y="100" width="580" height="110" fill="#93c5fd"/>
            <text x="360" y="160" text-anchor="middle" font-size="18">Compare the side lengths</text>
        ''')
        self.assertTrue(any(v.startswith('text_inside_shape_too_long:') for v in result.violations))

    def test_offset_canvas_background_uses_viewbox_origin(self):
        result = self.check_svg('''
            <rect x="10" y="20" width="720" height="360" fill="#f8fafc"/>
            <text x="370" y="80" text-anchor="middle" font-size="25">Compare the side lengths</text>
        ''', viewbox="10 20 720 360")
        self.assertTrue(result.passed, result.violations)

    def test_canvas_background_does_not_bypass_bounds_checks(self):
        result = self.check_svg('''
            <rect width="720" height="360" fill="#f8fafc"/>
            <text x="700" y="60" font-size="25">Compare the side lengths</text>
        ''')
        self.assertFalse(result.passed)
        self.assertTrue(any(v.startswith('text_out_of_bounds:') for v in result.violations))


if __name__ == '__main__':
    unittest.main()
