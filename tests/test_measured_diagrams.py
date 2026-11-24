import unittest
from xml.etree import ElementTree as ET
from fractions import Fraction
from unittest.mock import patch

from ai.visuals.visual_planner import validate_visual_candidate
from ai.visuals.measured_diagrams import NS


class MeasuredDiagrams(unittest.TestCase):
    svg = '<svg xmlns="http://www.w3.org/2000/svg" width="720" height="360" viewBox="0 0 720 360"><text x="25" y="24">Measurements</text><g id="math"></g></svg>'

    def render(self, kind, tokens, problem, *, bounds=(), vertical=False, guides=False, previous=None):
        values = [{"value": token, "label": token, "fill": color} for token, color in
                  zip(tokens, ["teal", "orange", "blue", "purple"])]
        spec = dict(kind=kind, target_id="math", inputs=values, guides=guides,
                    box={"x":30,"y":40,"width":650,"height":270},
                    orientation="vertical" if vertical else "horizontal")
        if bounds:
            spec.update(minimum=bounds[0], maximum=bounds[1], x_label="Time", y_label="Distance")
        with patch('ai.visuals.visual_planner.record_svg_stages'):
            return validate_visual_candidate({"show_visual":True, "svg":self.svg, "local_geometry":[spec]},
                                             problem_text=problem, previous_measurement=previous)

    def group(self, result):
        self.assertTrue(result.get("needs_visual"), result)
        return ET.fromstring(result["visual_data"]["svg"]).find(NS+"g")

    def test_shared_units_and_wholes_across_orientations(self):
        for vertical in [False, True]:
            axis="height" if vertical else "width"
            for guides in [False,True]:
                group=self.group(self.render("ratio_units", ["5","11"], "5 to 11", vertical=vertical,guides=guides))
                rows=[g.findall(NS+"rect") for g in group]
                self.assertEqual([len(r) for r in rows],[5,11])
                self.assertEqual(len({r.get(axis) for row in rows for r in row}),1)
                group=self.group(self.render("fraction_addends",["3/8","5/12"],"3/8 plus 5/12",vertical=vertical,guides=guides))
                rows=[g.findall(NS+"rect") for g in group]
                lengths=[sum(float(r.get(axis)) for r in row) for row in rows]
                self.assertAlmostEqual(*lengths,places=4)
                self.assertEqual([Fraction(sum(r.get("fill")!="#FFFFFF" for r in row),len(row)) for row in rows],
                                 [Fraction(3,8),Fraction(5,12)])

    def test_points_lie_on_requested_axis(self):
        for vertical in [True,False]:
            group=self.group(self.render("axis_marks",["-3/4","2/5"],"Place -3/4 and 2/5 from -1 to 2.",
                                         bounds=("-1","2"),vertical=vertical,guides=True))
            axis=group.find(NS+"line")
            dim="y" if vertical else "x"
            p0,p1=[float(axis.get(dim+i)) for i in ("1","2")]
            positions=[(float(p.get("c"+dim))-p0)/(p1-p0) for p in group.findall(NS+"circle")]
            self.assertAlmostEqual(positions[0],float(Fraction(1,12)))
            self.assertAlmostEqual(positions[1],float(Fraction(7,15)))

    def test_rate_covers_negative_domain_and_matches_axes(self):
        g=self.group(self.render("rate_segment",["-2.5"],"rate -2.5 from -3 to 2",bounds=("-3","2"),guides=True))
        l=g.find(".//*[@data-measure='rate-segment']")
        x0,y0,x1,y1=[float(l.get(k)) for k in ("x1","y1","x2","y2")]
        self.assertLess(x0,x1)
        self.assertLess(y0,y1)
        numbers={t.text for t in g.findall(NS+"text")}
        self.assertTrue({"-3","2","15/2","-5"}<=numbers)

    def test_rejects_missing_givens_and_cross_turn_drift(self):
        r=self.render("axis_marks",["1/5"],"Place 1/5 and 7/8 from 0 to 1.",bounds=("0","1"))
        self.assertTrue(r["measurement_rejected"])
        r=self.render("ratio_units",["2","9"],"2 red and 7 blue")
        self.assertTrue(r["measurement_rejected"])
        first=self.render("ratio_units",["2","7"],"2 red and 7 blue")
        r=self.render("ratio_units",["7","2"],"2 red and 7 blue",previous=first["measurement"])
        self.assertTrue(r["measurement_rejected"])
