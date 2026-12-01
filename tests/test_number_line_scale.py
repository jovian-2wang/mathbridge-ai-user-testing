import math
import unittest
from xml.etree import ElementTree as ET

from ai.visuals.number_line_scale import complete_number_line_scales

NS = {'s':'http://www.w3.org/2000/svg'}


def drawing(values, vertical=False):
    def point(x,y): return (y,x) if vertical else (x,y)
    def line(x1,y1,x2,y2,ident=''):
        x1,y1=point(x1,y1);x2,y2=point(x2,y2)
        return f'<line id="{ident}" x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}"/>'
    items=[line(10,100,390,100,'axis')]
    for i,v in enumerate(values):
        x=40+320*i/(len(values)-1)
        items.append(line(x,90,x,110,f't{i}'))
        a,b=point(x,130)
        items.append(f'<text x="{a}" y="{b}" text-anchor="middle">{v}</text>')
    return '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 400 400">'+''.join(items)+'</svg>'


class NumberLineScaleTests(unittest.TestCase):
    def values(self,svg,dim='x'):
        return {float(n.text.replace('−','-')):float(n.get(dim)) for n in ET.fromstring(svg).findall('s:text',NS)}

    def test_missing_interior_values_and_metric_distances(self):
        for vals in ([-4,-3,-2,0,1,2,3],[-7,-6,-4,-3],[-2,-1,1,2],[-1.5,-1,0,.5], [2,4,8,10]):
            with self.subTest(values=vals):
                result,records=complete_number_line_scales(drawing(vals))
                self.assertTrue(records)
                positions=self.values(result)
                pairs=sorted(positions.items())
                scales=[(b[1]-a[1])/(b[0]-a[0]) for a,b in zip(pairs,pairs[1:])]
                self.assertTrue(all(math.isclose(s,scales[0],abs_tol=1e-7) for s in scales))
                expected_step=min(b-a for a,b in zip(vals,vals[1:]))
                self.assertEqual(len(pairs),round((vals[-1]-vals[0])/expected_step)+1)
                self.assertEqual(complete_number_line_scales(result),(result,[]))

    def test_vertical_and_decreasing_axes(self):
        for vals in ([-4,-3,-2,0,1], [4,3,2,0,-1]):
            result,_=complete_number_line_scales(drawing(vals,vertical=True))
            p=self.values(result,'y');missing=-1 if vals[0]<0 else 1
            self.assertIn(missing,p)
            self.assertAlmostEqual(abs(p[4 if vals[0]>0 else -4]-p[0])/abs(p[1 if vals[0]<0 else -1]-p[0]),4)

    def test_correct_sparse_scale_and_non_axis_are_unchanged(self):
        for svg in (drawing([-6,-4,-2,0,2]),drawing([0,.25,.5,.75,1]),'<svg><text x="0" y="0">−1</text></svg>'):
            self.assertEqual(complete_number_line_scales(svg),(svg,[]))

    def test_points_curves_and_arrowheads_share_the_scale(self):
        svg=drawing([-4,-3,-2,0,1,2,3])
        # The authored zero is at 200 before reconstruction.
        svg=svg.replace('</svg>','<circle id="p" cx="200" cy="100" r="6"/>'
                        '<path id="jump" d="M 40 70 C 80 40 160 40 200 70"/>'
                        '<polygon id="head" points="200,70 190,65 190,75"/></svg>')
        out,_=complete_number_line_scales(svg);root=ET.fromstring(out);p=self.values(out)
        self.assertAlmostEqual(float(root.find("s:circle",NS).get('cx')),p[0])
        end=float(root.find('s:path',NS).get('d').split()[-2])
        tip=float(root.find('s:polygon',NS).get('points').split(',')[0])
        self.assertAlmostEqual(end,p[0]);self.assertAlmostEqual(tip,p[0])

    def test_coordinate_plane_not_reinterpreted_as_number_line(self):
        svg=drawing([-4,-3,-2,0,1,2,3]).replace('</svg>','<line x1="200" y1="0" x2="200" y2="350"/></svg>')
        self.assertEqual(complete_number_line_scales(svg),(svg,[]))

    def test_duplicate_labels_and_transforms_are_not_guessed(self):
        svg=drawing([-4,-3,-2,0,1,2,3]).replace('<svg ','<svg transform="scale(2)" ')
        self.assertEqual(complete_number_line_scales(svg),(svg,[]))

    def test_unlabelled_answer_tick_is_not_filled(self):
        svg=drawing([-4,-3,-2,0,1,2,3])
        svg=svg.replace('</svg>','<line x1="173.333333" y1="90" x2="173.333333" y2="110"/></svg>')
        self.assertEqual(complete_number_line_scales(svg),(svg,[]))


if __name__=='__main__':unittest.main()
