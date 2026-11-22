"""Source-checked scoring content; runtime reads the resulting database contracts.

References: G6_R029 student printed pp.98-151; G6_R038 teacher PDF pages
listed per activity. Rubrics are authored paraphrases, not answer-page images.
"""
from fractions import Fraction


def prose(part, criteria, kind='explanation'):
    return {'action_id':part,'kind':kind,'label':part,'required':True,
            'rubric':{f'c{i+1}':v for i,v in enumerate(criteria)}}


def quantity(part, value, labels, units=(), forbidden=()):
    aliases=[f'part {part}',f'question {part}',f'第{part}题',*labels]
    return {'action_id':part,'kind':'quantity','label':labels[0],
            'required':True,'value':str(Fraction(str(value))),
            'labels':aliases,'anchors':aliases,'units':list(units),
            'forbidden_units':list(forbidden),'allow_equivalent':True}


def review(part, text, kind='explanation'):
    return prose(part,text.split(' | '),kind)


DEG=['degrees','degree','deg','°','度']
SQ=['square units','unit^2','units squared','平方单位']
CU=['cubic feet','cubic foot','ft^3','ft³','立方英尺']
CI=['cubic inches','cubic inch','in^3','in³','立方英寸']
SF=['square feet','square foot','ft^2','ft²','平方英尺']
SI=['square inches','square inch','in^2','in²','平方英寸']
LENGTH=['units','unit','单位']


CONTENT={
'L1.GS':([198],[
 review('1','Classifies equal angles as sometimes true | Gives a valid equiangular example, with all angles 60 degrees | Gives a valid counterexample with unequal angles; all three positive angles must sum to 180','classification'),
 review('2','Classifies three angles as always true | Explains that a triangle is a polygon with three sides and therefore three vertices/interior angles','classification'),
 review('3','Classifies at least two equal sides as sometimes true | Gives an isosceles or equilateral example and a valid scalene counterexample | If numerical side lengths are offered, they satisfy all strict triangle inequalities','classification'),
 review('4','Classifies having a 90-degree angle as sometimes true | Provides a right triangle example and a non-right counterexample | Any numerical angle examples have positive angles summing to 180','classification'),
]),
'L1.A1_1':([199,200,201],[
 review('1','Records three actual measured lengths with centimeters | Correctly reports whether the chosen lengths form a nondegenerate triangle | Checks the shortest two sum strictly exceeds the longest, rather than inventing the student measurements'),
 review('2','Records a different measured triple and consistent construction outcome | Compares the two attempts; equality is a straight degenerate case, not a triangle'),
 review('3','Explains that two fixed positive sides allow many included angles/triangles | Rejects the claim that every triple makes a triangle, with a valid counterexample'),
 review('4','States the strict triangle inequality for all sides or equivalently shortest two versus longest | Distinguishes equality from greater than'),
]),
'L1.A1_2':([202,203],[
 review('1','Reports one unique triangle for set a,b,c | Preserves the three supplied lengths and treats rotations/reflections as congruent copies','classification'),
 review('2','Reports no triangle for set d,e,f | Explains that the two shorter segments do not together exceed the longest; does not invent centimeter lengths','classification'),
 review('3','Distinguishes position/orientation from size and shape | Explains corresponding sides/angles are unchanged by rotations and reflections'),
 review('4','Explains SSS determines a unique triangle up to congruence when strict inequalities hold | Otherwise no nondegenerate triangle is possible'),
]),
'L1.A1_3':([204,205],[
 review('1','Uses noncollinear A,B,C and explains AB is shorter than AC+CB | Repeats the comparison with another noncollinear C; a mere claim of a drawing is not evidence'),
 review('2','States each side is strictly less than the sum of the other two | Connects the inequality to a nondegenerate triangle'),
 review('3a','Concludes no triangle for 2,5.1,2.4 cm | Shows 2+2.4=4.4, which is less than 5.1','classification'),
 review('3b','Concludes no triangle for 9.2,7,1.9 cm | Shows 7+1.9=8.9, which is less than 9.2','classification'),
 review('4','Explains equality places the segments on a straight line | Concludes that a degenerate straight configuration is not a triangle'),
]),
'L1.TTT':([206],[
 review('1','One unique triangle | Justifies 3+2.9=5.9>5','classification'),
 review('2','Many triangles from only two side lengths | Explains a varying included angle or a range of possible third sides','classification'),
 review('3','No triangle | Justifies 5+10=15<21','classification'),
 review('4','One unique triangle | Justifies 8+9=17>11','classification'),
 review('5','No nondegenerate triangle | Justifies 6.3+7.5=13.8, equality rather than strict greater than','classification'),
]),
'L1.ASSIGNMENT':([207,208],[
 review('write','Explains the strict Triangle Inequality Theorem in the student own words'),
 review('1a','Many triangles: two fixed side lengths leave freedom in the third side or included angle','classification'),
 review('1b','No triangle: 4+5.1=9.1<12.5','classification'),
 review('1c','One unique triangle: 7.4+8.1=15.5>9.8','classification'),
 review('1d','One unique triangle: 7+12=19>14','classification'),
 review('1e','No triangle: 11+8.2=19.2<20.2','classification'),
 review('2','Supplies one valid triple and one invalid triple | Explains the strict inequality for each; no fixed numerical example is mandatory'),
 review('prepare','Describes or sketches acute, right, obtuse and straight angles | Uses ranges 0<acute<90, right=90, 90<obtuse<180, straight=180 degrees'),
]),
'L2.GS':([216],[
 review('1','Describes a genuine triangle with its three interior angles identified; names/measurements must refer to the student own drawing'),
 review('2','Describes placing the three torn angle vertices together without overlaps/gaps | Connects the combined angle to a straight angle'),
 review('3','Conjectures the three interior angles sum to 180 degrees | Uses the rearranged corners as evidence rather than only naming the theorem'),
 review('4','Tests a differently shaped triangle | Explains why the observation supports the same angle-sum conjecture'),
]),
'L2.A2_1':([217,218,219],[
 quantity('1_circuit1',90,['circuit 1 missing angle','circuit1 angle'],DEG),
 quantity('1_circuit2',112,['circuit 2 missing angle','circuit2 angle'],DEG),
 quantity('1_circuit3',60,['circuit 3 missing angle','circuit3 angle'],DEG),
 review('1_classify','Circuit 1 is right, circuit 2 obtuse, circuit 3 acute | Uses their angle measures to justify each class','classification'),
 review('2','Orders circuit angles as 40<50<90, 25<43<112 and 50<60<70 | Orders opposite sides consistently from smallest to largest angle | Does not require measured side lengths that were omitted from the digital prompt'),
 quantity('3_angle',62,['Harper third angle','57 and 61 third angle'],DEG),
 review('3_sides','For Harper triangle the longest side is opposite 62 degrees and the shortest opposite 57 degrees | Connects angle order to side order','classification'),
 review('4','Supplies a consistent labeled triangle with positive angles summing to 180 | Correctly orders its opposite sides; equal angles permit equal sides'),
]),
'L2.TTT':([220],[
 review('1','Identifies eight unknowns in the given diagram by position/adjacency | For reference let A=top-left, B=top-right, C=bottom, D=left-middle, E=right-middle and F=intersection of AC with DE. Segments a=AE,b=EC,c=EB,d=AB | Reference angles in degrees: CAD=21,AFD=45,AFE=135,EFC=45,AEB=127,DEC=99,CEB=99,ACE=36. The angle AED=35 is GIVEN, not one of the eight unknowns | Correctly binds each result to its location using triangle sums, vertical angles or straight angles; equivalent student labels are accepted | An unlocated list alone is insufficient'),
 review('2','Orders side lengths b<c<a<d | Justifies comparisons through opposite angles in the relevant triangles','classification'),
]),
'L2.ASSIGNMENT':([221,222,223,224],[
 review('write','States the interior-angle sum is 180 degrees | Explains that the larger side is opposite the larger angle within the same triangle'),
 quantity('1',65,['triangle ABC third angle','ABC missing angle'],DEG),
 quantity('2',34,['triangle PQR third angle','PQR missing angle'],DEG),
 quantity('3',58,['right triangle remaining angle','32 degree remaining angle'],DEG),
 review('4','Longest side is opposite 118 degrees and shortest opposite 28 degrees | Does not confuse a side with the angle itself','classification'),
 review('prepare','Describes a rectangle partitioned into smaller rectangles with consistent labels | Gives three algebraically equivalent area expressions, such as product of totals, a sum of partial products, and a factored form | Explains why rearranging or distributing does not change total area'),
]),
'L3.GS':([240],[
 review('1','Names the four figures rectangle, right triangle, parallelogram, trapezoid | Gives correct attributes; the curriculum trapezoid has exactly one parallel opposite-side pair','classification'),
 review('2','Justifies area 20 for all four figures | Rectangle: 5 by 4 unit squares; triangle: half a 10 by 4 rectangle | Parallelogram can be decomposed as 15+5 and trapezoid as 16+4; equivalent valid decompositions are accepted'),
 review('3','Explains equal area measures covered square units rather than shape or perimeter | Connects decomposition/rearrangement to conservation of area'),
]),
'L3.A3_1':([241,242],[
 review('1','Describes cutting a triangular piece and moving it to form a rectangle | Preserves all pieces without gaps/overlap or added/lost area'),
 review('2','Identifies the selected base and perpendicular height in both figures | Does not automatically use the slanted side as height'),
 review('3','Explains the transformed rectangle retains the parallelogram base and height | Concludes their areas agree'),
 review('4','States A=b*h and identifies b and perpendicular h | Justifies the formula by area-preserving rearrangement'),
]),
'L3.A3_2':([243,244],[
 review('1','Describes using two congruent copies of each of the three supplied triangles | Correctly composes them into a parallelogram for each case'),
 review('2','Identifies corresponding base and perpendicular height on triangle and parallelogram | Explains the paired figures retain those dimensions'),
 review('3','Explains one triangle occupies half the parallelogram formed by its two congruent copies'),
 review('4','States A=(b*h)/2 and defines variables | Justifies the factor one-half through the congruent-copy construction'),
]),
'L3.A3_3':([245,246,247],[
 quantity('1_area',54,['grid trapezoid area','trapezoid area'],SQ),
 review('1','Describes all three requested valid area-preserving methods: two triangles; two triangles and a rectangle; rearranging a triangular piece | Uses bases 6 and 12 and height 6 from the grid | Sofia:18+36; Diego:36+9+9; Daniel:9*6, or valid equivalent reasoning | A numeric total without a valid decomposition is insufficient'),
 review('2','Composes two congruent trapezoids into a parallelogram | Shows combined base b1+b2 and unchanged perpendicular height h'),
 review('3','States A=((b1+b2)*h)/2 | Explains why the parallelogram area is twice the original trapezoid area and defines both bases and h'),
]),
'L3.A3_4':([248,249,250],[
 quantity('1',54,['first parallelogram area','parallelogram base 9 area'],SQ),
 review('1_dimensions','Uses base 9 and perpendicular height 6 | Explains the slanted length 7 is unnecessary'),
 quantity('2',84,['given right triangle area','triangle legs 7 and 24 area'],SQ),
 review('3','Provides student-measured bases and perpendicular heights to nearest half inch for both a drawn trapezoid and triangle | Uses appropriate formulas and square inches | Values depend on the student drawings; do not replace them with the book original 2 and 1 square inches'),
 quantity('4',9,['parallelogram missing base','base for area 63'],LENGTH),
 quantity('5',12,['triangle missing height','height for area 24'],LENGTH),
 quantity('6',16,['dance floor length','dance floor long side'],['feet','foot','ft','英尺']),
 quantity('7_stamp','18/25',['stamp area'],SI),
 quantity('7_sign','33/10',['yield sign area','sign area'],SF),
 quantity('8',9,['garden other leg','garden missing leg'],['yards','yard','yd','码']),
 review('equations','Shows a correct area equation or equivalent rearrangement for each fixed numeric subpart | Matches area units to squared length units; triangle computations include the factor one-half'),
]),
'L3.TTT':([251],[
 review('1','Describes a parallelogram, triangle and trapezoid with selected bases and corresponding perpendicular heights | Does not equate arbitrary slanted edges to heights'),
 review('2','Gives A=bh, A=bh/2 and A=(b1+b2)h/2 respectively | Defines every variable including both parallel bases'),
 review('3','Concludes triangles RGM and PGM have equal areas | Uses common base GM and equal perpendicular heights; no computation is required','classification'),
]),
'L3.ASSIGNMENT':([255,256,257],[
 review('write','Defines parallelogram height as perpendicular distance between base and opposite side | Defines triangle height as perpendicular distance from opposite vertex to base line'),
 review('1','Supplies consistent student-drawn parallelogram base and perpendicular height | Calculates their product in square units; no fixed book-grid answer is required'),
 quantity('2',448,['given parallelogram area','14 yard parallelogram area'],['square yards','yd^2','yd²','平方码']),
 review('3','Supplies consistent student-drawn triangle base and perpendicular height | Calculates half their product in square units; no fixed book-grid answer is required'),
 quantity('4',110,['given triangle area','20 mm triangle area'],['square millimeters','square millimetres','mm^2','mm²','平方毫米']),
 quantity('5_first','55/2',['first picture area','first trapezoid area'],SI),
 quantity('5_second',12,['second picture area','second trapezoid area'],SI),
 review('6','Concludes ABC has greater area than ACD | Uses shared base AC and perpendicular heights 12 versus 11 grid squares, without requiring numerical areas','classification'),
 review('prepare','Gives LCMs 10,24,42,30 respectively for (2,10),(3,8),(6,14),(10,15) | Explains or demonstrates least positive common multiples; the order of pairs is preserved'),
]),
'L4.GS':([266],[
 quantity('1',864,['brick volume in inches','brick cubic inch volume'],CI,SI),
 quantity('2','1/2',['brick volume in feet','brick cubic foot volume'],CU,SF),
 review('2_dimensions','Converts dimensions to 1 foot,1 foot,1/2 foot | Multiplies all three dimensions rather than using a linear conversion factor on the volume'),
 review('equations','Writes V=12*12*6 in cubic inches and V=1*1*(1/2) in cubic feet'),
 review('3','Explains both describe the same solid | Uses 1728 cubic inches per cubic foot, so 864 cubic inches is one-half cubic foot'),
]),
'L4.A4_1':([267,268,269],[
 quantity('1_height',1,['layer height','height of one layer'],['feet','foot','ft','英尺']),
 quantity('1_layers',4,['number of layers','layers needed'],['layers','layer','层']),
 quantity('2_length',7,['foundation length'],['feet','foot','ft','英尺']),
 quantity('2_width',5,['foundation width'],['feet','foot','ft','英尺']),
 quantity('3',140,['foundation volume','length width height volume'],CU,SF),
 quantity('4_layer',70,['bricks per layer','bricks in one layer'],['bricks','brick','块']),
 quantity('4_total',280,['total bricks','whole foundation bricks'],['bricks','brick','块']),
 quantity('5_base',35,['foundation base area','base area'],SF,CU),
 quantity('5_volume',140,['base area times height volume','Bh volume'],CU,SF),
 review('5_explain','Explains B=l*w and hence Bh=lwh | Connects four unit-height layers to prism height and 70 bricks per layer to 280 total'),
]),
'L4.A4_2':([270,271],[
 quantity('1a',6,['prism 1a volume','first prism volume'],CI,SI),
 quantity('1b','7/4',['prism 1b volume','second prism volume'],CI,SI),
 quantity('2',24,['toy chest volume','chest volume'],CU,SF),
 quantity('3_box','27/8',['one box volume','box volume'],CU,SF),
 quantity('3_truck',972,['truck volume','cargo volume'],CU,SF),
 quantity('3_count',288,['number of boxes','boxes that fit'],['boxes','box','个']),
 review('equations','Writes valid equations using V=lwh or V=Bh for each requested volume | Uses fractional dimensions exactly'),
 review('3_fit','Explains axis-aligned counts are 6 by 8 by 6 | States each truck edge is a whole multiple of 1.5 feet, so there are no leftover strips or gaps | Explains why volume division alone would not guarantee packing for arbitrary dimensions'),
]),
'L4.TTT':([272,273],[
 quantity('1','5/4',['rectangular prism volume','first prism volume'],CU,SF),
 quantity('2','1/216',['earring box volume','cubic earring box volume'],CU,SF),
 quantity('3_carpet',12,['closet carpet area','floor carpet area'],SF,CU),
 quantity('3_volume',72,['closet volume'],CU,SF),
 review('equations','Shows equations for all four computed quantities | Cubes the box edge rather than multiplying by three'),
 review('3_units','Explains floor covering is two dimensional and measured in square feet | Closet capacity is three dimensional and measured in cubic feet'),
]),
'L4.ASSIGNMENT':([275,276,277],[
 review('write','Explains multiplication of all three edge lengths including fraction multiplication | Uses compatible length units and cubic volume units'),
 quantity('1','21/2',['first prism volume','prism 1 volume'],CI,SI),
 quantity('2','121/2',['base area prism volume','prism 2 volume'],CU,SF),
 quantity('3a','207/2',['prism 3a volume','3a volume'],CI,SI),
 quantity('3b','49/4',['prism 3b volume','3b volume'],CU,SF),
 quantity('3c',103,['prism 3c volume','3c volume'],CU,SF),
 review('equations','Shows consistent volume equations and fraction calculations | Rounds only a final result when necessary, to the requested hundredth'),
 review('prepare','Expands 240.12 as 200+40+0.1+0.02 or equivalent place-value products | Expands 5.06 as 5+0.06 or equivalent place-value products | Does not assign 6 to the tenths place'),
]),
}

# Levels 4 and 5 are task-specific next steps, without final answers.
NEXT_STEPS={
 'L1.GS':('Test each claim on different triangle types, rather than using one example to prove it always holds.','For a sometimes-true claim, look for both a valid example and a valid counterexample.'),
 'L1.A1_1':('Compare the two shorter measured pieces together with the longest piece.','Keep two side lengths fixed and change the angle between them; then compare this with fixing all three lengths.'),
 'L1.A1_2':('Try joining the three fixed segments in each set without stretching or shortening them.','Check whether changing orientation produces a congruent copy or actually changes the side lengths.'),
 'L1.A1_3':('Compare the direct path AB with the broken path through C.','For each length triple, write the sum of the two shorter lengths and compare it strictly with the longest.'),
 'L1.TTT':('First decide whether the problem fixes two sides or three sides.','With three sides, compare the shortest two together with the longest; examine equality separately.'),
 'L1.ASSIGNMENT':('Use the strict triangle inequality for the three-side cases; distinguish the two-side case.','For your own examples, verify every claimed triangle before classifying it.'),
 'L2.GS':('Place all three torn angle vertices together with no gaps or overlap.','Compare their combined angle with a familiar angle along a straight line.'),
 'L2.A2_1':('Use the interior-angle sum separately for each circuit.','Once the angles are ordered, pair each angle with its opposite side; do not compare side lengths from different triangles.'),
 'L2.TTT':('Identify a small triangle or a straight angle whose known measures let you find one unknown.','Write the equation for that location, then use the result in the next adjacent triangle; keep the two equal-looking unknowns separately labeled.'),
 'L2.ASSIGNMENT':('For each missing angle, start with the three interior angles of that one triangle.','For the side comparison, associate the largest and smallest angles with the sides opposite them.'),
 'L3.GS':('Split each shaded region into rectangles and triangles, or rearrange the pieces without gaps.','Track the square units in every piece and show why the pieces cover the entire shaded figure.'),
 'L3.A3_1':('Look for a triangular piece that can move to the other side to form a rectangle.','Compare the resulting rectangle base and height with the original parallelogram, keeping height perpendicular.'),
 'L3.A3_2':('Place a congruent copy beside each triangle to form a parallelogram.','Compare how many congruent triangles fill the parallelogram before choosing the factor in the area formula.'),
 'L3.A3_3':('Use the grid to identify the parallel bases and perpendicular height, then track the pieces in each proposed method.','When two identical trapezoids form a parallelogram, express its base in terms of both original bases and compare the areas.'),
 'L3.A3_4':('Choose the formula that matches the figure, using the perpendicular height rather than an arbitrary side.','For an unknown length, substitute the given area into the formula before isolating the missing dimension.'),
 'L3.TTT':('Label the base and the perpendicular height on each of your three figures.','For the final comparison, use the common base and compare the two perpendicular heights, without calculating areas.'),
 'L3.ASSIGNMENT':('Separate the student-drawn figures from the fixed-dimension problems and use the matching area formula.','In the shared-base comparison, decide which perpendicular height is greater; for Prepare, list common multiples or use prime factors.'),
 'L4.GS':('Write the product of the three edge lengths with compatible units.','Convert each edge from inches to feet before multiplying; a volume conversion uses cubic rather than linear units.'),
 'L4.A4_1':('Use the first-layer view to count unit footprints along the foundation edges.','Find one layer base area and compare it with a brick footprint; then connect the layer count to the total height.'),
 'L4.A4_2':('Use either the three edge lengths or the given base area with height.','For packing boxes, check how many box edges fit along each truck edge before using volume division.'),
 'L4.TTT':('Separate the floor-covering question from the space inside the solid.','For the cube, use its fractional edge length in all three dimensions; explain the distinction between square and cubic units.'),
 'L4.ASSIGNMENT':('Convert mixed numbers consistently and multiply the three dimensions, or base area times height.','Round only the final result if needed; in Prepare, associate each decimal digit with its place value.'),
}
