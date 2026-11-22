import copy,sys,unittest
from fractions import Fraction
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from topic2_assessment_content import CONTENT
from ai.course_action_evidence import extract_action_evidence,merge_open_evidence,aggregate_gaps

class Topic2AssessmentTests(unittest.TestCase):
    def test_all_fixed_numeric_parts_accept_equivalent_values_and_reject_wrong_values(self):
        count=0
        for key,(_,actions) in CONTENT.items():
            for action in actions:
                if action['kind']!='quantity':continue
                count+=1;contract={'schema_version':1,'actions':[action]}
                unit=action['units'][0] if action['units'] else ''
                value=Fraction(action['value']);label=action['labels'][0]
                for answer in [str(value),f'{value.numerator*2}/{value.denominator*2}']:
                    raw=f'{label}: {answer} {unit}'
                    rows=extract_action_evidence(contract,raw)
                    self.assertEqual(rows[0]['evidence_state'],'satisfied',(key,action['action_id'],raw,rows))
                bad=extract_action_evidence(contract,f'{label}: {value+1} {unit}')
                self.assertEqual(bad[0]['evidence_state'],'contradicted',(key,action['action_id']))
                bare=extract_action_evidence(contract,str(value))
                self.assertNotEqual(bare[0]['evidence_state'],'satisfied')
                if action['units']:
                    missing=extract_action_evidence(contract,f'{label}: {value}')
                    self.assertNotEqual(missing[0]['evidence_state'],'satisfied')
        self.assertGreater(count,30)

    def test_all_tasks_have_unique_nonempty_required_subpart_rules(self):
        self.assertEqual(len(CONTENT),22)
        for key,(pages,actions) in CONTENT.items():
            self.assertTrue(pages,key);self.assertTrue(actions,key)
            self.assertEqual(len(actions),len({a['action_id'] for a in actions}),key)
            for action in actions:
                self.assertTrue(action['required'])
                if action['kind']!='quantity':self.assertTrue(action['rubric'])

    def test_numbers_never_complete_explanation_tasks(self):
        for key,(_,actions) in CONTENT.items():
            contract={'schema_version':1,'actions':actions}
            rows=extract_action_evidence(contract,'180; 54; 864; 140')
            self.assertFalse(aggregate_gaps(contract,rows,task_id=key)['task_complete'])

    def test_open_evidence_requires_student_quote_and_every_rubric_criterion(self):
        contract={'schema_version':1,'actions':CONTENT['L1.GS'][1]}
        action=contract['actions'][0]
        raw='The first statement is always true.'
        rows=extract_action_evidence(contract,raw)
        invented={'action_id':action['action_id'],'evidence_state':'satisfied',
                  'evidence_span':'An equiangular example has 60 degree angles.',
                  'confidence':1,'satisfied_criteria':list(action['rubric'])}
        merged=merge_open_evidence(contract,raw,rows,[invented])
        self.assertNotEqual(merged[0]['evidence_state'],'satisfied')
        incomplete={**invented,'evidence_span':raw,'satisfied_criteria':['c1']}
        merged=merge_open_evidence(contract,raw,rows,[incomplete])
        self.assertNotEqual(merged[0]['evidence_state'],'satisfied')

    def test_equal_numeric_answers_do_not_credit_other_subparts(self):
        actions=CONTENT['L4.A4_1'][1]
        contract={'schema_version':1,'actions':actions}
        rows=extract_action_evidence(contract,'part 3: 140 cubic feet')
        states={r['action_id']:r['evidence_state'] for r in rows}
        self.assertEqual(states['3'],'satisfied')
        self.assertNotEqual(states['5_volume'],'satisfied')

    def test_answer_key_matches_independent_exact_arithmetic(self):
        checks={
            ('L2.A2_1','1_circuit1'):180-50-40,
            ('L2.A2_1','1_circuit2'):180-25-43,
            ('L2.A2_1','1_circuit3'):180-50-70,
            ('L2.A2_1','3_angle'):180-57-61,
            ('L3.A3_4','7_stamp'):Fraction(4,5)*Fraction(9,10),
            ('L3.A3_4','7_sign'):Fraction(1,2)*3*Fraction(11,5),
            ('L3.A3_4','8'):2*6/Fraction(4,3),
            ('L4.GS','1'):12*12*6,
            ('L4.GS','2'):Fraction(1,2),
            ('L4.A4_1','4_total'):7*5/Fraction(1,2)*4,
            ('L4.A4_2','1b'):3*Fraction(7,4)*Fraction(1,3),
            ('L4.A4_2','3_count'):9*12*9/Fraction(3,2)**3,
            ('L4.TTT','2'):Fraction(1,6)**3,
            ('L4.ASSIGNMENT','1'):Fraction(7,2)*2*Fraction(3,2),
            ('L4.ASSIGNMENT','2'):22*Fraction(11,4),
            ('L4.ASSIGNMENT','3a'):8*Fraction(9,4)*Fraction(23,4),
            ('L4.ASSIGNMENT','3b'):14*Fraction(1,2)*Fraction(7,4),
            ('L4.ASSIGNMENT','3c'):Fraction(103,10)*Fraction(5,2)*4,
        }
        for (key,part),value in checks.items():
            action=next(a for a in CONTENT[key][1] if a['action_id']==part)
            self.assertEqual(Fraction(action['value']),Fraction(value),(key,part))

    def test_composite_angle_diagram_distinguishes_givens_and_unknowns(self):
        aeb=180-26-27
        ceb=180-35-46
        dec=360-aeb-ceb-35
        ace=180-10-(35+dec)
        cad=180-114-35-10
        afd=180-114-cad
        unknowns=[cad,afd,180-afd,afd,aeb,dec,ceb,ace]
        self.assertEqual(sorted(unknowns),[21,36,45,45,99,99,127,135])
        rubric=' '.join(CONTENT['L2.TTT'][1][0]['rubric'].values())
        self.assertIn('EFC=45',rubric)
        self.assertIn('AED=35 is GIVEN',rubric)

if __name__=='__main__':unittest.main()
