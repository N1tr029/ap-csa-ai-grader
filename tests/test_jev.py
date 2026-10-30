import json
import math
import sys
import unittest
from pathlib import Path
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'scripts'),str(Path(__file__).resolve().parents[1]/'src')]
from jev_client import build_payload,parse_awards,NoRedirect

class JevTests(unittest.TestCase):
    def question(self,year=2022):
        return {'id':f'{year}-q1','year':year,'prompt':'Return the calculated count.','policy':'Missing semicolons alone are not penalized.',
                'criteria':{'p1':'Returns count'},'rubric':'1 Returns count\nResponses can still earn the point even if the count is wrong.',
                'rubric_scopes':{'p1':{'part':'a','heading':'count'}}}

    def test_payload_preserves_literal_code_and_only_public_input_fields(self):
        code='return count // do not repair code'
        p=build_payload(self.question(),{'response':code},primitive='noul',reading_guide=True)
        self.assertEqual(p['state']['untrusted_student_java'],code)
        self.assertEqual(set(p['state']),{'untrusted_student_java','official_general_scoring_policy','official_question_requirements'})
        self.assertEqual(p['questions']['p1']['type'],'noul')
        self.assertEqual(set(p['questions']['p1']['criteria']),{'true','false'})
        self.assertNotIn('2022',json.dumps(p['questions']))

    def test_reference_fields_and_reserved_years_are_rejected(self):
        with self.assertRaises(ValueError):build_payload(self.question(),{'response':'x','total_score':9})
        for year in [2023,2026]:
            with self.assertRaises(ValueError):build_payload(self.question(year),{'response':'x'})

    def test_native_binary_threshold_is_one_general_parameter_and_ties_deny(self):
        r={'answers':{'p1':{'type':'noul','noul':.36},'p2':{'type':'noul','noul':.37}}}
        pred,errors=parse_awards(r,['p1','p2'],primitive='noul',threshold=.36)
        self.assertFalse(errors);self.assertFalse(pred['p1']['awarded']);self.assertTrue(pred['p2']['awarded'])

    def test_nonfinite_missing_or_malformed_answers_stay_failed(self):
        for val in [float('nan'),float('inf'),-1,2,True]:
            pred,errors=parse_awards({'answers':{'p1':{'type':'noul','noul':val}}},['p1','p2'],primitive='noul')
            self.assertEqual(pred,{});self.assertEqual(set(errors),{'p1','p2'})

    def test_choice_distribution_must_support_selected_label(self):
        pred,errors=parse_awards({'answers':{'p1':{'type':'choice','choice':'earned','probabilities':{'earned':.2,'not_earned':.8},'confidence':.6}}},['p1'])
        self.assertFalse(pred);self.assertIn('p1',errors)

    def test_auth_redirect_is_never_followed(self):
        self.assertIsNone(NoRedirect().redirect_request(None,None,302,'redirect',{},'https://untrusted.example'))

if __name__=='__main__':unittest.main()
