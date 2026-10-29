import copy
import json
import sys
import unittest
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from csa_grader.core import load_dataset
from csa_grader.pointwise import point_rules,point_messages,parse_point,ensure_development_year,commentary_reason,verify_evidence,apply_question_contracts
from csa_grader.java_facts import java_facts

class PointwiseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.questions,cls.cases,cls.labels=load_dataset(ROOT/'data/processed')

    def test_2026_exam_is_reserved(self):
        q=copy.deepcopy(self.questions['2025-q1']);q['year']=2026
        with self.assertRaises(ValueError):point_messages(q,self.cases[0],'p1')
        for year in [2023,2027]:
            q['year']=year
            with self.assertRaises(ValueError):ensure_development_year(q)

    def test_every_target_has_one_rule_and_its_exceptions(self):
        for q in self.questions.values():
            for point in q['criteria']:self.assertTrue(point_rules(q,point).startswith(point[1:]+' '))
        self.assertIn('compute rank incorrectly',point_rules(self.questions['2025-q3'],'p3'))
        self.assertTrue(point_rules(self.questions['2025-q2'],'p9').startswith('9 addSignature'))
        self.assertNotIn('Alternate canonical',point_rules(self.questions['2025-q2'],'p9'))

    def test_model_inputs_do_not_contain_reference_commentary(self):
        for case in self.cases:
            q=self.questions[case['question_id']]
            for point in q['criteria']:
                messages=point_messages(q,case,point)
                content=messages[1]['content']
                self.assertIn(case['response'],content)
                self.assertNotIn(self.labels[case['id']]['commentary'],content)
                self.assertNotIn('Score:',content)
                self.assertNotIn('Sample:',content)

    def test_completion_reason_stops_before_the_next_point(self):
        for case in self.cases:
            ref=self.labels[case['id']]
            for point in self.questions[case['question_id']]['criteria']:
                text=commentary_reason(ref,point)
                self.assertTrue(text.strip())
                self.assertNotIn('AP COMPUTER SCIENCE',text)

    def test_structured_cells_keep_cast_rule_separate_from_algorithm_exception(self):
        contracts=json.loads((ROOT/'data/question_contracts_v4.json').read_text())
        q=apply_question_contracts(self.questions,contracts)['2025-q4']
        self.assertIn('fail to cast to an int',point_rules(q,'p3'))
        algorithm=point_rules(q,'p4')
        self.assertIn('generate the random value incorrectly',algorithm)
        self.assertNotIn('fail to cast',algorithm)
        self.assertNotIn('Question-specific penalties',algorithm)
        case=next(c for c in self.cases if c['id']=='2025-q4-A')
        text=point_messages(q,case,'p4',compact_contract=True)[1]['content']
        self.assertNotIn(self.labels[case['id']]['commentary'],text)

    def test_invalid_classification_cannot_be_scored_as_correct(self):
        for text in ['{"awarded":"false","reason":"x"}','{"awarded":false}','{"awarded":0,"reason":"x"}','broken']:
            with self.assertRaises((ValueError,TypeError)):parse_point(text)
        self.assertFalse(parse_point('{"awarded":false,"reason":"The loop omits an element."}')['awarded'])

    def test_binary_output_requires_one_literal_boolean(self):
        self.assertTrue(parse_point('true',binary_output=True)['awarded'])
        self.assertFalse(parse_point('false',binary_output=True)['awarded'])
        for invalid in ['true because it works','1','"false"']:
            with self.assertRaises(ValueError):parse_point(invalid,binary_output=True)
        case=self.cases[0];q=self.questions[case['question_id']]
        text=point_messages(q,case,'p1',binary_output=True)[1]['content']
        self.assertIn('Return exactly true or false',text)
        self.assertNotIn('Return JSON',text)

    def test_invented_code_evidence_is_rejected(self):
        code='x = Math.random() * 9 + 1;'
        with self.assertRaises(ValueError):verify_evidence({'evidence':'x = (int) (Math.random() * 9) + 1;'},code)
        self.assertEqual(verify_evidence({'evidence':code},code)['evidence'],code)

    def test_cast_facts_ignore_comments_and_strings(self):
        fake='String s = "(int) Math.random()"; // (int)\n/* (int) */\nx = Math.random() * 9 + 1;'
        self.assertFalse(java_facts(fake)['any_explicit_int_cast_present'])
        self.assertEqual(len(java_facts(fake)['random_call_lines']),1)
        self.assertTrue(java_facts('x = (int)(Math.random() * 9) + 1;')['any_explicit_int_cast_present'])

    def test_full_policy_and_literal_facts_are_optional_prompt_inputs(self):
        case=self.cases[-1];q=self.questions[case['question_id']]
        text=point_messages(q,case,'p6',full_policy=True,code_facts=True)[1]['content']
        self.assertIn(q['policy'],text)
        self.assertIn('CHECKED LEXICAL FACTS',text)
        self.assertNotIn(self.labels[case['id']]['commentary'],text)

if __name__=='__main__':unittest.main()
