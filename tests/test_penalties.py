"""Automatic penalty prompts, source-derived labels, and rubric-first arithmetic."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from csa_grader.core import load_dataset, digest
from csa_grader.pointwise import apply_question_contracts
from csa_grader.penalties import (penalty_catalog, rubric_parts, penalty_tasks,
                                  infer_penalties, score_with_penalties)
from penalty_training_labels import penalty_targets


class PenaltyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        q,c,cls.labels = load_dataset(ROOT / 'data/development-multiyear-v4')
        cls.questions = apply_question_contracts(q,json.loads((ROOT / 'data/question_contracts_v8_ordered.json').read_text()))
        cls.q = cls.questions['2021-q1']
        cls.annotations = json.loads((ROOT / 'data/penalty_annotations_v1.json').read_text())

    def flags(self, **positives):
        return {part+'-'+code:{'status':'ok','applicable':positives.get(part+'-'+code,False)}
                for part in rubric_parts(self.q) for code in penalty_catalog(self.q)}

    def test_policies_and_part_scopes_are_recovered_from_all_development_years(self):
        for q in self.questions.values():
            self.assertEqual(set(penalty_catalog(q)),set('vwxyz'))
            self.assertEqual(sum(map(len,rubric_parts(q).values())),9)
        self.assertEqual(set(rubric_parts(self.questions['2021-q2'])),{'whole'})
        self.assertEqual(len(penalty_tasks(self.q,{'response':'int x = 1;'},compact_contract=True)),10)

    def test_no_reference_fields_or_predicted_awards_enter_penalty_inputs(self):
        a = penalty_tasks(self.q,{'response':'int x = 1;','total_score':9,'commentary':'HIDDEN_LABEL_MARKER'},compact_contract=True)
        b = penalty_tasks(self.q,{'response':'int x = 1;','points':{'p1':False}},compact_contract=True)
        self.assertEqual(a,b)
        self.assertNotIn('HIDDEN_LABEL_MARKER',json.dumps(a))
        for year in [2023,2026,2027]:
            with self.assertRaises(ValueError): penalty_tasks({**self.q,'year':year},{'response':'int x = 1;'})

    def test_category_is_deducted_once_and_part_floors_and_three_point_cap_hold(self):
        points={p:True for p in self.q['criteria']}
        result=score_with_penalties(self.q,points,self.flags(**{'a-y':True,'b-y':True}))
        self.assertEqual((result['penalty'],result['total_score']),(1,8))
        everything={key:{'status':'ok','applicable':True} for key in self.flags()}
        result=score_with_penalties(self.q,points,everything)
        self.assertEqual((result['penalty'],result['total_score']),(3,6))
        result=score_with_penalties(self.q,{p:False for p in points},everything)
        self.assertEqual((result['penalty'],result['total_score']),(0,0))
        self.assertTrue(all(v>=0 for v in result['part_totals'].values()))

    def test_allocation_avoids_greedy_under_deduction(self):
        points={p:p in {'p1','p6'} for p in self.q['criteria']}
        result=score_with_penalties(self.q,points,self.flags(**{'a-v':True,'b-v':True,'a-w':True}))
        self.assertEqual(result['penalty'],2)
        self.assertEqual(result['part_totals'],{'a':0,'b':0})
        self.assertEqual(result['applied_penalties'],[{'code':'v','part':'b','deduction':1},{'code':'w','part':'a','deduction':1}])

    def test_missing_or_invalid_penalty_decisions_cannot_be_complete_scores(self):
        records=self.flags();points={p:True for p in self.q['criteria']}
        records.pop('a-v')
        with self.assertRaises(ValueError):score_with_penalties(self.q,points,records)
        records=self.flags();records['a-v']={'status':'error','error':'bad output'}
        with self.assertRaises(ValueError):score_with_penalties(self.q,points,records)
        records=self.flags();records['a-v']['applicable']=1
        with self.assertRaises(ValueError):score_with_penalties(self.q,points,records)

    def test_invalid_raw_generation_is_preserved_and_not_retried_on_resume(self):
        calls=[]
        def generate(messages):
            calls.append(digest(messages));return ('not-a-boolean' if len(calls)==1 else 'false'), {'method':'invented test callback'}
        with tempfile.TemporaryDirectory() as folder:
            records=infer_penalties(self.q,{'response':'int x = 1;'},generate,compact_contract=True,store=folder)
            self.assertEqual(len(calls),10)
            self.assertEqual(sum(r['status']=='error' for r in records.values()),1)
            self.assertEqual(records['a-v']['raw'],'not-a-boolean')
            resumed=infer_penalties(self.q,{'response':'int x = 1;'},generate,compact_contract=True,store=folder)
            self.assertEqual(resumed,records);self.assertEqual(len(calls),10)

    def test_nonzero_training_deductions_require_source_annotations(self):
        reference=self.labels['2021-q1-C']
        with self.assertRaises(ValueError):penalty_targets(self.q,reference['id'],reference,{})
        targets=penalty_targets(self.q,reference['id'],reference,self.annotations)
        self.assertEqual({key for key,value in targets.items() if value},{'a-y'})
        bad=json.loads(json.dumps(self.annotations));bad['cases'][reference['id']]['applicable'][0]['code']='v'
        with self.assertRaises(ValueError):penalty_targets(self.q,reference['id'],reference,bad)
        self.assertFalse(any(penalty_targets(self.q,'2021-q1-A',self.labels['2021-q1-A'],{}).values()))

    def test_generation_exception_is_an_attempted_failure_without_a_zero_fallback(self):
        calls=[]
        def generate(messages):
            calls.append(messages)
            if len(calls)==1:raise RuntimeError('invented backend failure')
            return 'false', {}
        with tempfile.TemporaryDirectory() as folder:
            records=infer_penalties(self.q,{'response':'int x = 1;'},generate,store=folder)
            self.assertEqual(len(records),10)
            self.assertEqual(records['a-v']['status'],'error')
            self.assertIsNone(records['a-v']['raw'])
            self.assertEqual(records['a-v']['error_type'],'RuntimeError')
            self.assertNotIn('applicable',records['a-v'])
            self.assertEqual(infer_penalties(self.q,{'response':'int x = 1;'},generate,store=folder),records)
            self.assertEqual(len(calls),10)


if __name__ == '__main__':unittest.main()
