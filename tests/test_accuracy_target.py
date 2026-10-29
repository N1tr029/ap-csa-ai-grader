import importlib.util
import json
import unittest
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('check_target',ROOT/'scripts/check_accuracy_target.py');module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
class AccuracyTargetTests(unittest.TestCase):
    def setUp(self):
        self.protocol=json.loads((ROOT/'research/benchmark_protocol.json').read_text());ids=[f'2023-q{q}-{letter}' for q in range(1,5) for letter in 'ABC'];self.manifest={'case_ids':ids};self.metrics={'scores':[{'id':cid,'complete':True,'predicted_score':7,'reference_score':7} for cid in ids]}
    def test_eleven_exact_matches_pass_but_ten_do_not(self):
        self.metrics['scores'][0]['predicted_score']=6
        self.assertTrue(module.assess(self.protocol,self.manifest,self.metrics)['target_met'])
        self.metrics['scores'][1]['predicted_score']=6
        self.assertFalse(module.assess(self.protocol,self.manifest,self.metrics)['target_met'])
    def test_failures_count_and_subsets_cannot_pass(self):
        self.metrics['scores'][0].update(complete=False,predicted_score=None)
        result=module.assess(self.protocol,self.manifest,self.metrics);self.assertEqual(result['failed_responses_counted_as_incorrect'],1);self.assertEqual(result['exact_matches'],11)
        self.manifest['case_ids']=self.manifest['case_ids'][:3];self.metrics['scores']=self.metrics['scores'][:3]
        with self.assertRaises(ValueError):module.assess(self.protocol,self.manifest,self.metrics)
if __name__=='__main__':unittest.main()
