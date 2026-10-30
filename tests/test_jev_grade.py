import json
import subprocess
import sys
import unittest
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'scripts'), str(ROOT/'src')]
from grade_jev import load_question, score_response

class JevGradeTests(unittest.TestCase):
    def profile(self):
        return json.loads((ROOT/'research/jev-frozen-transfer-candidate-v1.json').read_text())

    def test_saved_transfer_outputs_roundtrip_through_user_scorer(self):
        expected = {r['id']:r for r in [json.loads(x) for x in (ROOT/'runs/jev-frozen-transfer-v1-2019/predictions.jsonl').read_text().splitlines()]}
        for cid,row in expected.items():
            q,_=load_question(ROOT,row['question_id'])
            raw=json.loads((ROOT/f'runs/jev-frozen-transfer-v1-2019/responses/{cid}.json').read_text())['response']
            points,errors=score_response(raw,q,self.profile())
            self.assertFalse(errors)
            self.assertEqual(points,row['points'])
            self.assertEqual(sum(p['awarded'] for p in points.values()),row['rubric_total'])

    def test_release_mismatch_preserves_all_nine_failures(self):
        q,_=load_question(ROOT,'2019-q2')
        points,errors=score_response({'model':'different-release','answers':{}},q,self.profile())
        self.assertEqual(points,{})
        self.assertEqual(len(errors),9)

    def test_supported_questions_do_not_include_reserved_years(self):
        result=subprocess.run([sys.executable,str(ROOT/'scripts/grade_jev.py'),'--list-questions'],check=True,capture_output=True,text=True)
        self.assertIn('2019-q2',result.stdout)
        self.assertNotIn('2023-',result.stdout)
        self.assertNotIn('2026-',result.stdout)

if __name__=='__main__':unittest.main()
