import sys
import unittest
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from csa_grader.local_generation import restrict_binary_logits

class BinaryNumericTests(unittest.TestCase):
    def setUp(self):
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest('MLX is unavailable on this host')
        self.mx=mx

    def test_nonfinite_award_scores_cannot_become_a_valid_boolean(self):
        mx=self.mx
        for bad in [float('nan'),float('inf'),-float('inf')]:
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError,'Non-finite binary'):
                restrict_binary_logits(mx.array([[0.,bad,2.]]),[1,2])

    def test_finite_award_scores_and_greedy_choice_are_preserved(self):
        mx=self.mx
        logits=mx.array([[999.,-1.,2.,1000.]])
        result=restrict_binary_logits(logits,[1,2])
        self.assertEqual(result[0,1:3].tolist(),[-1.,2.])
        self.assertEqual(int(mx.argmax(result,axis=-1).item()),2)
        self.assertEqual(float(result[0,0]),-float('inf'))

if __name__=='__main__':unittest.main()
