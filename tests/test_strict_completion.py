import math
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from strict_completion_training import strict_completion_loss


class StrictCompletionTests(unittest.TestCase):
    def test_prompt_and_first_padding_token_receive_zero_gradient(self):
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest('MLX is available on the local training host')
        batch = mx.array([[5, 6, 1, 3, 0, 0]])
        lengths = mx.array([[2, 4]])
        logits = mx.zeros((1, 5, 8))
        logits[0, 1, 1] = logits[0, 2, 3] = 2
        logits[0, 3, 7] = 50
        loss, count = strict_completion_loss(lambda inputs: logits, batch, lengths)
        self.assertEqual(int(count), 2)
        self.assertAlmostEqual(float(loss), math.log1p(7 * math.exp(-2)), places=5)
        gradient = mx.grad(lambda value: strict_completion_loss(lambda inputs: value, batch, lengths)[0])(logits)
        self.assertEqual(float(mx.abs(gradient[0, 0]).sum()), 0)
        self.assertEqual(float(mx.abs(gradient[0, 3:]).sum()), 0)
        self.assertGreater(float(mx.abs(gradient[0, 1:3]).sum()), 0)


if __name__ == '__main__':
    unittest.main()
