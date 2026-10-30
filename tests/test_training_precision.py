import importlib.util
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from training_precision import bf16_training_base


class TrainingPrecisionTests(unittest.TestCase):
    def test_casts_only_f16_and_restores_library_hook_on_failure(self):
        try:
            import mlx.core as mx
            import mlx.nn as nn
        except ImportError:
            self.skipTest('MLX is unavailable on this host')
        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.packed = mx.array([1, 2, 2**31], dtype=mx.uint32)
                self.base = mx.array([1.25, -2.5], dtype=mx.float16)
                self.lora_a = mx.array([.01234, -.05678], dtype=mx.float32)
                self.freeze()
                self.unfreeze(recurse=False, keys=['lora_a'])
        model = Model()
        packed_before, lora_before = model.packed.tolist(), model.lora_a.tolist()
        def original(**kwargs):
            self.assertEqual(kwargs['model'].base.dtype, mx.bfloat16)
            self.assertEqual(kwargs['loss'], 'unchanged custom loss')
            raise RuntimeError('training failure')
        lora = types.SimpleNamespace(train=original)
        with tempfile.TemporaryDirectory() as folder:
            audit = Path(folder) / 'precision.json'
            with self.assertRaisesRegex(RuntimeError, 'training failure'):
                with bf16_training_base(lora, audit):
                    lora.train(model=model, loss='unchanged custom loss')
            self.assertIs(lora.train, original)
            self.assertEqual(model.packed.dtype, mx.uint32)
            self.assertEqual(model.packed.tolist(), packed_before)
            self.assertEqual(model.lora_a.dtype, mx.float32)
            self.assertEqual(model.lora_a.tolist(), lora_before)
            saved = json.loads(audit.read_text())
            self.assertEqual(saved['trainable_scalar_count'], 2)
            self.assertFalse(saved['packed_integer_parameters_cast'])
            self.assertFalse(saved['float32_trainable_parameters_cast'])

if __name__ == '__main__':
    unittest.main()
