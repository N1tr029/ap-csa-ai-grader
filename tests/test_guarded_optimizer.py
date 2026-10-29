import sys
import unittest
import json
import tempfile
import types
from functools import partial
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from guarded_optimizer import guarded_adam_class, guard_adam_updates
from training_health import guard_loss_reports


class GuardedOptimizerTests(unittest.TestCase):
    def test_compiled_invalid_gradients_preserve_weights_momentum_and_step(self):
        try:
            import mlx.core as mx
            import mlx.nn as nn
            import mlx.optimizers as optim
            from mlx.utils import tree_flatten
        except ImportError:
            self.skipTest('MLX requires a supported local training host')

        class Model(nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = mx.array([1.0, 2.0])

        model = Model()
        registry = []
        optimizer = guarded_adam_class(optim.Adam, registry, 1.0, 5)(learning_rate=0.001)
        optimizer.init(model.trainable_parameters())

        @partial(mx.compile, inputs=[model.state, optimizer.state], outputs=[model.state, optimizer.state])
        def update(gradient):
            optimizer.update(model, {'weight': gradient})
            return model.weight

        update(mx.array([3.0, 4.0]))
        mx.eval(model.state, optimizer.state)
        weights = model.weight.tolist()
        state = {key: value.tolist() for key, value in tree_flatten(optimizer.state) if not key.startswith('_numeric_guard')}
        for bad in [float('nan'), float('inf')]:
            update(mx.array([bad, 1.0]))
            mx.eval(model.state, optimizer.state)
            self.assertEqual(model.weight.tolist(), weights)
            self.assertEqual({key: value.tolist() for key, value in tree_flatten(optimizer.state) if not key.startswith('_numeric_guard')}, state)
        update(mx.array([0.1, 0.2]))
        mx.eval(model.state, optimizer.state)
        self.assertTrue(bool(mx.all(mx.isfinite(model.weight))))
        self.assertNotEqual(model.weight.tolist(), weights)
        audit = optimizer.numeric_audit()
        self.assertEqual(audit['attempted_updates'], 4)
        self.assertEqual(audit['applied_updates'], 2)
        self.assertEqual(audit['skipped_nonfinite_norm_updates'], 2)
        self.assertEqual(audit['skipped_attempt_numbers'], [2, 3])
        self.assertEqual(audit['clipped_finite_norm_updates'], 1)


    def test_callback_integration_preserves_audit_and_restores_factories_on_loss_failure(self):
        try:
            import mlx.core as mx
            import mlx.nn as nn
            import mlx.optimizers as optim
        except ImportError:
            self.skipTest('MLX requires a supported local training host')
        original_factory = lambda *args, **kwargs: None
        lora = types.SimpleNamespace(optim=types.SimpleNamespace(Adam=optim.Adam), get_reporting_callbacks=original_factory)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'audit.json'
            with self.assertRaises(FloatingPointError):
                with guard_loss_reports(lora), guard_adam_updates(lora, path, max_attempts=2):
                    model = nn.Linear(1, 1, bias=False)
                    optimizer = lora.optim.Adam(learning_rate=0.001)
                    optimizer.update(model, {'weight': mx.array([[float('nan')]])})
                    callback = lora.get_reporting_callbacks(None)
                    callback.on_train_loss_report({'train_loss': float('nan'), 'iteration': 1})
            audit = json.loads(path.read_text())['optimizer_instances'][0]
            self.assertEqual(audit['attempted_updates'], 1)
            self.assertEqual(audit['applied_updates'], 0)
            self.assertEqual(audit['skipped_attempt_numbers'], [1])
            self.assertIs(lora.optim.Adam, optim.Adam)
            self.assertIs(lora.get_reporting_callbacks, original_factory)


if __name__ == '__main__':
    unittest.main()
