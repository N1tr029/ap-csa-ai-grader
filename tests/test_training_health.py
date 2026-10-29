import math
import sys
import types
import json
import struct
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from training_health import FiniteLossGuard, guard_loss_reports, verify_finite_adapter


class TrainingHealthTests(unittest.TestCase):
    def test_nan_or_infinity_aborts_before_checkpoint_and_is_not_reported_as_success(self):
        for key, method in [('train_loss', 'on_train_loss_report'), ('val_loss', 'on_val_loss_report')]:
            for value in [math.nan, math.inf, -math.inf]:
                published = []
                with self.assertRaisesRegex(FloatingPointError, 'Non-finite'):
                    getattr(FiniteLossGuard(), method)({key: value, 'iteration': 40})
                    published.append('checkpoint')
                self.assertEqual(published, [])

    def test_valid_reports_still_reach_the_original_reporter(self):
        events = []
        delegate = types.SimpleNamespace(on_train_loss_report=lambda info: events.append(info),
                                         on_val_loss_report=lambda info: events.append(info))
        guard = FiniteLossGuard(delegate)
        guard.on_train_loss_report({'train_loss': 0.0, 'iteration': 10})
        guard.on_val_loss_report({'val_loss': 1.5, 'iteration': 0})
        self.assertEqual(len(events), 2)

    def test_guard_wraps_callbacks_created_inside_run_and_restores_on_failure(self):
        factory = lambda *args, **kwargs: None
        module = types.SimpleNamespace(get_reporting_callbacks=factory)
        with self.assertRaises(FloatingPointError):
            with guard_loss_reports(module):
                callback = module.get_reporting_callbacks(None, project_name=None)
                callback.on_train_loss_report({'train_loss': math.nan, 'iteration': 40})
        self.assertIs(module.get_reporting_callbacks, factory)


class SavedAdapterHealthTests(unittest.TestCase):
    def checkpoint(self, directory, values):
        payload = struct.pack('<' + 'f' * len(values), *values)
        header = json.dumps({'lora.weight': {'dtype': 'F32', 'shape': [len(values)], 'data_offsets': [0, len(payload)]}}).encode()
        path = Path(directory) / 'adapter.safetensors'
        path.write_bytes(struct.pack('<Q', len(header)) + header + payload)
        return path

    def test_finite_weights_can_be_resumed_and_promoted_after_evaluation(self):
        with tempfile.TemporaryDirectory() as directory:
            check = verify_finite_adapter(self.checkpoint(directory, [0.0, 1.5, -2.0]))
            self.assertTrue(check['all_finite'])
            self.assertEqual(check['scalar_count'], 3)

    def test_invalid_saved_weights_cannot_pass_the_resume_or_completion_gate(self):
        with tempfile.TemporaryDirectory() as directory:
            for invalid in [math.nan, math.inf, -math.inf]:
                with self.assertRaises(FloatingPointError):
                    verify_finite_adapter(self.checkpoint(directory, [0.0, invalid]))


if __name__ == '__main__':
    unittest.main()
