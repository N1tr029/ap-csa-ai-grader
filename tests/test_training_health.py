import math
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from training_health import FiniteLossGuard, guard_loss_reports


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


if __name__ == '__main__':
    unittest.main()
