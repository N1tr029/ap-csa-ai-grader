"""Stop local training on non-finite reported loss before checkpoint publication."""
import math
from contextlib import contextmanager


class FiniteLossGuard:
    def __init__(self, delegate=None):
        self.delegate = delegate

    def _report(self, method, key, info):
        value = info[key]
        if not math.isfinite(float(value)):
            raise FloatingPointError(
                f'Non-finite {key} ({value}) at iteration {info.get("iteration")}; '
                'stopping training before the next checkpoint or evaluation. '
                'Preserve earlier checkpoints and investigate before restarting.'
            )
        if self.delegate is not None:
            getattr(self.delegate, method)(info)

    def on_train_loss_report(self, info):
        self._report('on_train_loss_report', 'train_loss', info)

    def on_val_loss_report(self, info):
        self._report('on_val_loss_report', 'val_loss', info)


@contextmanager
def guard_loss_reports(lora):
    # mlx-lm 0.32.2 recreates the callback inside run(), so guard its factory.
    # This covers standard and custom decision-loss training without changing MLX.
    original = lora.get_reporting_callbacks

    def guarded(*args, **kwargs):
        return FiniteLossGuard(original(*args, **kwargs))

    lora.get_reporting_callbacks = guarded
    try:
        yield
    finally:
        lora.get_reporting_callbacks = original
