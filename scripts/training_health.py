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


def verify_finite_adapter(path):
    """Check saved LoRA tensors on CPU before resuming or declaring success."""
    import json
    import struct
    from pathlib import Path

    path = Path(path)
    total = 0
    count = 0
    with path.open('rb') as source:
        header_size = struct.unpack('<Q', source.read(8))[0]
        if not 2 <= header_size <= 16 * 1024 * 1024:
            raise ValueError('Invalid adapter tensor header')
        header = json.loads(source.read(header_size))
        data_start = 8 + header_size
        data_size = path.stat().st_size - data_start
        for name, tensor in header.items():
            if name == '__metadata__':
                continue
            start, end = tensor['data_offsets']
            if not 0 <= start <= end <= data_size:
                raise ValueError('Adapter tensor offsets exceed the saved file')
            source.seek(data_start + start)
            payload = source.read(end - start)
            dtype = tensor['dtype']
            if dtype == 'BF16':
                values = struct.iter_unpack('<H', payload)
                invalid = sum((value[0] & 0x7f80) == 0x7f80 for value in values)
                size = 2
            elif dtype in {'F16', 'F32', 'F64'}:
                fmt = {'F16': '<e', 'F32': '<f', 'F64': '<d'}[dtype]
                invalid = sum(not math.isfinite(value[0]) for value in struct.iter_unpack(fmt, payload))
                size = struct.calcsize(fmt)
            else:
                raise ValueError('Unsupported adapter dtype: ' + dtype)
            if len(payload) // size != math.prod(tensor['shape']):
                raise ValueError('Adapter shape does not match the saved tensor')
            if invalid:
                raise FloatingPointError(f'Non-finite saved adapter: {path.name}, tensor {name}, {invalid} invalid scalars; do not resume or evaluate it')
            total += len(payload) // size
            count += 1
    if not count or not total:
        raise ValueError('No adapter weights found')
    return {'all_finite': True, 'tensor_count': count, 'scalar_count': int(total), 'method': 'CPU IEEE float or BF16 exponent check'}
