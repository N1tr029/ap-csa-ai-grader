"""Optional process-local training precision; packed weights and saved base stay intact."""
import json
from collections import Counter
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def bf16_training_base(lora, audit_path):
    """Cast F16 base parameters at the trainer boundary; preserve FP32 LoRA tensors.

    This is a numeric-stability hypothesis, not an assertion about a past crash.
    It changes training arithmetic only. The saved adapter must still be evaluated
    by the actual unchanged deployment/evaluation profile.
    """
    original_train = lora.train

    def train(**kwargs):
        import mlx.core as mx
        from mlx.utils import tree_flatten
        model = kwargs['model']
        before = tree_flatten(model.parameters())
        before_counts = Counter(str(value.dtype) for _, value in before)
        trainable = tree_flatten(model.trainable_parameters())
        if any(value.dtype != mx.float32 for _, value in trainable):
            raise ValueError('This training precision policy preserves FP32 adapters')
        model.set_dtype(mx.bfloat16, predicate=lambda dtype: dtype == mx.float16)
        after_counts = Counter(str(value.dtype) for _, value in tree_flatten(model.parameters()))
        if any(value.dtype != mx.float32 for _, value in tree_flatten(model.trainable_parameters())):
            raise ValueError('Trainable adapter precision changed unexpectedly')
        audit = {
            'scope': 'Training process only; original cached base files are never written.',
            'cast': 'float16 parameters to bfloat16 only',
            'packed_integer_parameters_cast': False,
            'float32_trainable_parameters_cast': False,
            'before_parameter_dtype_counts': dict(before_counts),
            'after_parameter_dtype_counts': dict(after_counts),
            'trainable_scalar_count': sum(value.size for _, value in trainable),
            'stability_hypothesis_not_proved_root_cause': True,
            'evaluation_requirement': 'Evaluate saved FP32 adapters with the actual saved inference profile; training precision is not a grading result.'
        }
        Path(audit_path).write_text(json.dumps(audit, indent=2) + '\n')
        # Drop old float16 array references before the first training step.
        del before, trainable
        return original_train(**kwargs)

    lora.train = train
    try:
        yield
    finally:
        lora.train = original_train
