"""Process-local MLX Adam guard; preserve every attempted update in the audit."""
import json
from contextlib import contextmanager


def guarded_adam_class(base, registry, max_norm=1.0, max_attempts=450):
    import mlx.core as mx
    import mlx.optimizers as optim
    from mlx.utils import tree_map

    if max_norm <= 0 or max_attempts <= 0:
        raise ValueError('Positive gradient norm and attempt budget required')

    class GuardedAdam(base):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.state['_numeric_guard'] = {
                'attempted': mx.array(0), 'skipped': mx.array(0), 'clipped': mx.array(0),
                'skip_history': mx.zeros((max_attempts,), dtype=mx.bool_),
            }
            registry.append(self)

        def apply_gradients(self, gradients, parameters):
            if not self._initialized:
                self.init(gradients)
            old_state = tree_map(lambda value: value, self.state)
            old_parameters = tree_map(lambda gradient, value: value, gradients, parameters)
            gradients = tree_map(lambda value: value.astype(mx.float32), gradients)
            clipped, norm = optim.clip_grad_norm(gradients, max_norm)
            keep = mx.isfinite(norm)
            safe = tree_map(lambda value: mx.where(keep, value, mx.zeros_like(value)), clipped)
            proposed = super().apply_gradients(safe, parameters)
            guarded = tree_map(lambda new, old: mx.where(keep, new, old), proposed, old_parameters)
            protected_state = tree_map(lambda new, old: mx.where(keep, new, old), self.state, old_state)
            self._state.update(protected_state)
            prior = old_state['_numeric_guard']
            self._state['_numeric_guard'] = {
                'attempted': prior['attempted'] + 1,
                'skipped': prior['skipped'] + (~keep).astype(mx.int32),
                'clipped': prior['clipped'] + (keep & (norm > max_norm)).astype(mx.int32),
                'skip_history': mx.where(mx.arange(max_attempts) == prior['attempted'], ~keep, prior['skip_history']),
            }
            return guarded

        def numeric_audit(self):
            state = self.state['_numeric_guard']
            mx.eval(state)
            attempted, skipped = int(state['attempted']), int(state['skipped'])
            return {'attempted_updates': attempted, 'applied_updates': attempted - skipped,
                    'skipped_nonfinite_norm_updates': skipped, 'clipped_finite_norm_updates': int(state['clipped']),
                    'skipped_attempt_numbers': [i + 1 for i, value in enumerate(state['skip_history'].tolist()) if value],
                    'max_gradient_norm': max_norm,
                    'skip_behavior': 'Both model parameters and Adam step/moment/schedule state remain unchanged.',
                    'loss_values_unmodified': True}

    return GuardedAdam


@contextmanager
def guard_adam_updates(lora, audit_path, *, max_norm=1.0, max_attempts=450):
    original_adam = lora.optim.Adam
    original_reports = lora.get_reporting_callbacks
    registry = []
    safe_adam = guarded_adam_class(original_adam, registry, max_norm, max_attempts)

    def save():
        result = {'method': 'Float32 global-norm clipping plus full optimizer/model rollback on non-finite gradient norm.',
                  'optimizer_instances': [optimizer.numeric_audit() for optimizer in registry],
                  'training_attempts_are_not_evaluation_samples': True,
                  'all_training_attempts_including_rejected_updates_are_recorded': True}
        audit_path.write_text(json.dumps(result, indent=2) + '\n')

    class Reports:
        def __init__(self, delegate):
            self.delegate = delegate

        def on_train_loss_report(self, info):
            try:
                if self.delegate:
                    self.delegate.on_train_loss_report(info)
            finally:
                save()

        def on_val_loss_report(self, info):
            try:
                if self.delegate:
                    self.delegate.on_val_loss_report(info)
            finally:
                save()

    def reports(*args, **kwargs):
        return Reports(original_reports(*args, **kwargs))

    lora.optim.Adam = safe_adam
    lora.get_reporting_callbacks = reports
    try:
        yield
    finally:
        lora.optim.Adam = original_adam
        lora.get_reporting_callbacks = original_reports
        save()
