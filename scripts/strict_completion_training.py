"""Correctly mask prompt and padding for legacy explanation completions."""


def strict_completion_loss(model, batch, lengths):
    import mlx.core as mx
    import mlx.nn as nn
    inputs, targets = batch[:, :-1], batch[:, 1:]
    logits = model(inputs).astype(mx.float32)
    positions = mx.arange(1, targets.shape[1] + 1)
    mask = (positions >= lengths[:, 0:1]) & (positions < lengths[:, 1:])
    losses = nn.losses.cross_entropy(logits, targets, reduction='none')
    count = mask.sum()
    return mx.where(mask, losses, 0).sum() / count, count


def run_strict_completion_training(config):
    import mlx_lm.lora as lora
    original = lora.train
    def train(**kwargs):
        return original(**kwargs, loss=strict_completion_loss)
    lora.train = train
    try:
        lora.run(config)
    finally:
        lora.train = original
