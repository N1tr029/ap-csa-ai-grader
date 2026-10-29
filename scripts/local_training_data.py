"""Load local training JSONL, treating empty optional splits as absent."""
import json
from contextlib import contextmanager
from pathlib import Path


def load_local_splits(args, tokenizer, factory=None):
    root = Path(args.data)
    if not root.is_dir():
        raise ValueError('Local training data directory required; remote loading is disabled')
    if factory is None:
        from mlx_lm.tuner.datasets import create_dataset
        factory = create_dataset
    result = []
    for name in ['train', 'valid', 'test']:
        path = root / f'{name}.jsonl'
        rows = ([json.loads(line) for line in path.read_text().splitlines() if line.strip()]
                if path.exists() else [])
        result.append(factory(rows, tokenizer, args) if rows else [])
    if getattr(args, 'train', False) and not len(result[0]):
        raise ValueError('Nonempty local training split required')
    if getattr(args, 'test', False) and not len(result[2]):
        raise ValueError('Nonempty local test split required')
    if getattr(args, 'train', False) and not len(result[1]):
        print('No validation-loss split: training proceeds without an independent validation loss.', flush=True)
    return tuple(result)


@contextmanager
def local_split_loader(lora):
    original = lora.load_dataset
    lora.load_dataset = load_local_splits
    try:
        yield
    finally:
        lora.load_dataset = original
