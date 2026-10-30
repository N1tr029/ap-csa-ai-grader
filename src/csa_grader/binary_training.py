"""Train the exact two-label decision used at inference, excluding formatting tokens."""
import hashlib
import json
from collections import Counter
from pathlib import Path


class BinaryDecisionDataset:
    """MLX dataset interface with a recorded answer-token offset."""
    def __init__(self, rows, tokenizer):
        self.rows = rows
        self.tokenizer = tokenizer
        self.label_ids = {}
        for label in ['true', 'false']:
            ids = tokenizer.encode(label, add_special_tokens=False)
            if len(ids) != 1:
                raise ValueError('Each binary literal must be exactly one token')
            self.label_ids[label] = ids[0]
        if len(set(self.label_ids.values())) != 2:
            raise ValueError('Binary label tokens must differ')
        for row in rows:
            if row['messages'][-1]['role'] != 'assistant' or row['messages'][-1]['content'] not in self.label_ids:
                raise ValueError('Decision-only training requires a literal boolean completion')

    def process(self, row):
        messages = row['messages'][:-1]
        rendered = self.tokenizer.apply_chat_template(messages, tokenize=False,
                          add_generation_prompt=True, enable_thinking=False)
        prefix = self.tokenizer.encode(rendered, add_special_tokens=False)
        tokenized = self.tokenizer.apply_chat_template(messages, return_dict=False,
                          add_generation_prompt=True, enable_thinking=False)
        if prefix != tokenized or not prefix:
            raise ValueError('Training prefix differs from the actual non-thinking inference prefix')
        label = self.label_ids[row['messages'][-1]['content']]
        return prefix + [label], len(prefix)

    def __getitem__(self, index):
        return self.rows[index]

    def __len__(self):
        return len(self.rows)


def binary_decision_loss(model, batch, lengths, label_ids, class_weights):
    """Only the label at the first answer position contributes gradient or loss."""
    import mlx.core as mx
    import mlx.nn as nn
    logits = model(batch[:, :-1])
    offsets = lengths[:, 0]
    row_ids = mx.arange(batch.shape[0])
    scores = logits[row_ids, offsets - 1][:, mx.array(label_ids)].astype(mx.float32)
    targets = (batch[row_ids, offsets] == label_ids[1]).astype(mx.int32)
    losses = nn.losses.cross_entropy(scores, targets, reduction='none')
    weights = mx.array(class_weights)[targets]
    return (losses * weights).mean(), mx.array(batch.shape[0])


def load_binary_splits(args, tokenizer):
    state = {}
    sets = []
    audit = {'method': 'two-label class-balanced cross entropy at the exact inference answer position',
             'fixed_thinking_eos_and_padding_tokens_supervised': False, 'splits': {}}
    for split in ['train', 'valid', 'test']:
        path = Path(args.data) / f'{split}.jsonl'
        rows = ([json.loads(line) for line in path.read_text().splitlines() if line.strip()]
                if path.exists() else [])
        if not rows:
            if split == 'train':
                raise ValueError('Nonempty binary training split required')
            sets.append([])
            audit['splits'][split] = {'examples': 0, 'label_counts': {}, 'max_sequence_length': 0,
                                      'answer_offsets': [], 'prefix_sha256': []}
            continue
        dataset = BinaryDecisionDataset(rows, tokenizer)
        processed = [dataset.process(row) for row in rows]
        if any(len(tokens) > args.max_seq_length for tokens, _ in processed):
            raise ValueError('Decision-only training would truncate a label')
        counts = Counter(row['messages'][-1]['content'] for row in rows)
        audit['label_token_ids'] = dataset.label_ids
        audit['splits'][split] = {'examples': len(rows), 'label_counts': dict(counts),
            'max_sequence_length': max(len(tokens) for tokens, _ in processed),
            'answer_offsets': [offset for _, offset in processed],
            'prefix_sha256': [hashlib.sha256(json.dumps(tokens[:offset]).encode()).hexdigest() for tokens, offset in processed]}
        if split == 'train':
            if not counts['true'] or not counts['false']:
                raise ValueError('Both classes are required for balanced decision training')
            state['label_ids'] = [dataset.label_ids[label] for label in ['true', 'false']]
            state['class_weights'] = [len(rows) / (2 * counts[label]) for label in ['true', 'false']]
            audit['class_weights_from_training_only'] = state['class_weights']
        sets.append(dataset)
    return tuple(sets), state, audit


def run_decision_training(config):
    """Use MLX's existing QLoRA runner with its supported custom-loss argument.

    The CLI adapter has no loss hook. Two process-local references are restored in
    finally; no installed library or model files are modified.
    """
    import mlx_lm.lora as lora
    original_loader, original_train = lora.load_dataset, lora.train
    state = {}

    def load_decisions(args, tokenizer):
        sets, loaded_state, audit = load_binary_splits(args, tokenizer)
        state.update(loaded_state)
        (Path(args.adapter_path) / 'decision_loss_audit.json').write_text(json.dumps(audit, indent=2) + '\n')
        return sets

    def train_decisions(**kwargs):
        def loss(model, batch, lengths):
            return binary_decision_loss(model, batch, lengths, state['label_ids'], state['class_weights'])
        return original_train(**kwargs, loss=loss)

    lora.load_dataset, lora.train = load_decisions, train_decisions
    try:
        lora.run(config)
    finally:
        lora.load_dataset, lora.train = original_loader, original_train
