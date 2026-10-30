"""Check exact answer-position supervision rather than completion-format loss."""
import math
import json
import tempfile
import types
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from csa_grader.binary_training import BinaryDecisionDataset, binary_decision_loss, load_binary_splits


class Tokenizer:
    def encode(self, text, **kwargs):
        return {'true': [1], 'false': [2], 'PROMPT': [5, 6, 7]}[text]
    def apply_chat_template(self, messages, **kwargs):
        if kwargs.get('enable_thinking') is not False or kwargs.get('add_generation_prompt') is not True:
            raise AssertionError('Training must explicitly use the inference template')
        return 'PROMPT' if kwargs.get('tokenize') is False else [5, 6, 7]


class BinaryTrainingTests(unittest.TestCase):
    def test_dataset_supervises_only_the_literal_after_the_exact_inference_prefix(self):
        rows = [{'messages': [{'role': 'user', 'content': 'criterion'}, {'role': 'assistant', 'content': 'false'}]}]
        dataset = BinaryDecisionDataset(rows, Tokenizer())
        tokens, offset = dataset.process(dataset[0])
        self.assertEqual(tokens[:offset], [5, 6, 7])
        self.assertEqual(tokens[offset:], [2])
        self.assertEqual(offset, 3)

    def test_json_completions_or_nonmatching_prefixes_are_rejected(self):
        rows = [{'messages': [{'role': 'user', 'content': 'criterion'}, {'role': 'assistant', 'content': '{"awarded":true}'}]}]
        with self.assertRaises(ValueError):
            BinaryDecisionDataset(rows, Tokenizer())
        rows[0]['messages'][-1]['content'] = 'true'
        class BadTokenizer(Tokenizer):
            def apply_chat_template(self, messages, **kwargs):
                return 'PROMPT' if kwargs.get('tokenize') is False else [5, 6, 8]
        with self.assertRaisesRegex(ValueError, 'prefix differs'):
            BinaryDecisionDataset(rows, BadTokenizer()).process(rows[0])

    def test_binary_empty_optional_splits_do_not_index_an_empty_row(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            rows = [{'messages': [{'role': 'user', 'content': 'criterion'}, {'role': 'assistant', 'content': value}]} for value in ['true', 'false']]
            (root / 'train.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
            (root / 'valid.jsonl').write_text('')
            datasets, state, audit = load_binary_splits(types.SimpleNamespace(data=root, max_seq_length=4), Tokenizer())
            self.assertEqual([len(value) for value in datasets], [2, 0, 0])
            self.assertEqual(state['class_weights'], [1.0, 1.0])
            self.assertEqual(audit['splits']['valid']['examples'], 0)
            self.assertFalse(audit['fixed_thinking_eos_and_padding_tokens_supervised'])

    def test_loss_uses_each_answer_offset_and_ignores_later_padding(self):
        try:
            import mlx.core as mx
        except ImportError:
            self.skipTest('MLX is only available on supported local training hosts')
        batch = mx.array([[5, 6, 7, 1, 0], [5, 6, 2, 0, 0]])
        lengths = mx.array([[3, 4], [2, 3]])
        logits = mx.zeros((2, 4, 8))
        logits[0, 2, 1], logits[1, 1, 2] = 2, 2
        logits[0, 3, 2], logits[1, 2, 1] = 30, 30
        loss, count = binary_decision_loss(lambda inputs: logits, batch, lengths, [1, 2], [1, 1])
        self.assertAlmostEqual(float(loss), math.log1p(math.exp(-2)), places=5)
        self.assertEqual(int(count), 2)
        gradient = mx.grad(lambda value: binary_decision_loss(lambda inputs: value, batch, lengths, [1, 2], [1, 1])[0])(logits)
        self.assertEqual(float(mx.abs(gradient[0, 3]).sum()), 0)
        self.assertEqual(float(mx.abs(gradient[1, 2:]).sum()), 0)
        self.assertGreater(float(mx.abs(gradient[0, 2]).sum()), 0)


if __name__ == '__main__':
    unittest.main()
