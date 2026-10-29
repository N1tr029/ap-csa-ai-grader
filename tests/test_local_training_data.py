import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from local_training_data import load_local_splits, local_split_loader


class LocalTrainingDataTests(unittest.TestCase):
    def test_empty_optional_split_never_reaches_the_first_item_reader(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            example = {'messages': [{'role': 'user', 'content': 'criterion'}, {'role': 'assistant', 'content': 'true'}]}
            (root / 'train.jsonl').write_text(json.dumps(example) + '\n')
            (root / 'valid.jsonl').write_text(' \n\n')
            called = []
            def factory(rows, tokenizer, args):
                called.append(rows[0])
                return rows
            train, valid, test = load_local_splits(types.SimpleNamespace(data=root, train=True), None, factory)
            self.assertEqual(train, [example])
            self.assertEqual(valid, [])
            self.assertEqual(test, [])
            self.assertEqual(called, [example])

    def test_empty_required_training_split_is_rejected_before_model_updates(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, 'train.jsonl').write_text('')
            with self.assertRaisesRegex(ValueError, 'Nonempty local training'):
                load_local_splits(types.SimpleNamespace(data=folder, train=True), None, lambda *args: None)

    def test_loader_is_restored_if_training_setup_raises(self):
        original = lambda *args: None
        module = types.SimpleNamespace(load_dataset=original)
        with self.assertRaises(RuntimeError):
            with local_split_loader(module):
                self.assertIs(module.load_dataset, load_local_splits)
                raise RuntimeError('setup error')
        self.assertIs(module.load_dataset, original)


if __name__ == '__main__':
    unittest.main()
