"""Dataset boundaries and sample-label extraction must survive new source additions."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from prepare_training import validation_question_ids
from build_2022_archive import explicit_sample_labels
from collect_archived_year import collect
from csa_grader.core import load_dataset


class TrainingSplitTests(unittest.TestCase):
    def test_reserved_and_unknown_validation_identities_are_rejected(self):
        questions = {'2022-q1': {'year': 2022, 'question_number': 1},
                     '2024-q4': {'year': 2024, 'question_number': 4},
                     '2023-q1': {'year': 2023, 'question_number': 1},
                     '2026-q4': {'year': 2026, 'question_number': 4}}
        self.assertEqual(validation_question_ids({k:v for k,v in questions.items() if v['year'] in {2022,2024}}), {'2024-q4'})
        for requested in [[], ['unknown'], ['2023-q1'], ['2026-q4']]:
            with self.assertRaises(ValueError): validation_question_ids(questions, requested)

    def test_year_split_covers_all_types_without_training_validation_overlap(self):
        manifest = json.loads((ROOT / 'data/training/pointwise-v11-code-year-split/manifest.json').read_text())
        train = [r for r in manifest['rows'] if r['split'] == 'train']
        valid = [r for r in manifest['rows'] if r['split'] == 'valid']
        self.assertEqual(len(train), 216)
        self.assertEqual(len(valid), 90)
        self.assertEqual({r['year'] for r in train}, {2024, 2025})
        self.assertEqual({r['year'] for r in valid}, {2022})
        self.assertEqual({r['question_id'][-1] for r in train}, set('1234'))
        self.assertEqual({r['question_id'][-1] for r in valid}, set('1234'))
        self.assertFalse({r['case_id'] for r in train} & {r['case_id'] for r in valid})
        q, cases, labels = load_dataset(ROOT / 'data/development-2022-archived')
        excluded = json.loads((ROOT / 'data/development-2022-archived/excluded_before_inference.json').read_text())
        self.assertEqual(len(cases) + len(excluded), 12)
        self.assertEqual({x['id'] for x in excluded}, {'2022-q1-B', '2022-q4-C'})
        self.assertFalse({x['id'] for x in excluded} & {r['case_id'] for r in manifest['rows']})
        for label in labels.values(): self.assertEqual(sum(label['points'].values()) - label['penalty'], label['total_score'])

    def test_archive_collector_rejects_reserved_years_before_any_io(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for year in [2023, 2026, 2027]:
                with self.assertRaises(ValueError): collect(year, root)
            self.assertEqual(list(root.iterdir()), [])

    def test_general_policy_cannot_override_explicit_sample_award(self):
        text = 'Point 4 was earned because the sample calculates correctly. When a condition is missing, point 4 is not earned. Point 6 was not earned.'
        self.assertEqual(explicit_sample_labels(text), {'p4': True, 'p6': False})
        with self.assertRaises(ValueError): explicit_sample_labels('Point 4 was earned. Point 4 was not earned.')


if __name__ == '__main__': unittest.main()
