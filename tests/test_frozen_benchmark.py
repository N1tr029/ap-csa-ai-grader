"""Protect the sealed-test boundary, input provenance, and prediction-before-label order."""
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from csa_grader.frozen_benchmark import (file_sha256, load_prediction_inputs,
                                        FrozenBenchmark, inference_sources)
from csa_grader.pointwise import ensure_development_year, point_messages
from score_published_test import score_run


class FrozenBenchmarkTests(unittest.TestCase):
    def test_authorization_never_opens_latest_year_or_unregistered_question(self):
        auth = object.__new__(FrozenBenchmark)
        auth.year, auth.question_ids = 2023, {'2023-q1'}
        question = {'id': '2023-q1', 'year': 2023, 'criteria': {f'p{i}': 'criterion' for i in range(1, 10)}}
        auth.check_question(question)
        with self.assertRaises(ValueError):
            ensure_development_year(question)
        for changed in [{**question, 'year': 2026}, {**question, 'id': '2023-q5'}]:
            with self.assertRaises(ValueError):
                auth.check_question(changed)

    def test_source_change_after_freeze_is_rejected_before_model_load(self):
        protocol = json.loads((ROOT / 'research/benchmark_protocol.json').read_text())
        with tempfile.TemporaryDirectory() as tmp:
            candidate = Path(tmp) / 'candidate.json'
            candidate.write_text(json.dumps({'published_score_benchmark_protocol': protocol,
                'final_trial_opened': False, 'source_sha256': {'tampered.py': 'bad'}}))
            with self.assertRaisesRegex(ValueError, 'source changed'):
                FrozenBenchmark(ROOT, candidate, Path(tmp) / 'missing-model')

    def test_prediction_input_loader_never_opens_label_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            question = {'id': '2023-q1', 'year': 2023, 'criteria': {f'p{i}': 'criterion' for i in range(1, 10)}}
            (root / 'questions.json').write_text(json.dumps([question]))
            (root / 'responses.jsonl').write_text(json.dumps({'id': '2023-q1-A', 'question_id': '2023-q1', 'response': 'int x = 1;'}) + '\n')
            (root / 'question_contracts.json').write_text(json.dumps({'questions': {'2023-q1': {'year': 2023, 'contract': 'requirements'}}}))
            (root / 'reference_labels.jsonl').write_text('THIS MUST NEVER BE PARSED')
            sources = {'input_sha256': {name: file_sha256(root / name) for name in ['questions.json', 'responses.jsonl', 'question_contracts.json']},
                       'sources': [{'url': 'https://example.test/official.pdf', 'sha256': 'a' * 64}], 'transcription_uncertainty': []}
            (root / 'source_manifest.json').write_text(json.dumps(sources))
            auth = object.__new__(FrozenBenchmark)
            auth.year, auth.question_ids, auth.case_ids = 2023, {'2023-q1'}, ['2023-q1-A']
            original_read = Path.read_text
            def read(path, *args, **kwargs):
                if path.name == 'reference_labels.jsonl':
                    self.fail('Predictor opened labels')
                return original_read(path, *args, **kwargs)
            with patch.object(Path, 'read_text', read):
                questions, cases, hashes = load_prediction_inputs(root, auth)
            self.assertEqual(len(cases), 1)
            self.assertEqual(questions['2023-q1']['compact_contract'], 'requirements')
            # Edited transcriptions cannot silently resume a sealed prediction run.
            (root / 'responses.jsonl').write_text((root / 'responses.jsonl').read_text().replace('x = 1', 'x = 2'))
            with self.assertRaisesRegex(ValueError, 'source manifest'):
                load_prediction_inputs(root, auth)

    def test_scoring_rejects_changed_predictions_before_opening_labels(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'predictions.jsonl').write_text('tampered\n')
            (root / 'prediction_complete.json').write_text(json.dumps({'predictions_sha256': 'a' * 64}))
            with self.assertRaisesRegex(ValueError, 'changed before scoring'):
                score_run(ROOT, root, root / 'absent-labels.jsonl')

    def test_complete_scoring_keeps_failures_and_penalty_rows_in_denominator(self):
        # These are invented unit fixtures, never official test content.
        protocol = json.loads((ROOT / 'research/benchmark_protocol.json').read_text())
        ids = [f'2023-q{q}-{letter}' for q in range(1, 5) for letter in 'ABC']
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            predictions, labels = [], []
            for index, case_id in enumerate(ids):
                points = {f'p{i}': True for i in range(1, 10)}
                incomplete = index == 1
                predictions.append({'id': case_id, 'points': {k: v for k, v in points.items() if not (incomplete and k == 'p1')},
                    'failed_points': {'p1': 'synthetic failure'} if incomplete else {},
                    'complete': not incomplete, 'predicted_score': None if incomplete else 9})
                labels.append({'id': case_id, 'points': points, 'penalty': int(index == 0),
                               'total_score': 8 if index == 0 else 9})
            manifest = {'role': 'registered frozen published-score test', 'year': 2023,
                        'candidate_sha256': 'a' * 64, 'input_sha256': {}, 'case_ids': ids}
            (root / 'manifest.json').write_text(json.dumps(manifest))
            (root / 'predictions.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in predictions))
            (root / 'reference_labels.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in labels))
            proof = {'candidate_sha256': manifest['candidate_sha256'], 'input_sha256': {},
                     'point_sha256': {}, 'predictions_sha256': file_sha256(root / 'predictions.jsonl'),
                     'manifest_sha256': file_sha256(root / 'manifest.json')}
            (root / 'prediction_complete.json').write_text(json.dumps(proof))
            result, assessment = score_run(ROOT, root, root / 'reference_labels.jsonl')
            self.assertEqual(result['n_responses'], 12)
            self.assertEqual(result['exact_count'], 10)
            self.assertEqual(result['failed_points'], 1)
            self.assertFalse(assessment['target_met'])
            self.assertEqual(assessment['failed_responses_counted_as_incorrect'], 1)

    def test_inference_snapshot_includes_prediction_and_scoring_code(self):
        sources = inference_sources(ROOT)
        self.assertIn('scripts/predict_published_test.py', sources)
        self.assertIn('scripts/score_published_test.py', sources)
        self.assertIn('src/csa_grader/local_generation.py', sources)


if __name__ == '__main__':
    unittest.main()
