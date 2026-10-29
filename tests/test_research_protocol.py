"""Regression checks for reproducible inference and the sealed-exam protocol."""
import copy
import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from csa_grader.core import digest, load_dataset
from csa_grader.pointwise import point_messages, VERSION
from csa_grader.frozen_benchmark import inference_sources, generation_policy


def script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / 'scripts' / (name + '.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


grade = script('grade_pointwise')
freeze = script('freeze_candidate')


class ResearchProtocolTests(unittest.TestCase):
    def test_partial_or_older_stochastic_probes_cannot_be_grading_profiles(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'profile.json'
            for bad in [{'selected_points': ['p1']}, {'thinking': True}, {'full_policy': 'false'}]:
                path.write_text(json.dumps({'max_tokens': 512, **bad}))
                with self.assertRaises(ValueError):
                    grade.load_profile(path)
            path.write_text(json.dumps({'max_tokens': 512, 'full_policy': True,
                                        'seed_scope': 'reset before each point'}))
            _, profile = grade.load_profile(path)
            self.assertTrue(profile['full_policy'])
            self.assertFalse(profile['thinking'])

    def test_candidate_freeze_detects_prompt_or_data_drift(self):
        q, cases, gold = load_dataset(ROOT / 'data/processed')
        cases = [c for c in cases if c['question_id'] == '2025-q4']
        manifest = {
            'version': VERSION, 'inference_sha256': inference_sources(ROOT),
            'generation_policy': generation_policy(False), 'case_ids': [c['id'] for c in cases],
            'data_hash': digest({'questions': q, 'cases': cases, 'gold': gold}),
            'input_hashes': {c['id']: {p: digest(point_messages(q[c['question_id']], c, p))
                                      for p in q[c['question_id']]['criteria']} for c in cases},
        }
        freeze.verify_validation_inputs(ROOT, manifest)
        drift = copy.deepcopy(manifest)
        drift['inference_sha256']['src/csa_grader/local_generation.py'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'sources changed'):
            freeze.verify_validation_inputs(ROOT, drift)
        changed = copy.deepcopy(manifest)
        changed['input_hashes'][cases[0]['id']]['p1'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'Inference inputs changed'):
            freeze.verify_validation_inputs(ROOT, changed)
        changed = copy.deepcopy(manifest)
        changed['data_hash'] = 'changed'
        with self.assertRaisesRegex(ValueError, 'data or labels have changed'):
            freeze.verify_validation_inputs(ROOT, changed)


if __name__ == '__main__':
    unittest.main()
