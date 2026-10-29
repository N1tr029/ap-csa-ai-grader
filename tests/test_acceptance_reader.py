import copy
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from csa_grader.core import load_dataset
from csa_grader.pointwise import point_messages, parse_point
from prepare_acceptance_teaching import official_explanation
from grade_pointwise import load_profile


class AcceptanceTeachingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.questions, cls.cases, cls.labels = load_dataset(ROOT / 'data/rubric-supervision-v1')

    def test_every_teacher_explanation_is_official_and_verifies_the_target_award(self):
        for case in self.cases:
            for point in self.questions[case['question_id']]['criteria']:
                reference = self.labels[case['id']]
                reason, anchor = official_explanation(reference, point)
                self.assertIn(reason, ' '.join(reference['commentary'].split()))
                self.assertIn(anchor.lower(), reason.lower())
                wrong = copy.deepcopy(reference)
                wrong['points'][point] = not wrong['points'][point]
                with self.assertRaises(ValueError):
                    official_explanation(wrong, point)

    def test_inference_inputs_are_independent_of_reference_labels_and_explanations(self):
        case = next(c for c in self.cases if c['id'] == '2022-q3-B')
        question = self.questions[case['question_id']]
        messages = point_messages(question, case, 'p6', full_policy=True, acceptance_reader=True)
        other = {**case, 'id': 'arbitrary-id', 'reference_score': 9, 'commentary': 'LEAK_MARKER'}
        self.assertEqual(messages, point_messages(question, other, 'p6', full_policy=True, acceptance_reader=True))
        self.assertIn(case['response'], messages[1]['content'])
        self.assertIn(question['policy'], messages[1]['content'])
        self.assertNotIn('LEAK_MARKER', json.dumps(messages))
        self.assertNotIn(self.labels[case['id']]['commentary'], messages[1]['content'])
        with self.assertRaises(ValueError):
            point_messages(question, case, 'p6', binary_output=True, acceptance_reader=True)

    def test_single_pass_reason_can_precede_the_decision_without_a_review_stage(self):
        result = parse_point('{"reason":"The return criterion permits an incorrect computed value.","awarded":true}')
        self.assertTrue(result['awarded'])


if __name__ == '__main__':
    unittest.main()
