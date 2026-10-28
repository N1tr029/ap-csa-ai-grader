import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from csa_grader.core import finalize_prediction, load_dataset, messages_for, validate_prediction
from csa_grader.evaluation import evaluate, metrics, weighted_kappa, wilson
from csa_grader.local_model import ModelOutputError, Ollama
from csa_grader.report import write_report


def valid_prediction():
    return {"points": {f"p{i}": {"awarded": True, "confidence": .95, "reason": "criterion supported"} for i in range(1, 10)},
            "penalty": 0, "penalty_reason": "", "total_score": 9, "needs_review": False, "review_reason": ""}


class StudyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.questions, cls.cases, cls.labels = load_dataset(ROOT / "data/processed")

    def test_reference_labels_and_published_totals(self):
        expected = {"2025-q1-A": 8, "2025-q1-B": 5, "2025-q1-C": 4,
                    "2025-q2-A": 7, "2025-q2-B": 6, "2025-q2-C": 3,
                    "2025-q3-A": 7, "2025-q3-B": 6, "2025-q3-C": 3,
                    "2025-q4-A": 8, "2025-q4-B": 5, "2025-q4-C": 2}
        self.assertEqual({k:v["total_score"] for k,v in self.labels.items()}, expected)
        self.assertFalse(self.labels["2025-q4-A"]["points"]["p3"])
        self.assertTrue(self.labels["2025-q4-A"]["points"]["p4"])

    def test_no_question_family_crosses_splits(self):
        dev = {c["question_id"] for c in self.cases if c["split"] == "development"}
        evaluation = {c["question_id"] for c in self.cases if c["split"] == "evaluation"}
        self.assertFalse(dev & evaluation)
        self.assertEqual(len([c for c in self.cases if c["split"] == "evaluation"]), 9)

    def test_no_reference_labels_in_model_payload(self):
        case = self.cases[0]
        q = self.questions[case["question_id"]]
        payload = messages_for(q, case, "ap_policy")[1]["content"]
        self.assertIn(case["response"], payload)
        self.assertNotIn("Sample:", case["response"])
        self.assertNotIn("Score:", case["response"])
        self.assertNotIn(self.labels[case["id"]]["commentary"], payload)

    def test_prompt_ablation_keeps_question_and_response_constant(self):
        c = self.cases[0]
        q = self.questions[c["question_id"]]
        a = messages_for(q, c, "rubric_only")[1]["content"]
        b = messages_for(q, c, "ap_policy")[1]["content"]
        self.assertEqual(a, b.replace("GENERAL AP SCORING POLICY\n" + q["policy"] + "\n\n", ""))

    def test_score_is_computed_from_points(self):
        q = self.questions[self.cases[0]["question_id"]]
        raw = valid_prediction()
        raw.pop("total_score")
        raw["points"]["p1"]["awarded"] = False
        self.assertEqual(finalize_prediction(raw, q)["total_score"], 8)

    def test_model_output_must_be_consistent_and_typed(self):
        q = self.questions[self.cases[0]["question_id"]]
        validate_prediction(valid_prediction(), q)
        for field, value in (("total_score", 8), ("total_score", True), ("penalty", -1)):
            p = valid_prediction()
            p[field] = value
            with self.assertRaises(ValueError):
                validate_prediction(p, q)
        p = valid_prediction()
        p["points"]["p1"]["awarded"] = "false"
        with self.assertRaises(ValueError):
            validate_prediction(p, q)
        p = valid_prediction()
        p["points"]["p1"]["confidence"] = float("nan")
        with self.assertRaises(ValueError):
            validate_prediction(p, q)

    def test_no_remote_or_redirected_inference(self):
        for url in ("https://api.openai.com", "http://example.com", "http://127.0.0.1@evil.com", "http://127.0.0.1/api/chat"):
            with self.assertRaises(ValueError):
                Ollama(url)

    def test_metric_edge_cases(self):
        self.assertEqual(weighted_kappa([0,9], [0,9]), 1)
        self.assertEqual(weighted_kappa([0,9], [0,0]), 0)
        self.assertIsNone(weighted_kappa([5,5], [5,5]))
        self.assertIsNone(metrics([])["exact_agreement"])
        self.assertIsNone(wilson(0,0))
        lower, upper = wilson(0,3)
        self.assertAlmostEqual(lower, 0)
        self.assertGreater(upper, .5)

    def test_truncated_and_malformed_model_outputs_keep_raw_evidence(self):
        client = Ollama()
        for response in ({"done": True, "done_reason": "length", "message": {"content": "{"}},
                         {"done": True, "done_reason": "stop", "message": {"content": "broken JSON"}}):
            client.request = lambda route, payload, r=response: r
            with self.assertRaises(ModelOutputError) as caught:
                client.grade("test-model", [], {})
            self.assertEqual(caught.exception.response, response)

    def test_total_agreement_can_hide_point_errors(self):
        c = self.cases[0]
        ref = self.labels[c["id"]]
        p = valid_prediction()
        for k,v in ref["points"].items():
            p["points"][k]["awarded"] = v
        p["total_score"] = ref["total_score"]
        p["points"]["p1"]["awarded"] = False
        p["points"]["p8"]["awarded"] = True
        records = [{"condition": "ap_policy", "case_id": c["id"], "status": "ok", "prediction": p}]
        result = evaluate(self.questions, [c], self.labels, records)
        m = result["summaries"]["ap_policy"]["all"]
        self.assertEqual(m["exact_agreement"], 1)
        self.assertAlmostEqual(m["point_accuracy"], 7/9)

    def test_empty_accepted_set_and_failures_are_reported(self):
        c = self.cases[0]
        p = valid_prediction()
        p["needs_review"], p["review_reason"] = True, "ambiguous"
        records = [{"condition": "ap_policy", "case_id": c["id"], "status": "ok", "prediction": p},
                   {"condition": "rubric_only", "case_id": c["id"], "status": "error", "error": "truncated"}]
        result = evaluate(self.questions, [c], self.labels, records)
        self.assertEqual(result["summaries"]["ap_policy"]["selective"]["coverage"], 0)
        self.assertIsNone(result["summaries"]["ap_policy"]["selective"]["accepted"]["exact_agreement"])
        self.assertEqual(result["summaries"]["rubric_only"]["failures"], 1)

    def test_student_code_is_escaped_in_html(self):
        c = copy.deepcopy(self.cases[0])
        c["response"] = '<script>alert("bad")</script>'
        records = [{"condition": "ap_policy", "case_id": c["id"], "status": "ok", "prediction": valid_prediction()}]
        result = evaluate(self.questions, [c], self.labels, records)
        with tempfile.TemporaryDirectory() as folder:
            write_report(result, {"model_name": "test", "split": "test", "prompt_version": "test"}, folder)
            page = Path(folder, "index.html").read_text()
            self.assertNotIn('<script>alert("bad")</script>', page)
            self.assertIn("&lt;script&gt;", page)


if __name__ == "__main__":
    unittest.main()
