"""Response-level metrics, rubric-point comparisons, and descriptive uncertainty."""

import math
from collections import defaultdict


def wilson(successes, n):
    if not n:
        return None
    z = 1.959963984540054
    p, z2 = successes/n, z*z
    center = (p + z2/(2*n)) / (1 + z2/n)
    half = z * math.sqrt(p*(1-p)/n + z2/(4*n*n)) / (1 + z2/n)
    return [max(0, center-half), min(1, center+half)]


def weighted_kappa(gold, predicted, maximum=9):
    if not gold:
        return None
    n = len(gold)
    observed = sum((a-b)**2 for a, b in zip(gold, predicted))/n
    expected = sum((a-b)**2 for a in gold for b in predicted)/(n*n)
    # The maximum cancels in the ratio of quadratic weights.
    return None if expected == 0 else 1-observed/expected


def metrics(rows):
    n = len(rows)
    if not n:
        return {"n": 0, "exact_agreement": None, "within_one": None, "mae": None,
                "signed_error": None, "quadratic_weighted_kappa": None,
                "exact_wilson_95": None, "point_accuracy": None,
                "point_precision": None, "point_recall": None}
    errors = [r["predicted_score"]-r["reference_score"] for r in rows]
    tp = sum(r["tp"] for r in rows)
    fp = sum(r["fp"] for r in rows)
    fn = sum(r["fn"] for r in rows)
    tn = sum(r["tn"] for r in rows)
    exact = sum(x == 0 for x in errors)
    return {"n": n, "exact_agreement": exact/n, "within_one": sum(abs(x)<=1 for x in errors)/n,
            "mae": sum(abs(x) for x in errors)/n, "signed_error": sum(errors)/n,
            "quadratic_weighted_kappa": weighted_kappa([r["reference_score"] for r in rows], [r["predicted_score"] for r in rows]),
            "exact_wilson_95": wilson(exact, n),
            "point_accuracy": (tp+tn)/(tp+fp+fn+tn),
            "point_precision": tp/(tp+fp) if tp+fp else None,
            "point_recall": tp/(tp+fn) if tp+fn else None,
            "point_confusion": {"tp": tp, "fp": fp, "fn": fn, "tn": tn}}


def evaluate(questions, cases, labels, records, threshold=0.8):
    by_id = {c["id"]: c for c in cases}
    successful = {(r["condition"], r["case_id"]): r for r in records if r["status"] == "ok"}
    rows, failures = [], []
    for record in records:
        if record["status"] != "ok":
            failures.append({"case_id": record["case_id"], "condition": record["condition"], "error": record["error"]})
            continue
        case = by_id[record["case_id"]]
        ref, pred = labels[case["id"]], record["prediction"]
        gold_points = ref["points"]
        mismatches = [k for k in gold_points if pred["points"][k]["awarded"] != gold_points[k]]
        confusion = {"tp": 0, "fp": 0, "fn": 0, "tn": 0}
        for key, g in gold_points.items():
            p = pred["points"][key]["awarded"]
            confusion["tp" if p and g else "fp" if p else "fn" if g else "tn"] += 1
        confidence = min(p["confidence"] for p in pred["points"].values())
        other_name = "ap_policy" if record["condition"] == "rubric_only" else "rubric_only"
        other = successful.get((other_name, case["id"]))
        disagreement = None if not other else any(
            pred["points"][k]["awarded"] != other["prediction"]["points"][k]["awarded"] for k in gold_points)
        reasons = []
        if pred["needs_review"]:
            reasons.append("model flagged unresolved interpretation")
        if confidence < threshold:
            reasons.append(f"minimum self-reported confidence < {threshold}")
        if disagreement:
            reasons.append("prompt conditions disagree on rubric points")
        rows.append({"id": case["id"], "question_id": case["question_id"],
                     "question_title": questions[case["question_id"]]["title"], "split": case["split"],
                     "condition": record["condition"], "reference_score": ref["total_score"],
                     "predicted_score": pred["total_score"], "score_error": pred["total_score"]-ref["total_score"],
                     "mismatched_points": mismatches, "min_confidence": confidence,
                     "prompt_disagreement": disagreement, "defer": bool(reasons), "defer_reasons": reasons,
                     "prediction": pred, "reference_points": gold_points, "reference_commentary": ref["commentary"],
                     "response": case["response"], "source_url": case["source_url"],
                     "source_pages": case["source_pages"], **confusion})
    conditions = sorted({r["condition"] for r in records})
    summaries = {}
    for condition in conditions:
        selected = [r for r in rows if r["condition"] == condition]
        attempted = sum(r["condition"] == condition for r in records)
        accepted = [r for r in selected if not r["defer"]]
        grouped = defaultdict(list)
        for row in selected:
            grouped[row["question_id"]].append(row)
        summaries[condition] = {"all": metrics(selected), "by_question": {k: metrics(v) for k,v in grouped.items()},
                               "failures": sum(r["condition"]==condition for r in failures),
                               "attempted": attempted,
                               "selective": {"coverage": len(accepted)/attempted if attempted else None,
                                             "accepted": metrics(accepted), "heuristic_threshold": threshold},
                               "risk_coverage": [{"threshold": t, "n_accepted": len(a),
                                  "coverage": len(a)/attempted if attempted else None, "metrics": metrics(a)}
                                  for t in (0, .5, .7, .8, .9, 1.0)
                                  for a in [[r for r in selected if r["min_confidence"] >= t]] ]}
    return {"summaries": summaries, "rows": rows, "failures": failures,
            "interpretation_notes": [
                "Pilot on selected public examples; response percentages are not population estimates.",
                "Wilson intervals are descriptive and treat responses as independent; question clustering weakens that assumption.",
                "Rubric decisions within a response are dependent; do not treat them as independent student samples.",
                "Deferral is a fixed, uncalibrated heuristic, not a validated safety or deployment threshold.",
                "Agreement metrics use valid outputs; failed outputs are shown separately and remain unaccepted in coverage denominators.",
                "Risk-coverage table uses confidence alone; selective metrics additionally use review flags and cross-prompt disagreement.",
                ("Evaluation prompts were fixed before inspecting these pilot outputs. Future prompt changes need new held-out data."
                 if cases and all(c["split"] == "evaluation" for c in cases)
                 else "Development outputs may guide changes; do not present development results as held-out evaluation."),
            ]}
