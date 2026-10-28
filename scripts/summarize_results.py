#!/usr/bin/env python3
"""Generate a measured findings brief and class-survey entry from saved outputs."""

import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path)
    parser.add_argument("--output", type=Path, default=Path("reports"))
    args = parser.parse_args()
    data = json.loads((args.run_dir / "metrics.json").read_text())
    rows = json.loads((args.run_dir / "case_analysis.json").read_text())
    manifest = json.loads((args.run_dir / "manifest.json").read_text())
    n = len(manifest["case_ids"])
    output = {"run": str(args.run_dir), "model": manifest["model_name"],
              "model_digest": manifest["model_digest"], "prompt_version": manifest["prompt_version"],
              "split": manifest["split"], "n_responses": n, "conditions": {}, "limitations": data["interpretation_notes"]}
    text = ["AP CSA AI Grader: measured pilot findings", "", f"Model: {manifest['model_name']}",
            f"Prompt version: {manifest['prompt_version']} | Split: {manifest['split']} | Responses: {n}",
            "Reference: official 2025 College Board scored samples and point-by-point commentary.",
            "Development: Q1 only. Evaluation: Q2-Q4; all three samples per question.",
            "", "RESULTS"]
    for condition, summary in data["summaries"].items():
        m = summary["all"]
        group = [r for r in rows if r["condition"] == condition]
        exact = sum(r["score_error"] == 0 for r in group)
        within_one = sum(abs(r["score_error"]) <= 1 for r in group)
        unflagged = [r for r in group if not r["defer"]]
        accepted_wrong = sum(r["score_error"] != 0 for r in unflagged)
        entry = {"metrics": m, "exact_count": exact, "within_one_count": within_one,
                 "valid_outputs": len(group), "attempted": summary["attempted"], "failed_outputs": summary["failures"],
                 "unflagged_count": len(unflagged), "unflagged_wrong_scores": accepted_wrong,
                 "matching_total_with_wrong_points": [r["id"] for r in group if r["score_error"]==0 and r["mismatched_points"]],
                 "largest_score_disagreements": [{"id": r["id"], "reference": r["reference_score"],
                      "model": r["predicted_score"], "wrong_points": r["mismatched_points"]}
                      for r in sorted(group, key=lambda r:abs(r["score_error"]), reverse=True)[:3]]}
        output["conditions"][condition] = entry
        mae = "undefined" if m["mae"] is None else f'{m["mae"]:.3f}'
        accuracy = "undefined" if m["point_accuracy"] is None else f'{100*m["point_accuracy"]:.1f}%'
        text += [f"{condition}: {exact}/{len(group)} exact scores, {within_one}/{len(group)} within one point; "
                 f"MAE {mae}/9; rubric-point accuracy {accuracy}; {summary['failures']} failed outputs.",
                 f"Unflagged by the fixed review heuristic: {len(unflagged)}/{summary['attempted']}; "
                 f"of those, {accepted_wrong} have an incorrect total score."]
    primary = output["conditions"].get("ap_policy", {})
    if primary:
        exact = primary["exact_count"]
        output["draft_thesis"] = (
            f"For rubric-based scoring of released 2025 AP CSA responses, local {manifest['model_name']} "
            f"with explicit AP scoring policy matched {exact} of {primary['valid_outputs']} valid held-out "
            f"reference totals in a selected {n}-response pilot. This experiment does not establish "
            "reliable automatic grading or a validated deferral threshold.")
        output["class_survey_entry"] = {
            "domain": "Education / AP CSA rubric-based Java grading",
            "intended_use": "Assist human rubric review; not official AP scoring",
            "method": f"Frozen local {manifest['model_name']} structured rubric-point predictions",
            "baseline": "Same model with question-specific rubric only; human scores are the reference standard",
            "evidence": f"{n} published scored responses across 2025 Q2-Q4; 3 Q1 development responses separate",
            "metrics": "Exact and within-one score agreement, MAE, point precision/recall/accuracy, quadratic weighted kappa, review coverage",
            "transfer_examined": "Development on Q1; evaluation on other 2025 question families. No controlled syntax-invariance experiment yet.",
            "shared_question": "When does plausible AI output hide unsupported or incorrect individual decisions?",
            "limitation": "Small selected public sample; no population reliability or calibrated confidence claim",
            "next_test": "Independently labeled fresh responses and controlled no-penalty syntax variants; test per-criterion prompting on a fresh holdout"}
        text += ["", "DRAFT THESIS", output["draft_thesis"], "", "CLASS SURVEY CONNECTION",
                 output["class_survey_entry"]["shared_question"]]
    text += ["", "LIMITATIONS"] + ["- " + note for note in data["interpretation_notes"]]
    text += ["", "NEXT TEST", "Independently verify source extraction and labels. Add new held-out responses and controlled syntax variants.",
             "Compare all-points-at-once prompting with one-criterion-at-a-time prompting under a fixed model and compute budget.",
             "Treat any prompt modified using this pilot as development for the next experiment."]
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "pilot_summary.json").write_text(json.dumps(output, indent=2) + "\n")
    (args.output / "pilot_findings.txt").write_text("\n".join(text) + "\n")
    print("\n".join(text[:14]))


if __name__ == "__main__":
    main()
