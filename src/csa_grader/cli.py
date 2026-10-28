"""Run and review a frozen local-model scoring experiment."""

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

from .core import (CONDITIONS, PROMPT_VERSION, digest, finalize_prediction, load_dataset, messages_for,
                   output_schema, read_json, validate_prediction, write_json)
from .evaluation import evaluate
from .local_model import MODEL_OPTIONS, Ollama
from .report import write_report

ROOT = Path(__file__).resolve().parents[2]


def run(args):
    questions, all_cases, labels = load_dataset(args.data)
    cases = [c for c in all_cases if c["split"] == args.split]
    if args.limit:
        cases = cases[:args.limit]
    if not cases:
        raise ValueError("No cases selected")
    conditions = list(dict.fromkeys(args.condition or CONDITIONS))
    client = Ollama(args.url)
    model_info = client.describe(args.model)
    identity = {"model_name": args.model, "model_digest": model_info["model"]["digest"],
                "runtime_version": model_info["runtime"], "split": args.split,
                "prompt_version": PROMPT_VERSION, "conditions": conditions, "seed": args.seed,
                "settings": {**MODEL_OPTIONS, "think": False},
                "case_ids": [c["id"] for c in cases],
                "dataset_hash": digest({"questions": questions, "responses": all_cases, "references": labels}),
                "prompt_hashes": {f'{condition}:{c["id"]}': digest(messages_for(questions[c["question_id"]], c, condition)) for condition in conditions for c in cases}}
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    manifest_path = output / "manifest.json"
    if manifest_path.exists():
        manifest = read_json(manifest_path)
        if manifest["identity_hash"] != digest(identity):
            raise ValueError("This output directory belongs to different inputs/settings. Choose a new --output directory.")
    else:
        manifest = {**identity, "identity_hash": digest(identity), "created_at": datetime.now(timezone.utc).isoformat(),
                    "model_info": model_info, "python": platform.python_version(),
                    "platform": platform.platform(), "local_endpoint": args.url,
                    "reference_access": "Labels used only after predictions, never in model requests.",
                    "study": "rubric_only vs AP general-policy prompt ablation; both receive question-specific criteria"}
        write_json(manifest_path, manifest)
    records = []
    for condition in conditions:
        for case in cases:
            q = questions[case["question_id"]]
            prompt = messages_for(q, case, condition)
            key = digest({"model": identity["model_digest"], "runtime": identity["runtime_version"],
                          "messages": prompt, "schema": output_schema(q), "seed": args.seed,
                          "settings": identity["settings"]})
            path = output / "predictions" / f'{condition}-{case["id"]}.json'
            if path.exists():
                previous = read_json(path)
                if previous.get("cache_key") == key and previous.get("status") == "ok":
                    validate_prediction(previous["prediction"], q)
                    records.append(previous)
                    print(f'cached {condition} {case["id"]}', flush=True)
                    continue
            record = {"case_id": case["id"], "condition": condition, "cache_key": key,
                      "prompt_hash": digest(prompt), "model_digest": identity["model_digest"],
                      "timestamp": datetime.now(timezone.utc).isoformat()}
            write_json(output / "requests" / f'{condition}-{case["id"]}.json', {"messages": prompt, "schema": output_schema(q)})
            try:
                pred, raw, elapsed = client.grade(args.model, prompt, output_schema(q), args.seed)
                write_json(output / "raw" / f'{condition}-{case["id"]}.json', raw)
                pred = finalize_prediction(pred, q)
                record.update(status="ok", prediction=pred, elapsed_seconds=elapsed,
                              prompt_tokens=raw.get("prompt_eval_count"), output_tokens=raw.get("eval_count"))
                print(f'graded {condition} {case["id"]}: {pred["total_score"]}/9 ({elapsed:.1f}s)', flush=True)
            except (ValueError, RuntimeError, OSError) as exc:
                if hasattr(exc, "response"):
                    write_json(output / "raw" / f'{condition}-{case["id"]}.json', exc.response)
                record.update(status="error", error=str(exc))
                print(f'FAILED {condition} {case["id"]}: {exc}', file=sys.stderr, flush=True)
            write_json(path, record)
            records.append(record)
    result = evaluate(questions, cases, labels, records, args.review_threshold)
    write_report(result, manifest, output)
    print(json.dumps({"output": str(output.resolve()), "summaries": {
        k: {"all": v["all"], "failures": v["failures"], "review_coverage": v["selective"]["coverage"]}
        for k,v in result["summaries"].items()}}, indent=2))
    return 1 if result["failures"] else 0


def main(argv=None):
    parser = argparse.ArgumentParser(description="AP CSA local-model grading pilot")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("validate", help="Validate corpus, scores, and split boundaries")
    p.add_argument("--data", type=Path, default=ROOT / "data/processed")
    p = sub.add_parser("run", help="Run/resume local inference and write the review report")
    p.add_argument("--data", type=Path, default=ROOT / "data/processed")
    p.add_argument("--split", choices=("development", "evaluation"), required=True)
    p.add_argument("--condition", action="append", choices=CONDITIONS)
    p.add_argument("--model", default="qwen3:4b")
    p.add_argument("--url", default="http://127.0.0.1:11435")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--limit", type=int)
    p.add_argument("--review-threshold", type=float, default=0.8)
    p = sub.add_parser("report", help="Rebuild a report from existing predictions without model calls")
    p.add_argument("run_dir", type=Path)
    p.add_argument("--data", type=Path, default=ROOT / "data/processed")
    p.add_argument("--review-threshold", type=float, default=0.8)
    p = sub.add_parser("grade", help="Grade your own response to one supported released FRQ")
    p.add_argument("--data", type=Path, default=ROOT / "data/processed")
    p.add_argument("--question", required=True, help="2025-q1 through 2025-q4")
    p.add_argument("--response", type=Path, required=True, help="UTF-8 Java response file, including all question parts")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--condition", choices=CONDITIONS, default="ap_policy")
    p.add_argument("--model", default="qwen3:4b")
    p.add_argument("--url", default="http://127.0.0.1:11435")
    p.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)
    try:
        if getattr(args, "limit", None) is not None and args.limit < 1:
            raise ValueError("--limit must be positive")
        if not 0 <= getattr(args, "review_threshold", 0.8) <= 1:
            raise ValueError("--review-threshold must be between zero and one")
        if args.command == "validate":
            questions, cases, labels = load_dataset(args.data)
            print(json.dumps({"questions": len(questions), "responses": len(cases), "reference_labels": len(labels), "valid": True}))
        elif args.command == "run":
            return run(args)
        elif args.command == "grade":
            questions, _, _ = load_dataset(args.data)
            if args.question not in questions:
                raise ValueError("Unknown released question. Choose 2025-q1, 2025-q2, 2025-q3, or 2025-q4.")
            code = args.response.read_text()
            if not code.strip() or len(code) > 25000:
                raise ValueError("Provide a non-empty Java response of at most 25,000 characters")
            if args.output.exists() or args.output.with_suffix(".raw.json").exists():
                raise ValueError("Output already exists; choose another path to preserve earlier grades")
            q = questions[args.question]
            prompt = messages_for(q, {"response": code}, args.condition)
            client = Ollama(args.url)
            info = client.describe(args.model)
            pred, raw, elapsed = client.grade(args.model, prompt, output_schema(q), args.seed)
            pred = finalize_prediction(pred, q)
            write_json(args.output, {"question_id": args.question, "model": args.model, "model_info": info,
                       "prompt_hash": digest(prompt), "response_hash": digest(code), "prompt_version": PROMPT_VERSION,
                       "elapsed_seconds": elapsed, "prediction": pred,
                       "usage": "Research practice feedback only; review rubric decisions before relying on a score."})
            write_json(args.output.with_suffix(".raw.json"), raw)
            print(json.dumps({"score": pred["total_score"], "max_score": q["max_score"], "needs_review": pred["needs_review"],
                              "output": str(args.output.resolve())}, indent=2))
        else:
            manifest = read_json(args.run_dir / "manifest.json")
            questions, cases, labels = load_dataset(args.data)
            if digest({"questions": questions, "responses": cases, "references": labels}) != manifest["dataset_hash"]:
                raise ValueError("Dataset changed since this run; refusing mismatched evaluation")
            records = [read_json(p) for p in sorted((args.run_dir / "predictions").glob("*.json"))]
            expected = {(condition, cid) for condition in manifest["conditions"] for cid in manifest["case_ids"]}
            found = {(r["condition"], r["case_id"]) for r in records}
            if found != expected or len(found) != len(records):
                raise ValueError("Incomplete or duplicate prediction records")
            selected = [c for c in cases if c["id"] in manifest["case_ids"]]
            for r in records:
                if r["status"] == "ok":
                    validate_prediction(r["prediction"], questions[next(c for c in cases if c["id"]==r["case_id"])["question_id"]])
            write_report(evaluate(questions, selected, labels, records, args.review_threshold), manifest, args.run_dir)
            print(str((args.run_dir / "index.html").resolve()))
    except (ValueError, RuntimeError, OSError, KeyError) as exc:
        parser.exit(2, f"Error: {exc}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
