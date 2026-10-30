"""Evaluate six known criterion decisions; never report them as six exam scores."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--spec', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--adapter', type=Path)
    parser.add_argument('--binary-output', action='store_true')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.project.resolve()
    os.environ['HF_HUB_OFFLINE'] = os.environ['HF_DATASETS_OFFLINE'] = '1'
    sys.path.insert(0, str(root / 'src'))
    from csa_grader.core import load_dataset, digest
    from csa_grader.pointwise import point_messages, parse_point
    from csa_grader.frozen_benchmark import inference_sources, file_sha256
    from csa_grader.gpu_job import acquire_gpu_lock
    from csa_grader.local_generation import generate_answer
    spec = json.loads((root / args.spec).read_text())
    questions, cases, labels = load_dataset(root / 'data/rubric-only-2022-v1')
    cases = {case['id']: case for case in cases}
    if len(spec['cases']) != 6:
        raise ValueError('The preregistered diagnostic requires all six points')
    if args.output.exists():
        raise ValueError('Use a fresh learning-check output directory')
    requests = {}
    for item in spec['cases']:
        cid, point = item['case_id'], item['point']
        if labels[cid]['points'][point] != item['official_awarded']:
            raise ValueError('The gate must match its explicit official source award')
        case = cases[cid]
        requests[f'{cid}-{point}'] = point_messages(questions[case['question_id']], case, point,
                                                  full_policy=True, binary_output=args.binary_output, acceptance_reader=not args.binary_output)
    args.output.mkdir(parents=True)
    manifest = {'role': 'Six known single-criterion learning checks; not six FRQs or independent exam accuracy.',
                'spec_sha256': file_sha256(root / args.spec), 'inference_sources': inference_sources(root),
                'gate_evaluator_sha256': file_sha256(Path(__file__)),
                'adapter_sha256': file_sha256(args.adapter / 'adapters.safetensors') if args.adapter else None,
                'model_manifest': json.loads((args.model / 'download-manifest.json').read_text()),
                'input_hashes': {key: digest(value) for key, value in requests.items()},
                'temperature': 0, 'seed': 42, 'max_tokens': 1 if args.binary_output else 384, 'full_policy': True,
                'binary_output': args.binary_output, 'acceptance_reader': not args.binary_output}
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    lock = acquire_gpu_lock('six-point learning diagnostic')
    import mlx.core as mx
    from mlx_lm import load
    model, tokenizer = load(str(args.model), adapter_path=str(args.adapter) if args.adapter else None, tokenizer_config={'trust_remote_code': False})
    results = []
    for item in spec['cases']:
        key = f'{item["case_id"]}-{item["point"]}'
        messages = requests[key]
        mx.random.seed(42)
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        started = time.monotonic()
        raw, metadata = generate_answer(model, tokenizer, prompt, max_tokens=1 if args.binary_output else 384, binary_output=args.binary_output, messages=messages)
        answer = raw.rsplit('</think>', 1)[-1].strip() if '</think>' in raw else raw
        row = {'case_id': item['case_id'], 'point': item['point'], 'messages': messages,
               'input_hash': digest(messages), 'generated': raw, 'raw': answer, 'generation_metadata': metadata,
               'elapsed_seconds': time.monotonic() - started, 'official_awarded': item['official_awarded']}
        try:
            prediction = parse_point(answer, binary_output=args.binary_output)
            row.update(status='ok', prediction=prediction, correct=prediction['awarded'] == item['official_awarded'])
        except (ValueError, TypeError) as error:
            row.update(status='error', error=str(error), correct=False)
        (args.output / (key + '.json')).write_text(json.dumps(row, indent=2) + '\n')
        results.append(row)
        print(key, row['status'], row['correct'], flush=True)
        mx.clear_cache()
    metrics = {'role': manifest['role'], 'attempted_point_decisions': 6,
               'correct_point_decisions': sum(row['correct'] for row in results),
               'invalid_point_decisions': sum(row['status'] != 'ok' for row in results),
               'pass_requires': 6, 'passed': all(row['correct'] for row in results),
               'decisions': [{key: row.get(key) for key in ['case_id', 'point', 'status', 'prediction', 'official_awarded', 'correct']} for row in results]}
    (args.output / 'metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == '__main__':
    main()
