"""Save all registered frozen-test predictions before opening any reference labels."""
import argparse
import json
import os
import sys
import time
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--candidate', type=Path, required=True)
    p.add_argument('--inputs', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--adapter', type=Path)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    os.environ['HF_HUB_OFFLINE'] = os.environ['HF_DATASETS_OFFLINE'] = '1'
    sys.path.insert(0, str(a.project / 'src'))
    from csa_grader.frozen_benchmark import FrozenBenchmark, load_prediction_inputs, file_sha256
    from csa_grader.pointwise import point_messages, parse_point, verify_evidence
    from csa_grader.core import digest
    from grade_pointwise import load_profile
    authorization = FrozenBenchmark(a.project, a.candidate, a.model, a.adapter)
    questions, cases, input_hashes = load_prediction_inputs(a.inputs, authorization)
    # load_profile reads only frozen settings; the JSON is the saved development manifest.
    manifest = authorization.candidate['validation_manifest']
    settings_path = a.output / 'profile.json'
    a.output.mkdir(parents=True, exist_ok=True)
    settings_text = json.dumps(manifest, indent=2) + '\n'
    if settings_path.exists() and settings_path.read_text() != settings_text:
        raise ValueError('Existing run has a different profile')
    settings_path.write_text(settings_text)
    _, profile = load_profile(settings_path)
    if profile['official_rubric_scope'] and any(not q.get('rubric_scopes') for q in questions.values()):
        raise ValueError('Frozen profile requires official scope metadata on all test questions')
    if not profile['compact_contract']:
        raise ValueError('The frozen-test input procedure requires a verified question contract')
    identity = {'role': 'registered frozen published-score test', 'year': 2023,
                'automatic_penalties': profile['automatic_penalties'],
                'candidate_sha256': authorization.freeze_hash, 'input_sha256': input_hashes,
                'case_ids': authorization.case_ids, 'selected_points': None,
                'profile_identity_hash': manifest['identity_hash']}
    run_manifest = a.output / 'manifest.json'
    if run_manifest.exists() and json.loads(run_manifest.read_text()) != identity:
        raise ValueError('Run inputs differ; existing benchmark evidence is immutable')
    run_manifest.write_text(json.dumps(identity, indent=2) + '\n')
    if (a.output / 'prediction_complete.json').exists():
        raise ValueError('Predictions are already sealed; use score_published_test.py')
    if profile['automatic_penalties']:
        from csa_grader.penalties import penalty_tasks
        for case in cases:
            penalty_tasks(questions[case['question_id']], case,
                          compact_contract=profile['compact_contract'], benchmark=authorization)
        scoring_metadata = {qid: {key: q[key] for key in ('criteria', 'rubric_scopes', 'policy')}
                            for qid,q in questions.items()}
        metadata_path = a.output / 'scoring_metadata.json'
        metadata_text = json.dumps(scoring_metadata, indent=2) + '\n'
        if metadata_path.exists() and metadata_path.read_text() != metadata_text:
            raise ValueError('Official penalty metadata changed during prediction')
        metadata_path.write_text(metadata_text)
    from csa_grader.gpu_job import acquire_gpu_lock
    lock = acquire_gpu_lock('registered frozen published-score test')
    import mlx.core as mx
    from mlx_lm import load
    from csa_grader.local_generation import generate_answer
    model, tok = load(str(a.model), adapter_path=str(a.adapter) if a.adapter else None,
                      tokenizer_config={'trust_remote_code': False})
    by_id = {case['id']: case for case in cases}
    prediction_rows = []
    for case_id in authorization.case_ids:
        case = by_id[case_id]
        question = questions[case['question_id']]
        decisions, failures = {}, {}
        for point in question['criteria']:
            path = a.output / 'points' / f'{case_id}-{point}.json'
            path.parent.mkdir(exist_ok=True)
            flags = {key: profile[key] for key in ('evidence_first', 'full_policy', 'code_facts',
                     'normalize_ap_syntax', 'primary_scoring_view', 'compact_contract', 'binary_output', 'control_flow_facts', 'ap_keyword_case')}
            flags['normalize_ap'] = flags.pop('normalize_ap_syntax')
            flags['primary_view'] = flags.pop('primary_scoring_view')
            messages = point_messages(question, case, point, **flags, benchmark=authorization)
            if profile['thinking']:
                messages = [{**m, 'content': m['content'].replace('/no_think', '')} for m in messages]
            if path.exists():
                row = json.loads(path.read_text())
                if row['case_id'] != case_id or row['point'] != point or row['input_hash'] != digest(messages):
                    raise ValueError('Cached point input differs from the frozen request')
            else:
                prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                 enable_thinking=profile['thinking'])
                mx.random.seed(42)
                started = time.monotonic()
                text, metadata = generate_answer(model, tok, prompt, thinking=profile['thinking'],
                        max_tokens=profile['max_tokens'], thinking_budget=profile['thinking_budget'],
                        binary_output=profile['binary_output'],self_review=profile['self_review'],messages=messages)
                answer = text.rsplit('</think>', 1)[-1].strip()
                row = {'case_id': case_id, 'point': point, 'messages': messages,
                       'input_hash': digest(messages), 'generated': text, 'generation_metadata': metadata,
                       'elapsed_seconds': round(time.monotonic() - started, 3)}
                try:
                    if profile['thinking'] and '</think>' not in text:
                        raise ValueError('Reasoning did not finish')
                    prediction = parse_point(answer, binary_output=profile['binary_output'])
                    if profile['evidence_first']:
                        from csa_grader.ap_syntax import scoring_view
                        view = scoring_view(case['response'], question['policy'], keyword_case=profile['ap_keyword_case']) if (profile['normalize_ap_syntax'] or profile['primary_scoring_view']) else None
                        prediction = verify_evidence(prediction, case['response'], normalized_code=view['code'] if view else None)
                    row.update(status='ok', prediction=prediction)
                except (ValueError, TypeError) as error:
                    row.update(status='error', error=str(error))
                path.write_text(json.dumps(row, indent=2) + '\n')
                mx.clear_cache()
            if row['status'] == 'ok':
                decisions[point] = row['prediction']['awarded']
            else:
                failures[point] = row['error']
            print(case_id, point, row['status'], flush=True)
        failed_penalties, penalty_flags, penalty_details = {}, {}, None
        if profile['automatic_penalties']:
            from csa_grader.penalties import generate_penalties, score_with_penalties
            records = generate_penalties(model, tok, question, case, compact_contract=profile['compact_contract'],
                                         store=a.output / 'penalties' / case_id, benchmark=authorization)
            failed_penalties = {key:row['error'] for key,row in records.items() if row['status'] != 'ok'}
            penalty_flags = {key:row['applicable'] for key,row in records.items() if row['status'] == 'ok'}
            if not failures and not failed_penalties:
                penalty_details = score_with_penalties(question, decisions, records)
        complete = not failures and not failed_penalties and len(decisions) == 9
        total = (penalty_details['total_score'] if profile['automatic_penalties'] else sum(decisions.values())) if complete else None
        prediction_rows.append({'id': case_id, 'points': decisions, 'failed_points': failures,
                                'complete': complete, 'predicted_score': total,
                                'penalty': (penalty_details['penalty'] if penalty_details else 0) if complete else None,
                                'penalty_flags': penalty_flags, 'failed_penalties': failed_penalties,
                                'penalty_details': penalty_details})
    predictions = a.output / 'predictions.jsonl'
    predictions.write_text(''.join(json.dumps(row) + '\n' for row in prediction_rows))
    proof = {'candidate_sha256': authorization.freeze_hash, 'input_sha256': input_hashes,
             'predictions_sha256': file_sha256(predictions), 'manifest_sha256': file_sha256(run_manifest),
             'point_sha256': {str(path.relative_to(a.output)): file_sha256(path) for path in sorted((a.output / 'points').glob('*.json'))},
             'reference_labels_opened_by_predictor': False, 'created_at': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}
    if profile['automatic_penalties']:
        proof['penalty_sha256'] = {str(path.relative_to(a.output)): file_sha256(path)
                                  for path in sorted((a.output / 'penalties').rglob('*.json'))}
        proof['scoring_metadata_sha256'] = file_sha256(a.output / 'scoring_metadata.json')
    (a.output / 'prediction_complete.json').write_text(json.dumps(proof, indent=2) + '\n')
    print('All registered predictions saved. Reference labels were not opened.', flush=True)


if __name__ == '__main__':
    main()
