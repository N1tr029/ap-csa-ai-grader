"""Automatic grading with the same profile used by a local evaluation."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

PROFILE_FLAGS = ('automatic_penalties', 'ap_keyword_case', 'official_rubric_scope', 'control_flow_facts', 'self_review', 'binary_output', 'thinking', 'evidence_first', 'full_policy', 'code_facts',
                 'normalize_ap_syntax', 'primary_scoring_view', 'compact_contract')


def load_profile(path):
    """Read inference settings only; labels and example responses are never loaded."""
    manifest = json.loads(path.read_text())
    if manifest.get('generation_policy') is not None:
        from csa_grader.frozen_benchmark import generation_policy
        if manifest['generation_policy'] != generation_policy(manifest.get('binary_output', False),manifest.get('self_review', False),manifest.get('automatic_penalties', False)):
            raise ValueError('Unsupported generation policy')
    if manifest.get('selected_points'):
        raise ValueError('A partial-point probe is not a full grading profile')
    if any(type(manifest.get(key, False)) is not bool for key in PROFILE_FLAGS):
        raise ValueError('Profile flags must be booleans')
    if manifest.get('seed_scope') not in (None, 'reset before each point'):
        raise ValueError('Unsupported evaluation seed policy')
    if manifest.get('thinking') and manifest.get('seed_scope') != 'reset before each point':
        raise ValueError('Rerun this older stochastic profile with per-point seeds')
    profile = {key: manifest.get(key, False) for key in PROFILE_FLAGS}
    profile['max_tokens'] = manifest['max_tokens']
    profile['thinking_budget'] = manifest.get('thinking_budget')
    if profile['thinking_budget'] is not None and (not profile['thinking'] or not 32 <= profile['thinking_budget'] <= 4096):
        raise ValueError('Invalid profile reasoning budget')
    if not 1 <= profile['max_tokens'] <= 8192:
        raise ValueError('Invalid profile output limit')
    if profile['binary_output'] and (profile['max_tokens'] != 1 or profile['evidence_first'] or (profile['thinking'] and profile['thinking_budget'] is None)):
        raise ValueError('Invalid binary grading profile')
    if profile['self_review'] and (not profile['evidence_first'] or profile['binary_output'] or profile['thinking']):
        raise ValueError('Self-review requires non-thinking evidence-first JSON output')
    if profile['automatic_penalties'] and (not profile['binary_output'] or profile['thinking']):
        raise ValueError('Automatic penalties require a deterministic binary point profile')
    if profile['ap_keyword_case'] and not profile['primary_scoring_view']:
        raise ValueError('Keyword-case handling requires the primary AP scoring view')
    return manifest, profile


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--data', type=Path)
    p.add_argument('--contracts', type=Path)
    p.add_argument('--profile', type=Path, help='Saved evaluation manifest.json with inference settings')
    p.add_argument('--question', required=True)
    p.add_argument('--response', type=Path, required=True)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--adapter', type=Path)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    os.environ['HF_HUB_OFFLINE'] = '1'
    os.environ['HF_DATASETS_OFFLINE'] = '1'
    sys.path.insert(0, str(a.project / 'src'))
    from csa_grader.core import load_dataset, digest
    from csa_grader.pointwise import (point_messages, parse_point, verify_evidence,
                                      ensure_development_year, VERSION)
    questions, _, _ = load_dataset(a.data or a.project / 'data/processed')
    if a.question not in questions:
        raise ValueError('Unknown supported question')
    q = questions[a.question]
    ensure_development_year(q)
    code = a.response.read_text()
    if not code.strip() or len(code) > 25000:
        raise ValueError('Provide 1-25000 characters of Java')
    if a.output.exists():
        raise ValueError('Choose a new output path to preserve earlier grades')
    model_manifest = json.loads((a.model / 'download-manifest.json').read_text())
    adapter_hash = (hashlib.sha256((a.adapter / 'adapters.safetensors').read_bytes()).hexdigest()
                    if a.adapter else None)
    source_manifest = None
    profile = {key: False for key in PROFILE_FLAGS}
    profile['max_tokens'] = 256
    profile['thinking_budget'] = None
    if a.profile:
        source_manifest, profile = load_profile(a.profile)
        if source_manifest['model_manifest'] != model_manifest or source_manifest['adapter_sha256'] != adapter_hash:
            raise ValueError('Profile belongs to a different model or adapter')
        if source_manifest['version'] != VERSION:
            raise ValueError('Profile belongs to a different prompt version')
    if profile['compact_contract']:
        if not a.contracts:
            raise ValueError('This profile requires --contracts with the evaluated question contracts')
        from csa_grader.pointwise import apply_question_contracts
        q = apply_question_contracts({a.question: q}, json.loads(a.contracts.read_text()))[a.question]
    elif a.contracts:
        raise ValueError('Choose a profile that used compact contracts')
    if profile['official_rubric_scope'] and not q.get('rubric_scopes'):
        raise ValueError('This profile requires official scope metadata for every rubric point')
    # Check profile inputs before spending time loading the local model.
    messages_by_point = {}
    for point in q['criteria']:
        messages = point_messages(q, {'response': code}, point,
                                  evidence_first=profile['evidence_first'],
                                  full_policy=profile['full_policy'],
                                  code_facts=profile['code_facts'],
                                  normalize_ap=profile['normalize_ap_syntax'],
                                  primary_view=profile['primary_scoring_view'],
                                  compact_contract=profile['compact_contract'], binary_output=profile['binary_output'], control_flow_facts=profile['control_flow_facts'], ap_keyword_case=profile['ap_keyword_case'])
        if profile['thinking']:
            messages = [{**m, 'content': m['content'].replace('/no_think', '')} for m in messages]
        messages_by_point[point] = messages
    if profile['automatic_penalties']:
        from csa_grader.penalties import penalty_tasks
        penalty_tasks(q, {'response': code}, compact_contract=profile['compact_contract'])
    from csa_grader.gpu_job import acquire_gpu_lock
    gpu_lock = acquire_gpu_lock('automatic inference')
    import mlx.core as mx
    from mlx_lm import load
    from csa_grader.local_generation import generate_answer
    model, tok = load(str(a.model), adapter_path=str(a.adapter) if a.adapter else None,
                      tokenizer_config={'trust_remote_code': False})
    points, raw, failures = {}, {}, {}
    begin = time.monotonic()
    for point, messages in messages_by_point.items():
        mx.random.seed(42)
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=profile['thinking'])
        text, generation_metadata = generate_answer(model, tok, prompt, thinking=profile['thinking'],
                                                   max_tokens=profile['max_tokens'], thinking_budget=profile['thinking_budget'], binary_output=profile['binary_output'],self_review=profile['self_review'],messages=messages)
        answer = text.rsplit('</think>', 1)[-1].strip() if '</think>' in text else text
        raw[point] = {'input_hash': digest(messages), 'messages': messages, 'output': text, 'generation_metadata': generation_metadata}
        try:
            if profile['thinking'] and '</think>' not in text:
                raise ValueError('Reasoning did not finish before the output limit')
            prediction = parse_point(answer, binary_output=profile['binary_output'])
            if profile['evidence_first']:
                from csa_grader.ap_syntax import scoring_view
                view = scoring_view(code, q['policy'], keyword_case=profile['ap_keyword_case']) if profile['normalize_ap_syntax'] or profile['primary_scoring_view'] else None
                prediction = verify_evidence(prediction, code, normalized_code=view['code'] if view else None)
            points[point] = prediction
        except (ValueError, TypeError) as exc:
            failures[point] = str(exc)
        print(point, points.get(point, {}).get('awarded', 'invalid: automatic scoring failed'), flush=True)
        mx.clear_cache()
    penalty_records, penalty_failures, score = {}, {}, None
    if profile['automatic_penalties']:
        from csa_grader.penalties import generate_penalties, score_with_penalties
        penalty_records = generate_penalties(model, tok, q, {'response': code}, compact_contract=profile['compact_contract'])
        penalty_failures = {key: row['error'] for key, row in penalty_records.items() if row['status'] != 'ok'}
        if not failures and not penalty_failures:
            score = score_with_penalties(q, {p: row['awarded'] for p,row in points.items()}, penalty_records)
    elif not failures:
        total = sum(row['awarded'] for row in points.values())
        score = {'rubric_total': total, 'penalty': 0, 'total_score': total}
    result = {
        'question_id': a.question, 'version': VERSION, 'model_manifest': model_manifest,
        'adapter_sha256': adapter_hash, 'response_hash': digest(code), 'profile': profile,
        'profile_identity_hash': source_manifest.get('identity_hash') if source_manifest else None,
        'points': points, 'rubric_total': sum(x['awarded'] for x in points.values()) if not failures else None,
        'max_rubric_points': len(q['criteria']), 'scoring_mode': 'automatic',
        'status': 'incomplete' if failures or penalty_failures else 'complete',
        'benchmark_target_exact_agreement': .90,
        'penalty_assessment': 'automatic' if profile['automatic_penalties'] else 'fixed_zero_point_only_profile',
        'score': score, 'total_score': score['total_score'] if score else None,
        'failed_points': failures, 'failed_penalties': penalty_failures, 'raw_penalties': penalty_records,
        'elapsed_seconds': round(time.monotonic() - begin, 3), 'raw': raw,
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'rubric_total': result['rubric_total'], 'total_score': result['total_score'], 'status': result['status'],
                      'output': str(a.output)}, indent=2))


if __name__ == '__main__':
    main()
