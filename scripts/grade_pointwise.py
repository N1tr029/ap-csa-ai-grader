"""Teacher-review grading with the same profile used by a local evaluation."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

PROFILE_FLAGS = ('thinking', 'evidence_first', 'full_policy', 'code_facts',
                 'normalize_ap_syntax', 'primary_scoring_view', 'compact_contract')


def load_profile(path):
    """Read inference settings only; labels and example responses are never loaded."""
    manifest = json.loads(path.read_text())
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
    if not 1 <= profile['max_tokens'] <= 8192:
        raise ValueError('Invalid profile output limit')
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
    if a.profile:
        source_manifest, profile = load_profile(a.profile)
        if source_manifest['model_manifest'] != model_manifest or source_manifest['adapter_sha256'] != adapter_hash:
            raise ValueError('Profile belongs to a different model or adapter')
        if source_manifest['version'] != VERSION:
            raise ValueError('Profile belongs to a different prompt version')
    if profile['compact_contract']:
        if not a.contracts:
            raise ValueError('This profile requires --contracts with the evaluated question contracts')
        contract = json.loads(a.contracts.read_text())['questions'][a.question]
        if contract['year'] != q['year']:
            raise ValueError('Contract year differs from the question')
        q = {**q, 'compact_contract': contract['contract']}
    elif a.contracts:
        raise ValueError('Choose a profile that used compact contracts')
    # Check profile inputs before spending time loading the local model.
    messages_by_point = {}
    for point in q['criteria']:
        messages = point_messages(q, {'response': code}, point,
                                  evidence_first=profile['evidence_first'],
                                  full_policy=profile['full_policy'],
                                  code_facts=profile['code_facts'],
                                  normalize_ap=profile['normalize_ap_syntax'],
                                  primary_view=profile['primary_scoring_view'],
                                  compact_contract=profile['compact_contract'])
        if profile['thinking']:
            messages = [{**m, 'content': m['content'].replace('/no_think', '')} for m in messages]
        messages_by_point[point] = messages
    from csa_grader.gpu_job import acquire_gpu_lock
    gpu_lock = acquire_gpu_lock('teacher-review inference')
    import mlx.core as mx
    from mlx_lm import load, generate
    from mlx_lm.sample_utils import make_sampler
    model, tok = load(str(a.model), adapter_path=str(a.adapter) if a.adapter else None,
                      tokenizer_config={'trust_remote_code': False})
    points, raw, failures = {}, {}, {}
    begin = time.monotonic()
    for point, messages in messages_by_point.items():
        mx.random.seed(42)
        prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                         enable_thinking=profile['thinking'])
        sampler = (make_sampler(temp=.6, top_p=.95, top_k=20) if profile['thinking']
                   else make_sampler(temp=0))
        text = generate(model, tok, prompt=prompt, max_tokens=profile['max_tokens'], sampler=sampler, verbose=False)
        answer = text.rsplit('</think>', 1)[-1].strip() if '</think>' in text else text
        raw[point] = {'input_hash': digest(messages), 'messages': messages, 'output': text}
        try:
            if profile['thinking'] and '</think>' not in text:
                raise ValueError('Reasoning did not finish before the output limit')
            prediction = parse_point(answer)
            if profile['evidence_first']:
                from csa_grader.ap_syntax import scoring_view
                view = scoring_view(code, q['policy']) if profile['normalize_ap_syntax'] or profile['primary_scoring_view'] else None
                prediction = verify_evidence(prediction, code, normalized_code=view['code'] if view else None)
            points[point] = prediction
        except (ValueError, TypeError) as exc:
            failures[point] = str(exc)
        print(point, points.get(point, {}).get('awarded', 'invalid: human review required'), flush=True)
        mx.clear_cache()
    result = {
        'question_id': a.question, 'version': VERSION, 'model_manifest': model_manifest,
        'adapter_sha256': adapter_hash, 'response_hash': digest(code), 'profile': profile,
        'profile_identity_hash': source_manifest.get('identity_hash') if source_manifest else None,
        'points': points, 'provisional_rubric_total': sum(x['awarded'] for x in points.values()) if not failures else None,
        'max_rubric_points': len(q['criteria']), 'needs_review': True,
        'review_reason': 'Teacher must verify each criterion and applicable penalties; this model has not met the deployment accuracy target.',
        'penalty_assessment': 'human_required', 'failed_points': failures,
        'elapsed_seconds': round(time.monotonic() - begin, 3), 'raw': raw,
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'provisional_rubric_total': result['provisional_rubric_total'], 'needs_review': True,
                      'output': str(a.output)}, indent=2))


if __name__ == '__main__':
    main()
