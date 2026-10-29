"""Freeze local model, inference sources, and protocol before a 2026 trial."""
import argparse
import hashlib
import json
import sys
from pathlib import Path


def digest_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def verify_validation_inputs(project, manifest, data=None, contracts_path=None):
    """Refuse a freeze if today's prompts differ from the evaluated prompts."""
    sys.path.insert(0, str(project / 'src'))
    from csa_grader.core import load_dataset, digest
    from csa_grader.pointwise import point_messages, VERSION
    from csa_grader.frozen_benchmark import inference_sources, generation_policy
    if manifest.get('inference_sha256') != inference_sources(project):
        raise ValueError('Inference sources changed since validation; evaluate this implementation first')
    if manifest.get('generation_policy') != generation_policy(manifest.get('binary_output', False),manifest.get('self_review', False),manifest.get('automatic_penalties', False)):
        raise ValueError('Generation policy differs from validation')
    if manifest['version'] != VERSION or manifest.get('selected_points'):
        raise ValueError('Use a complete evaluation of the current prompt version')
    if not manifest.get('data_hash'):
        raise ValueError('Older evidence lacks a data hash; rerun validation before freezing')
    questions, cases, gold = load_dataset(data or project / 'data/processed')
    if manifest.get('compact_contract'):
        if not contracts_path:
            raise ValueError('Provide the evaluated --contracts file')
        from csa_grader.pointwise import apply_question_contracts
        questions = apply_question_contracts(questions, json.loads(contracts_path.read_text()))
    elif contracts_path:
        raise ValueError('Validation did not use compact contracts')
    cases = [c for c in cases if c['id'] in manifest['case_ids']]
    if [c['id'] for c in cases] != manifest['case_ids']:
        raise ValueError('Validation response identities differ')
    if digest({'questions': questions, 'cases': cases, 'gold': gold}) != manifest['data_hash']:
        raise ValueError('Validation data or labels have changed')
    for case in cases:
        question = questions[case['question_id']]
        for point in question['criteria']:
            messages = point_messages(question, case, point,
                                      evidence_first=manifest.get('evidence_first', False),
                                      full_policy=manifest.get('full_policy', False),
                                      code_facts=manifest.get('code_facts', False),
                                      normalize_ap=manifest.get('normalize_ap_syntax', False),
                                      primary_view=manifest.get('primary_scoring_view', False),
                                      compact_contract=manifest.get('compact_contract', False),
                                      binary_output=manifest.get('binary_output', False),
                                      control_flow_facts=manifest.get('control_flow_facts', False),
                                      ap_keyword_case=manifest.get('ap_keyword_case', False))
            if manifest.get('thinking'):
                messages = [{**m, 'content': m['content'].replace('/no_think', '')} for m in messages]
            if digest(messages) != manifest['input_hashes'][case['id']][point]:
                raise ValueError(f'Inference inputs changed for {case["id"]} {point}; rerun validation')
        if manifest.get('automatic_penalties'):
            from csa_grader.penalties import penalty_tasks
            expected = {task['id']: digest(task['messages']) for task in penalty_tasks(
                question, case, compact_contract=manifest.get('compact_contract', False))}
            if expected != manifest.get('penalty_input_hashes', {}).get(case['id']):
                raise ValueError('Penalty inputs changed since validation; rerun this profile')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--adapter', type=Path)
    p.add_argument('--data', type=Path)
    p.add_argument('--contracts', type=Path)
    p.add_argument('--validation-run', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('Freeze files are immutable; choose a new candidate name')
    reserved = json.loads((a.project / 'data/reserved/2026.json').read_text())
    if reserved['status'] != 'sealed: content has not been fetched for development':
        raise ValueError('The exam is no longer sealed; a new untouched exam is required')
    sys.path.insert(0, str(a.project / 'src'))
    from csa_grader.model_assets import verify_model_assets
    model_manifest = verify_model_assets(a.model)
    validation = json.loads((a.validation_run / 'metrics.json').read_text())
    run_manifest = json.loads((a.validation_run / 'manifest.json').read_text())
    adapter_hash = digest_file(a.adapter / 'adapters.safetensors') if a.adapter else None
    if run_manifest['model_manifest'] != model_manifest or run_manifest['adapter_sha256'] != adapter_hash:
        raise ValueError('Validation evidence belongs to another model or adapter')
    verify_validation_inputs(a.project, run_manifest, a.data, a.contracts)
    from csa_grader.frozen_benchmark import inference_sources
    out = {
        'candidate_model': model_manifest, 'adapter_sha256': adapter_hash,
        'source_sha256': inference_sources(a.project),
        'contracts_sha256': digest_file(a.contracts) if a.contracts else None,
        'validation_run': str(a.validation_run), 'validation_manifest': run_manifest,
        'validation_manifest_sha256': digest_file(a.validation_run / 'manifest.json'),
        'validation_metrics': validation, 'current_inputs_match_validation': True,
        'reserved_exam': 2026, 'final_trial_opened': False,
        'target_exact_agreement': .90,
        'teacher_review_required': False,
        'published_score_benchmark_protocol': json.loads((a.project / 'research/benchmark_protocol.json').read_text()),
        'claim': 'Candidate freeze only, not a readiness certification. Public pretraining exposure remains possible.',
        'protocol': [
            'Use official published scored responses as the benchmark reference; reserve 2026 for the separate later trial.',
            'Do not tune model, prompts, or thresholds on the final-trial answers.',
            'Report every attempted response and failed output, exact/within-one/MAE, point errors, and severe under/over-scoring.',
            'Assess current 2026 rubric and penalty rules before applying the scoring procedure.',
            'Use the sealed exam once; after inspection it becomes development data for future candidates.',
        ],
    }
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(out, indent=2) + '\n')
    print(str(a.output))


if __name__ == '__main__':
    main()
