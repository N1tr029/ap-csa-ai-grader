"""Verify a frozen scorer and load benchmark inputs without opening reference labels."""
import hashlib
import json
from pathlib import Path


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as source:
        for block in iter(lambda: source.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def inference_sources(project):
    project = Path(project)
    names = sorted(str(p.relative_to(project)) for p in (project / 'src/csa_grader').rglob('*.py'))
    names += ['scripts/grade_pointwise.py', 'scripts/evaluate_pointwise.py',
              'scripts/predict_published_test.py', 'scripts/score_published_test.py',
              'scripts/freeze_candidate.py', 'scripts/extract_rubric_tables.py',
              'scripts/check_accuracy_target.py', 'scripts/build_scoped_contracts.py']
    return {name: file_sha256(project / name) for name in names}


def generation_policy(binary_output=False,self_review=False,automatic_penalties=False):
    policy = {'version': 'local-generation-v2', 'binary_output': binary_output,
            'binary_labels': ['true', 'false'] if binary_output else None,
            'binary_token_policy': 'one exact token per literal; no leading whitespace variants' if binary_output else None,
            'self_review': self_review, 'review_method': 'one deterministic source/rubric audit of the saved draft' if self_review else None,
            'answer_sampler': 'greedy except legacy unbounded thinking'}
    if automatic_penalties:
        policy['general_penalties'] = {
            'method': 'independent boolean classification for every official part/category',
            'labels': ['true', 'false'], 'max_tokens': 1, 'seed': 42,
            'sampler': 'greedy', 'prompt_uses_predicted_points': False,
            'scoring': 'category once; at most three deductions; no negative official part',
        }
    return policy


def expected_case_ids(protocol):
    test = protocol['published_score_test']
    return [f"{test['year']}-q{q}-{letter}" for q in test['question_numbers'] for letter in test['sample_letters']]


class FrozenBenchmark:
    """A narrow authorization for the registered 2023 test, never the 2026 trial."""
    def __init__(self, project, candidate, model, adapter=None):
        self.project, self.candidate_path = Path(project).resolve(), Path(candidate).resolve()
        self.candidate = json.loads(self.candidate_path.read_text())
        protocol = json.loads((self.project / 'research/benchmark_protocol.json').read_text())
        if self.candidate['published_score_benchmark_protocol'] != protocol:
            raise ValueError('The registered protocol changed after candidate freeze')
        self.protocol = protocol
        self.year = protocol['published_score_test']['year']
        if self.year != 2023 or self.candidate.get('final_trial_opened') is not False:
            raise ValueError('This workflow authorizes only the registered 2023 published-score test')
        if self.candidate['source_sha256'] != inference_sources(self.project):
            raise ValueError('Inference or benchmark source changed after candidate freeze')
        from .model_assets import verify_model_assets
        if verify_model_assets(Path(model)) != self.candidate['candidate_model']:
            raise ValueError('Model assets differ from the frozen candidate')
        adapter_hash = file_sha256(Path(adapter) / 'adapters.safetensors') if adapter else None
        if adapter_hash != self.candidate['adapter_sha256']:
            raise ValueError('Adapter differs from the frozen candidate')
        self.case_ids = expected_case_ids(protocol)
        self.question_ids = {f'{self.year}-q{q}' for q in protocol['published_score_test']['question_numbers']}
        self.freeze_hash = file_sha256(self.candidate_path)

    def check_question(self, question):
        if int(question['year']) != self.year or question['id'] not in self.question_ids:
            raise ValueError('Question is outside the registered frozen benchmark')
        if set(question['criteria']) != {f'p{i}' for i in range(1, 10)}:
            raise ValueError('The registered benchmark requires all nine rubric criteria')


_REFERENCE_FIELDS = {'gold', 'commentary', 'reference_score', 'total_score',
                     'points_awarded', 'reference_labels', 'published_score'}


def _reject_reference_fields(value):
    if isinstance(value, dict):
        if set(value) & _REFERENCE_FIELDS:
            raise ValueError('Reference information is forbidden in prediction inputs')
        for item in value.values():
            _reject_reference_fields(item)
    elif isinstance(value, list):
        for item in value:
            _reject_reference_fields(item)


def load_prediction_inputs(root, authorization):
    """Read only these four input files. Never call the labeled dataset loader."""
    root = Path(root)
    names = ['questions.json', 'responses.jsonl', 'question_contracts.json', 'source_manifest.json']
    hashes = {name: file_sha256(root / name) for name in names}
    question_rows = json.loads((root / 'questions.json').read_text())
    cases = [json.loads(line) for line in (root / 'responses.jsonl').read_text().splitlines() if line.strip()]
    contracts = json.loads((root / 'question_contracts.json').read_text())
    sources = json.loads((root / 'source_manifest.json').read_text())
    _reject_reference_fields([question_rows, cases, contracts])
    questions = {q['id']: q for q in question_rows}
    if len(questions) != len(question_rows) or set(questions) != authorization.question_ids:
        raise ValueError('Missing, repeated, or extra test question')
    ids = [case['id'] for case in cases]
    if len(ids) != len(authorization.case_ids) or set(ids) != set(authorization.case_ids):
        raise ValueError('Every registered response must be present exactly once')
    for case in cases:
        if case['question_id'] not in questions or not case['id'].startswith(case['question_id'] + '-'):
            raise ValueError('Response has the wrong question identity')
        if not isinstance(case['response'], str) or not 1 <= len(case['response']) <= 25000:
            raise ValueError('Invalid Java response')
    for question in questions.values():
        authorization.check_question(question)
    required = {name: hashes[name] for name in names[:-1]}
    if sources.get('input_sha256') != required:
        raise ValueError('Transcribed inputs differ from the recorded source manifest')
    if not sources.get('sources') or any(not row.get('url', '').startswith('https://')
            or len(row.get('sha256', '')) != 64 for row in sources['sources']):
        raise ValueError('Record original source URLs and PDF SHA-256 hashes')
    if not isinstance(sources.get('transcription_uncertainty'), list):
        raise ValueError('Record transcription uncertainty before inference, even if the list is empty')
    from .pointwise import apply_question_contracts
    questions = apply_question_contracts(questions, contracts, benchmark=authorization)
    return questions, cases, hashes
