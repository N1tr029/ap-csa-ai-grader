"""Turn audited mismatches into official correction supervision, explicitly training replay."""
import argparse
import json
import sys
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--audit', type=Path, action='append', required=True)
    parser.add_argument('--copies', type=int, default=3)
    args = parser.parse_args()
    root = args.project.resolve()
    sys.path[:0] = [str(root / 'src'), str(root / 'scripts')]
    from csa_grader.core import load_dataset, digest
    from csa_grader.pointwise import point_messages, point_rules, VERSION
    from prepare_acceptance_teaching import official_explanation
    from build_point_evidence_audit import original_scope_lines
    from transformers import AutoTokenizer
    if args.output.exists() or not 1 <= args.copies <= 3:
        raise ValueError('Use a fresh directory and at most three exposures per error lesson')
    questions, cases, labels = load_dataset(root / 'data/rubric-only-2022-v1')
    cases = {case['id']: case for case in cases}
    errors = {}
    for audit_path in args.audit:
        audit = json.loads((root / audit_path).read_text())
        records = audit.get('point_evidence', audit.get('point_decisions'))
        for record in records:
            if not record['is_error']:
                continue
            key = record['case_id'], record['point']
            if record['official_awarded'] != labels[key[0]]['points'][key[1]]:
                raise ValueError('Audit contradicts its official source award')
            errors.setdefault(key, []).append({'audit': str(audit_path), 'original_model_awarded': record['model_awarded'],
                                               'original_model_output': record['original_model_output']})
    if not errors:
        raise ValueError('No verified audited errors to teach')
    original = root / 'data/training/pointwise-v15-acceptance-explanations'
    examples = [json.loads(line) for line in (original / 'train.jsonl').read_text().splitlines()]
    manifest = json.loads((original / 'manifest.json').read_text())
    rows = [dict(row, correction_lesson=False) for row in manifest['rows'] if row['split'] == 'train']
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    tokenizer.init_kwargs['enable_thinking'] = False
    lessons = []
    maximum = manifest['max_tokens']
    for (case_id, point), wrong in sorted(errors.items()):
        case = cases[case_id]
        question = questions[case['question_id']]
        messages = point_messages(question, case, point, full_policy=True, acceptance_reader=True)
        reason, anchor = official_explanation(labels[case_id], point)
        completion = {'reason': reason, 'awarded': labels[case_id]['points'][point]}
        conversation = messages + [{'role': 'assistant', 'content': json.dumps(completion, ensure_ascii=False)}]
        full = tokenizer.apply_chat_template(conversation, return_dict=False, enable_thinking=False)
        prefix = tokenizer.apply_chat_template(messages, return_dict=False, add_generation_prompt=True, enable_thinking=False)
        if full[:len(prefix)] != prefix:
            raise ValueError('Teaching prefix differs from actual inference')
        maximum = max(maximum, len(full))
        for repetition in range(args.copies):
            examples.append({'messages': conversation})
            rows.append({'case_id': case_id, 'question_id': question['id'], 'year': question['year'],
                         'point': point, 'split': 'train', 'tokens': len(full), 'input_hash': digest(messages),
                         'correction_lesson': True, 'repetition': repetition + 1})
        scope = question['rubric_scopes'][point]
        start, end, lines = original_scope_lines(case['response'], scope.get('part'))
        lessons.append({'case_id': case_id, 'point': point, 'official_awarded': completion['awarded'],
                        'official_criterion': question['criteria'][point], 'official_rules': point_rules(question, point),
                        'official_explanation': reason, 'official_source': labels[case_id]['source_url'],
                        'official_scope': scope, 'literal_code': {'start_line': start, 'end_line': end, 'lines': lines},
                        'transcription_uncertainties': case.get('transcription_uncertainties', []),
                        'original_errors': wrong, 'rationale_limit': 'Do not invent internal model causes; the correction is the official source explanation.'})
    if maximum > 4096 or any(row['year'] in {2023, 2026} for row in rows):
        raise ValueError('Truncating or reserved teaching data')
    result = {**{k: v for k, v in manifest.items() if k != 'rows'},
              'role': 'Direct error-correction training. The ten 2022 responses become training-replay data after this dataset is used.',
              'train_examples': len(examples), 'valid_examples': 0, 'max_tokens': maximum,
              'validation_question_ids': [], 'split': 'All listed rows train; no independent validation-loss set is claimed.',
              'baseline_training_examples': 342, 'unique_error_lessons': len(lessons), 'copies_per_error': args.copies,
              'error_source_audits': [str(path) for path in args.audit],
              'replay_case_ids': sorted(cases), 'independent_validation_claim_allowed_for_these_ten_after_training': False,
              'user_authorization': 'Train the known disagreements on why they fail.', 'rows': rows}
    args.output.mkdir(parents=True)
    (args.output / 'train.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in examples))
    (args.output / 'valid.jsonl').write_text('')
    (args.output / 'manifest.json').write_text(json.dumps(result, indent=2) + '\n')
    (args.output / 'error_lessons.json').write_text(json.dumps(lessons, indent=2) + '\n')
    text = ['DIRECT ERROR-CORRECTION LESSONS', result['role'], 'Official corrections are assistant training targets only; wrong outputs and labels never enter inference prompts.', '']
    for lesson in lessons:
        text.extend([lesson['case_id'] + ' ' + lesson['point'], lesson['official_rules'],
                     'Official award: ' + str(lesson['official_awarded']), 'Official explanation: ' + lesson['official_explanation'],
                     'Original model decisions: ' + json.dumps(lesson['original_errors']), 'Literal code in official scope:'])
        text.extend(f'{i}: {line}' for i, line in enumerate(lesson['literal_code']['lines'], lesson['literal_code']['start_line']))
        text.extend(['Source: ' + lesson['official_source'], ''])
    (args.output / 'error_lessons.txt').write_text('\n'.join(text) + '\n')
    print(json.dumps({k: result[k] for k in ['train_examples', 'valid_examples', 'unique_error_lessons', 'copies_per_error', 'max_tokens']}))


if __name__ == '__main__':
    main()
