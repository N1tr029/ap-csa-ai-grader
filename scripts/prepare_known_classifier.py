"""Prepare exact official point awards as the sole supervised class target."""
import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.project.resolve()
    sys.path[:0] = [str(root / 'src'), str(root / 'scripts')]
    from csa_grader.core import load_dataset, digest
    from csa_grader.pointwise import point_messages, VERSION
    from csa_grader.binary_training import BinaryDecisionDataset
    from prepare_acceptance_teaching import official_explanation
    from transformers import AutoTokenizer
    if args.output.exists():
        raise ValueError('Use a new immutable training snapshot')
    questions, cases, labels = load_dataset(root / 'data/rubric-supervision-v1')
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    tokenizer.init_kwargs['enable_thinking'] = False
    examples, audit, sources, seen = [], [], [], defaultdict(set)
    maximum = 0
    for case in cases:
        question = questions[case['question_id']]
        if question['id'] in {'2019-q2', '2019-q3', '2019-q4'}:
            raise ValueError('Fresh transfer questions must stay outside training')
        for point in question['criteria']:
            messages = point_messages(question, case, point, full_policy=True, binary_output=True)
            award = labels[case['id']]['points'][point]
            explanation, anchor = official_explanation(labels[case['id']], point)
            example = {'messages': messages + [{'role': 'assistant', 'content': json.dumps(award)}]}
            dataset = BinaryDecisionDataset([example], tokenizer)
            tokens, offset = dataset.process(example)
            maximum = max(maximum, len(tokens))
            input_hash = digest(messages)
            seen[input_hash].add(award)
            examples.append(example)
            audit.append({'case_id': case['id'], 'question_id': question['id'], 'year': question['year'],
                          'point': point, 'split': 'train', 'tokens': len(tokens), 'answer_offset': offset,
                          'input_hash': input_hash, 'official_awarded': award})
            sources.append({'case_id': case['id'], 'point': point, 'official_awarded': award,
                            'official_explanation': explanation, 'official_anchor': anchor,
                            'source_url': labels[case['id']]['source_url']})
    if len(examples) != 432 or len(cases) != 48 or any(len(values) > 1 for values in seen.values()):
        raise ValueError('Incomplete corpus or identical inputs with conflicting labels')
    counts = Counter(row['messages'][-1]['content'] for row in examples)
    result = {'version': VERSION, 'role': 'Known-example point-label fitting; not independent accuracy.',
              'binary_output': True, 'full_policy': True, 'train_examples': len(examples), 'valid_examples': 0,
              'max_tokens': maximum, 'validation_question_ids': [], 'split': 'All 48 known responses train.',
              'train_label_counts': dict(counts), 'source_dataset': 'data/rubric-supervision-v1',
              'source_dataset_sha256': digest({'questions': questions, 'cases': cases, 'labels': labels}),
              'supervision': 'Only the exact true/false answer token. No rationale, prompt, EOS or padding loss.',
              'official_explanations_are_audit_only': True, 'identical_input_label_conflicts': 0,
              'known_references_with_penalties': sum(bool(labels[case['id']]['penalty']) for case in cases),
              'penalty_limit': 'Point-only scoring does not assess deductions. Retain those references and report mismatching published totals.',
              'fresh_transfer_questions_excluded': ['2019-q2', '2019-q3', '2019-q4'],
              'reserved_2023_and_2026_content_used': False, 'rows': audit}
    args.output.mkdir(parents=True)
    (args.output / 'train.jsonl').write_text(''.join(json.dumps(row, ensure_ascii=False) + '\n' for row in examples))
    (args.output / 'valid.jsonl').write_text('')
    (args.output / 'manifest.json').write_text(json.dumps(result, indent=2) + '\n')
    (args.output / 'official_award_audit.json').write_text(json.dumps(sources, indent=2) + '\n')
    print(json.dumps({key: result[key] for key in ['train_examples', 'valid_examples', 'max_tokens', 'train_label_counts', 'identical_input_label_conflicts', 'known_references_with_penalties']}))


if __name__ == '__main__':
    main()
