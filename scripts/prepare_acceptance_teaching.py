"""Build explanation-supervised examples from official development commentary only."""
import argparse
import json
import re
import sys
from pathlib import Path


def official_explanation(reference, point):
    """Select contiguous source sentences, without inventing a teacher rationale."""
    number = int(point[1:])
    text = ' '.join(reference['commentary'].split())
    evidence = reference.get('point_label_evidence', {}).get(point)
    if evidence:
        anchor = ' '.join(evidence['source_excerpt'].split())
        awarded = evidence['awarded']
        match = re.search(re.escape(anchor), text, re.I)
    else:
        match = re.search(rf'\bpoint\s*{number}\s+(?:was|is)\s+(not\s+)?earned\b', text, re.I)
        awarded = match is not None and not bool(match.group(1))
        anchor = match.group() if match else None
    if match is None or awarded != reference['points'][point]:
        raise ValueError(f'Official target award not verified: {reference["id"]} {point}')
    sentences = list(re.finditer(r'.+?(?:[.!?](?=\s|$)|$)', text))
    index = next(i for i, sentence in enumerate(sentences)
                 if sentence.start() <= match.start() < sentence.end())
    selected = [sentences[index].group().strip()]
    for sentence in sentences[index+1:index+3]:
        value = sentence.group().strip()
        if re.search(r'\bpoints?\s+[1-9]|\bPart\s*\([a-z]\)\s+earned|\bIn part\s*\(', value, re.I):
            break
        if sum(map(len, selected)) + len(value) > 600:
            break
        selected.append(value)
    excerpt = ' '.join(selected)
    if excerpt not in text:
        raise ValueError('Explanation must be an exact contiguous official excerpt')
    return excerpt, anchor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.project.resolve()
    sys.path.insert(0, str(root / 'src'))
    from csa_grader.core import load_dataset, digest
    from csa_grader.pointwise import point_messages, ensure_development_year, VERSION
    from transformers import AutoTokenizer
    if args.output.exists():
        raise ValueError('Choose a fresh training snapshot')
    questions, cases, labels = load_dataset(root / 'data/rubric-supervision-v1')
    tokenizer = AutoTokenizer.from_pretrained(str(args.model), local_files_only=True)
    tokenizer.init_kwargs['enable_thinking'] = False
    splits = {'train': [], 'valid': []}
    rows, explanations = [], []
    maximum = 0
    for case in cases:
        question = questions[case['question_id']]
        ensure_development_year(question)
        split = 'valid' if question['year'] == 2022 else 'train'
        for point in question['criteria']:
            messages = point_messages(question, case, point, full_policy=True, acceptance_reader=True)
            reason, anchor = official_explanation(labels[case['id']], point)
            completion = {'reason': reason, 'awarded': labels[case['id']]['points'][point]}
            conversation = messages + [{'role': 'assistant', 'content': json.dumps(completion, ensure_ascii=False)}]
            tokens = tokenizer.apply_chat_template(conversation, return_dict=False, enable_thinking=False)
            maximum = max(maximum, len(tokens))
            splits[split].append({'messages': conversation})
            rows.append({'case_id': case['id'], 'question_id': question['id'], 'point': point,
                         'year': question['year'], 'split': split, 'tokens': len(tokens), 'input_hash': digest(messages)})
            explanations.append({'case_id': case['id'], 'point': point, 'split': split,
                                 'official_awarded': completion['awarded'], 'official_anchor': anchor,
                                 'official_explanation_excerpt': reason, 'source_url': labels[case['id']]['source_url']})
    train_ids = {r['case_id'] for r in rows if r['split'] == 'train'}
    valid_ids = {r['case_id'] for r in rows if r['split'] == 'valid'}
    if len(train_ids) != 38 or len(valid_ids) != 10 or train_ids & valid_ids:
        raise ValueError('The previously established response split changed')
    if len(splits['train']) != 342 or len(splits['valid']) != 90 or maximum > 4096:
        raise ValueError('Incomplete or truncating training snapshot')
    manifest = {'version': VERSION, 'acceptance_reader': True, 'binary_output': False,
                'full_policy': True, 'train_examples': 342, 'valid_examples': 90, 'max_tokens': maximum,
                'validation_question_ids': [f'2022-q{i}' for i in range(1, 5)],
                'split': 'Same 38 training responses; the same ten inspected 2022 development responses stay outside weight training.',
                'supervision': 'Official contiguous commentary excerpt before the explicit official boolean. Prompt is masked.',
                'teacher_explanations_in_inference_inputs': False,
                'no_code_rewriting_or_case_specific_overrides': True,
                'reserved_2023_responses_or_scores_opened': False, 'reserved_2026_content_opened': False,
                'source_dataset_sha256': digest({'questions': questions, 'cases': cases, 'labels': labels}), 'rows': rows}
    args.output.mkdir(parents=True)
    for split, examples in splits.items():
        (args.output / f'{split}.jsonl').write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in examples))
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    (args.output / 'official_explanation_audit.json').write_text(json.dumps(explanations, indent=2) + '\n')
    print(json.dumps({k: v for k, v in manifest.items() if k != 'rows'}))


if __name__ == '__main__':
    main()
