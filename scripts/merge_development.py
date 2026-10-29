"""Merge verified older datasets into a new immutable development snapshot."""
import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from csa_grader.core import load_dataset, digest, write_json
from csa_grader.pointwise import ensure_development_year, apply_question_contracts


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, action='append', required=True)
    p.add_argument('--contracts', type=Path, action='append', required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    if a.output.exists():
        raise ValueError('Use a fresh output to preserve evaluated dataset snapshots')
    questions, cases, labels, sources = {}, [], {}, []
    for path in a.data:
        q, c, g = load_dataset(path)
        if set(q) & set(questions) or set(g) & set(labels):
            raise ValueError('Duplicate question or case across datasets')
        for question in q.values():
            ensure_development_year(question)
        questions.update(q)
        cases.extend(c)
        labels.update(g)
        sources.append({'path': str(path), 'dataset_sha256': digest({'questions': q, 'cases': c, 'labels': g})})
    contracts = {}
    for path in a.contracts:
        incoming = json.loads(path.read_text())['questions']
        if set(contracts) & set(incoming):
            raise ValueError('Duplicate contract across source files')
        contracts.update(incoming)
    if set(contracts) != set(questions):
        raise ValueError('Every merged question requires a verified contract')
    apply_question_contracts(questions, {'questions': contracts})
    a.output.mkdir(parents=True)
    write_json(a.output / 'questions.json', list(questions.values()))
    for name, rows in [('responses', cases), ('reference_labels', list(labels.values()))]:
        (a.output / f'{name}.jsonl').write_text(''.join(json.dumps(row) + '\n' for row in rows))
    write_json(a.output / 'question_contracts.json', {'questions': contracts})
    write_json(a.output / 'manifest.json', {'role': 'Older development data only', 'responses': len(cases),
            'point_labels': sum(len(row['points']) for row in labels.values()), 'sources': sources,
            'reserved_2023_or_2026_content_used': False})
    load_dataset(a.output)
    print(json.dumps({'responses': len(cases), 'point_labels': len(cases) * 9}))


if __name__ == '__main__':
    main()
