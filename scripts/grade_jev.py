"""Automatic experimental hosted rubric grading with the saved frozen JEV profile.

Sends the supplied Java to TypeSafe. No labels or reference files are loaded.
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'scripts')]
from jev_client import build_payload, call_api, parse_awards, read_api_key


def load_question(root, question_id):
    found = []
    for folder in ['data/rubric-supervision-v1', 'data/fresh-transfer-2019-q2-q4-v1']:
        path = root / folder / 'questions.json'
        for question in json.loads(path.read_text()):
            if question['id'] == question_id:
                found.append((question, str(path.relative_to(root))))
    if len(found) != 1:
        raise ValueError('Choose a unique supported question from --list-questions')
    return found[0]


def score_response(response, question, profile):
    if response.get('model') != profile['expected_returned_model']:
        return {}, {p: 'Provider release differs from the frozen profile' for p in question['criteria']}
    return parse_awards(response, question['criteria'], primitive=profile['primitive'], threshold=profile['threshold'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--question')
    parser.add_argument('--response', type=Path, help='Literal Java file; sent to the official TypeSafe API')
    parser.add_argument('--output', type=Path, help='New evidence directory; existing directories are preserved')
    parser.add_argument('--preview', action='store_true', help='Show the exact public-question/code payload without an API call')
    parser.add_argument('--list-questions', action='store_true')
    args = parser.parse_args()
    if args.list_questions:
        ids = []
        for folder in ['data/rubric-supervision-v1', 'data/fresh-transfer-2019-q2-q4-v1']:
            ids += [q['id'] for q in json.loads((ROOT / folder / 'questions.json').read_text())]
        print('\n'.join(sorted(ids)))
        return
    if not args.question or not args.response:
        parser.error('--question and --response are required')
    question, source = load_question(ROOT, args.question)
    profile = json.loads((ROOT / 'research/jev-frozen-transfer-candidate-v1.json').read_text())
    code = args.response.read_text()
    payload = build_payload(question, {'response': code}, model=profile['requested_model'],
                            primitive=profile['primitive'], reading_guide=profile['reading_guide'])
    if args.preview:
        print(json.dumps(payload, indent=2, ensure_ascii=False))
        return
    if not args.output:
        parser.error('--output is required for a real API call')
    key = read_api_key()
    args.output.mkdir(parents=True, exist_ok=False)
    (args.output / 'request.json').write_text(json.dumps(payload, indent=2, ensure_ascii=False) + '\n')
    transport = call_api(payload, key)
    (args.output / 'raw-response.json').write_text(json.dumps(transport, indent=2) + '\n')
    points, failures = score_response(transport.get('response', {}), question, profile)
    result = {
        'created_at': datetime.now(timezone.utc).isoformat(), 'question_id': question['id'],
        'status': 'complete' if not failures else 'incomplete',
        'rubric_total': sum(p['awarded'] for p in points.values()) if not failures else None,
        'max_rubric_total': len(question['criteria']), 'points': points, 'failed_points': failures,
        'penalty_assessment': 'not implemented; rubric_total excludes general deductions',
        'profile': {'provider': 'TypeSafe', 'requested_model': profile['requested_model'],
                    'expected_release': profile['expected_returned_model'], 'threshold': profile['threshold']},
        'question_source': source, 'response_sha256': hashlib.sha256(code.encode()).hexdigest(),
        'evidence_role': 'Experimental automatic scoring; fitted 7/10 known replay, separate 4/9 exact. No reference labels used in this prediction.',
        'input_form': 'Prepared literal text; automated handwriting OCR is not implemented',
    }
    (args.output / 'grade.json').write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({'status': result['status'], 'rubric_total': result['rubric_total'],
                      'max_rubric_total': result['max_rubric_total'], 'failed_points': failures,
                      'evidence': str(args.output.resolve() / 'grade.json')}, indent=2))
    if failures:
        raise SystemExit(2)


if __name__ == '__main__':
    main()
