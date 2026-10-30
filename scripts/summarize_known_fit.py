"""Verify all known point decisions and keep published-total failures visible."""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    root = args.project.resolve()
    sys.path[:0] = [str(root / 'src'), str(root / 'scripts')]
    from csa_grader.core import load_dataset, digest
    from csa_grader.pointwise import parse_point, point_rules
    from freeze_candidate import verify_validation_inputs
    from prepare_acceptance_teaching import official_explanation
    run = root / args.run
    metrics = json.loads((run / 'metrics.json').read_text())
    manifest = json.loads((run / 'manifest.json').read_text())
    verify_validation_inputs(root, manifest, root / 'data/rubric-supervision-v1')
    questions, cases, labels = load_dataset(root / 'data/rubric-supervision-v1')
    if len(cases) != 48 or metrics['attempted_points'] != 432 or not manifest['binary_output']:
        raise ValueError('Require the complete 48-response/432-point known corpus')
    correct, invalid, errors, totals = 0, 0, [], []
    for case in cases:
        question = questions[case['question_id']]
        awards = {}
        for point in question['criteria']:
            name = f'{case["id"]}-{point}.json'
            row = json.loads((run / 'points' / name).read_text())
            request = json.loads((run / 'requests' / name).read_text())
            if digest(request['messages']) != request['input_hash'] or request['input_hash'] != manifest['input_hashes'][case['id']][point]:
                raise ValueError('Saved request identity changed')
            award = None
            if row['status'] == 'ok':
                award = parse_point(row['raw'], binary_output=True)['awarded']
                if award != row['prediction']['awarded']:
                    raise ValueError('Raw decision and saved prediction differ')
                awards[point] = award
            else:
                invalid += 1
            truth = labels[case['id']]['points'][point]
            correct += award == truth
            if award != truth:
                explanation, anchor = official_explanation(labels[case['id']], point)
                errors.append({'case_id': case['id'], 'point': point, 'model_awarded': award,
                               'official_awarded': truth, 'official_rule': point_rules(question, point),
                               'official_explanation': explanation, 'source': labels[case['id']]['source_url'],
                               'raw_output': row['raw'], 'input_hash': request['input_hash'],
                               'original_code_unchanged': case['response'],
                               'transcription_uncertainties': case.get('transcription_uncertainties', [])})
        prediction = sum(awards.values()) if len(awards) == 9 else None
        totals.append({'case_id': case['id'], 'predicted_point_total': prediction,
                       'official_earned_points': sum(labels[case['id']]['points'].values()),
                       'official_published_total': labels[case['id']]['total_score'],
                       'reference_deduction': labels[case['id']].get('penalty', 0),
                       'exact_published_total': prediction == labels[case['id']]['total_score']})
    if correct != metrics['correct_points'] or invalid != metrics['failed_points']:
        raise ValueError('Point replay does not match the saved metrics')
    exact = sum(row['exact_published_total'] for row in totals)
    if exact != metrics['exact_count']:
        raise ValueError('Total replay does not match the saved metrics')
    selected = [row for row in totals if row['case_id'].startswith('2022-')]
    result = {'created_at': datetime.now(timezone.utc).isoformat(),
              'role': 'Known-example training fit; not independent exam accuracy.',
              'run': str(args.run), 'correct_points': correct, 'expected_points': 432,
              'invalid_points': invalid, 'point_fit_complete': correct == 432 and invalid == 0,
              'exact_published_totals': exact, 'n_responses': 48,
              'current_ten_exact_totals': sum(row['exact_published_total'] for row in selected),
              'current_ten_responses': len(selected), 'unassessed_deduction_references': sum(bool(row['reference_deduction']) for row in totals),
              'all_total_failures_retained': True, 'scores': totals, 'wrong_point_evidence': errors,
              'model_rationale_available': False, 'source_truth_is_not_an_inference_input': True,
              'reserved_2023_and_2026_opened': False}
    output = root / args.output
    if output.exists():
        raise ValueError('Preserve earlier fit audits')
    output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps({key: result[key] for key in ['correct_points', 'expected_points', 'point_fit_complete', 'exact_published_totals', 'n_responses', 'current_ten_exact_totals', 'unassessed_deduction_references']}))


if __name__ == '__main__':
    main()
