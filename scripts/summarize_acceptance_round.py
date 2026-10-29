"""Replay every decision and preserve source evidence after a complete development run."""
import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--project', type=Path, required=True)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--before-run', type=Path)
    parser.add_argument('--output-prefix', type=Path, required=True)
    args = parser.parse_args()
    root = args.project.resolve()
    sys.path[:0] = [str(root / 'src'), str(root / 'scripts')]
    from csa_grader.core import load_dataset, digest
    from csa_grader.pointwise import parse_point, point_rules
    from freeze_candidate import verify_validation_inputs
    from prepare_acceptance_teaching import official_explanation
    from build_point_evidence_audit import original_scope_lines
    run = root / args.run
    metrics = json.loads((run / 'metrics.json').read_text())
    manifest = json.loads((run / 'manifest.json').read_text())
    verify_validation_inputs(root, manifest, root / 'data/rubric-only-2022-v1')
    questions, cases, labels = load_dataset(root / 'data/rubric-only-2022-v1')
    cases = {c['id']: c for c in cases}
    if metrics['n_responses'] != 10 or metrics['attempted_points'] != 90 or set(manifest['case_ids']) != set(cases):
        raise ValueError('Retain all ten original responses and all 90 attempted decisions')
    records, summaries = [], []
    for score in metrics['scores']:
        case = cases[score['id']]
        question = questions[case['question_id']]
        predictions, wrong = {}, []
        for point, official in labels[case['id']]['points'].items():
            name = f'{case["id"]}-{point}.json'
            result = json.loads((run / 'points' / name).read_text())
            request = json.loads((run / 'requests' / name).read_text())
            if digest(request['messages']) != request['input_hash'] or request['input_hash'] != manifest['input_hashes'][case['id']][point]:
                raise ValueError('Saved original prompt was changed')
            award, reason = None, None
            if result['status'] == 'ok':
                parsed = parse_point(result['raw'], binary_output=manifest.get('binary_output', False))
                if parsed != result['prediction']:
                    raise ValueError('Saved parsed prediction differs from raw model output')
                award, reason = parsed['awarded'], parsed['reason']
                predictions[point] = award
            if award != official:
                wrong.append(point)
            scope = question['rubric_scopes'][point]
            start, end, lines = original_scope_lines(case['response'], scope.get('part'))
            excerpt, anchor = official_explanation(labels[case['id']], point)
            records.append({'case_id': case['id'], 'point': point, 'is_error': award != official,
                            'model_awarded': award, 'official_awarded': official,
                            'model_explanation': reason, 'original_model_output': result['raw'],
                            'explanation_limit': 'Generated explanation, not proof of the internal cause or correctness.',
                            'official_criterion': question['criteria'][point], 'official_rules': point_rules(question, point),
                            'official_scope': scope, 'official_explanation': excerpt,
                            'official_source': labels[case['id']]['source_url'],
                            'literal_code': {'start_line': start, 'end_line': end, 'lines': lines},
                            'transcription_uncertainties': case.get('transcription_uncertainties', []),
                            'original_request': str((run / 'requests' / name).relative_to(root)),
                            'original_output': str((run / 'points' / name).relative_to(root)),
                            'input_hash': request['input_hash'], 'inference_status': result['status']})
        complete = len(predictions) == 9
        total = sum(predictions.values()) if complete else None
        if complete != score['complete'] or total != score['predicted_score']:
            raise ValueError('Replayed total does not equal the saved total')
        summaries.append({**score, 'wrong_points': wrong,
                          'matching_total_with_point_errors': complete and total == score['reference_score'] and bool(wrong)})
    correct = sum(r['model_awarded'] == r['official_awarded'] for r in records)
    invalid = sum(r['inference_status'] != 'ok' for r in records)
    exact = sum(s['complete'] and s['predicted_score'] == s['reference_score'] for s in summaries)
    if correct / 90 != metrics['point_accuracy_all_attempts'] or invalid != metrics['failed_points'] or exact != metrics['exact_count']:
        raise ValueError('Replayed complete evidence differs from the measured metrics')
    report = {'created_at': datetime.now(timezone.utc).isoformat(), 'run': str(args.run),
              'role': ('Training replay correction cohort; not independent validation.' if manifest.get('training_replay') else 'Repeatedly inspected development tuning; no untouched-test claim.'),
              'training_replay': manifest.get('training_replay', False),
              'exact_count': exact, 'n_responses': 10, 'correct_points': correct, 'attempted_points': 90,
              'invalid_points': invalid, 'false_denials': sum(r['official_awarded'] and r['model_awarded'] is False for r in records),
              'false_awards': sum(not r['official_awarded'] and r['model_awarded'] is True for r in records),
              'target_7_of_10_achieved': exact >= 7,
              'scores': summaries, 'point_evidence': records,
              'prepared_text_to_grade_only': True,
              'source_caveat': 'The pre-existing Q1 A hscore/score uncertainty is preserved. No code was repaired from labels.',
              'reserved_2023_responses_or_scores_opened': False, 'reserved_2026_content_opened': False}
    if args.before_run:
        before_path = root / args.before_run
        before = json.loads((before_path / 'manifest.json').read_text())
        changed = [key for key in manifest if key not in {'adapter_sha256', 'identity_hash'} and manifest[key] != before.get(key)]
        if changed:
            raise ValueError('Before/after inputs or generation settings differ: ' + ', '.join(changed))
        previous = json.loads((before_path / 'metrics.json').read_text())
        differences = []
        for record in records:
            old = json.loads((before_path / 'points' / f'{record["case_id"]}-{record["point"]}.json').read_text())
            old_award = old.get('prediction', {}).get('awarded')
            if old_award != record['model_awarded']:
                differences.append({'case_id': record['case_id'], 'point': record['point'], 'before': old_award,
                                    'after': record['model_awarded'], 'official': record['official_awarded']})
        report['matched_training_comparison'] = {'before_run': str(args.before_run), 'identical_inputs_and_settings': True,
                                                 'before_exact_count': previous['exact_count'], 'after_exact_count': exact,
                                                 'before_correct_points': round(previous['point_accuracy_all_attempts'] * 90),
                                                 'after_correct_points': correct, 'changed_decisions': differences}
    prefix = root / args.output_prefix
    if prefix.with_suffix('.json').exists() or prefix.with_suffix('.txt').exists():
        raise ValueError('Choose a fresh audit prefix; original evidence is immutable')
    prefix.with_suffix('.json').write_text(json.dumps(report, indent=2) + '\n')
    text = [f'Completed {"training-replay" if manifest.get("training_replay") else "development"} result: {exact}/10 exact totals; {correct}/90 point decisions; {invalid} invalid points.',
            report['role'], report['source_caveat'], '']
    for score in summaries:
        text.append(f'{score["id"]}: predicted {score["predicted_score"]}; official {score["reference_score"]}; wrong points {score["wrong_points"]}'
                    + (' (errors cancel inside the matching total)' if score['matching_total_with_point_errors'] else ''))
    for row in records:
        if not row['is_error']:
            continue
        text.extend(['', row['case_id'] + ' ' + row['point'], row['official_rules'],
                     'Model explanation: ' + str(row['model_explanation']),
                     'Official explanation: ' + row['official_explanation'], 'Literal code in official part:'])
        text.extend(f'{i}: {line}' for i, line in enumerate(row['literal_code']['lines'], row['literal_code']['start_line']))
        text.extend(['Source: ' + row['official_source'], 'Saved original input: ' + row['original_request'],
                     'Saved original output: ' + row['original_output']])
    prefix.with_suffix('.txt').write_text('\n'.join(text) + '\n')
    print(json.dumps({k: report[k] for k in ['exact_count', 'n_responses', 'correct_points', 'invalid_points', 'target_7_of_10_achieved']}))


if __name__ == '__main__':
    main()
