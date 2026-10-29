"""Open official labels only after every frozen-test prediction has been saved."""
import argparse
import json
import sys
from pathlib import Path


def score_run(project, run, labels_path):
    sys.path.insert(0, str(project / 'src'))
    from csa_grader.frozen_benchmark import file_sha256, expected_case_ids
    proof = json.loads((run / 'prediction_complete.json').read_text())
    for key, name in [('predictions_sha256', 'predictions.jsonl'), ('manifest_sha256', 'manifest.json')]:
        if proof[key] != file_sha256(run / name):
            raise ValueError('Sealed predictions or manifest changed before scoring')
    for name, expected_hash in proof['point_sha256'].items():
        if Path(name).is_absolute() or '..' in Path(name).parts or file_sha256(run / name) != expected_hash:
            raise ValueError('Raw point evidence changed before scoring')
    manifest = json.loads((run / 'manifest.json').read_text())
    if manifest['role'] != 'registered frozen published-score test' or manifest['year'] != 2023:
        raise ValueError('This is not the registered frozen benchmark')
    if proof['candidate_sha256'] != manifest['candidate_sha256'] or proof['input_sha256'] != manifest['input_sha256']:
        raise ValueError('Prediction seal belongs to a different candidate or input set')
    protocol = json.loads((project / 'research/benchmark_protocol.json').read_text())
    expected = set(expected_case_ids(protocol))
    automatic_penalties = manifest.get('automatic_penalties', False)
    scoring_metadata = None
    if type(automatic_penalties) is not bool: raise ValueError('Invalid penalty profile')
    if automatic_penalties:
        from csa_grader.penalties import rubric_parts, penalty_catalog
        if proof.get('scoring_metadata_sha256') != file_sha256(run / 'scoring_metadata.json'):
            raise ValueError('Official scoring metadata changed before reference scoring')
        scoring_metadata = json.loads((run / 'scoring_metadata.json').read_text())
        expected_questions = {cid.rsplit('-',1)[0] for cid in expected}
        if set(scoring_metadata) != expected_questions: raise ValueError('Missing official scoring metadata')
        expected_penalty_files = {'penalties/'+cid+'/'+part+'-'+code+'.json'
            for cid in expected for part in rubric_parts(scoring_metadata[cid.rsplit('-',1)[0]])
            for code in penalty_catalog(scoring_metadata[cid.rsplit('-',1)[0]])}
        if set(proof.get('penalty_sha256', {})) != expected_penalty_files:
            raise ValueError('Every frozen penalty attempt must be preserved')
        for name, expected_hash in proof['penalty_sha256'].items():
            if file_sha256(run / name) != expected_hash: raise ValueError('Penalty evidence changed before scoring')
    predictions = [json.loads(line) for line in (run / 'predictions.jsonl').read_text().splitlines() if line.strip()]
    # This is the first reference-file read in the benchmark workflow.
    references = [json.loads(line) for line in labels_path.read_text().splitlines() if line.strip()]
    if len(references) != len(expected) or {row['id'] for row in references} != expected:
        raise ValueError('Reference labels must cover the complete registered test exactly once')
    if len(predictions) != len(expected) or {row['id'] for row in predictions} != expected:
        raise ValueError('Predictions must cover the complete registered test exactly once')
    gold = {row['id']: row for row in references}
    correct_points = failed_points = failed_penalties = 0
    scores = []
    for row in predictions:
        reference = gold[row['id']]
        if set(reference['points']) != {f'p{i}' for i in range(1, 10)} or any(type(v) is not bool for v in reference['points'].values()):
            raise ValueError('Invalid official point labels')
        penalty = reference.get('penalty', 0)
        if type(penalty) is not int or not 0 <= penalty <= 3:
            raise ValueError('Invalid official penalty')
        if sum(reference['points'].values()) - penalty != reference['total_score']:
            raise ValueError('Reference points differ from the published total')
        if any(type(v) is not bool for v in row['points'].values()):
            raise ValueError('Prediction awards must be booleans')
        actual_complete = set(row['points']) == set(reference['points']) and not row['failed_points']
        expected_score = sum(row['points'].values()) if actual_complete else None
        if automatic_penalties:
            from csa_grader.penalties import score_with_penalties
            question = scoring_metadata[row['id'].rsplit('-',1)[0]]
            records = {part+'-'+code: json.loads((run / 'penalties' / row['id'] / (part+'-'+code+'.json')).read_text())
                       for part in rubric_parts(question) for code in penalty_catalog(question)}
            expected_flags = {key:r['applicable'] for key,r in records.items() if r['status'] == 'ok'}
            expected_failures = {key:r['error'] for key,r in records.items() if r['status'] != 'ok'}
            if row.get('penalty_flags') != expected_flags or row.get('failed_penalties') != expected_failures:
                raise ValueError('Penalty prediction summary differs from sealed raw evidence')
            failed_penalties += len(expected_failures)
            actual_complete = actual_complete and not expected_failures
            expected_score = None
            if actual_complete:
                score = score_with_penalties(question, row['points'], records)
                expected_score = score['total_score']
                if row.get('penalty') != score['penalty'] or row.get('penalty_details') != score:
                    raise ValueError('Automatic penalty arithmetic was altered')
        if row['complete'] != actual_complete or row['predicted_score'] != expected_score:
            raise ValueError('Prediction completion or total was altered')
        correct_points += sum(value == reference['points'][point] for point, value in row['points'].items())
        failed_points += 9 - len(row['points'])
        scores.append({'id': row['id'], 'complete': actual_complete, 'predicted_score': row['predicted_score'], 'reference_score': reference['total_score']})
    exact = sum(row['complete'] and row['predicted_score'] == row['reference_score'] for row in scores)
    result = {'role': manifest['role'], 'n_responses': len(expected), 'attempted_points': 9 * len(expected),
              'failed_points': failed_points, 'failed_penalty_decisions': failed_penalties,
              'automatic_penalties': automatic_penalties, 'point_accuracy_all_attempts': correct_points / (9 * len(expected)),
              'exact_count': exact, 'exact_agreement_all_attempts': exact / len(expected),
              'partial_point_probe': False, 'scores': scores, 'reference_labels_sha256': file_sha256(labels_path),
              'prediction_seal_sha256': file_sha256(run / 'prediction_complete.json'),
              'limitation': 'Selected public samples; public model pretraining exposure cannot be ruled out. Penalty-bearing responses remain in every denominator. ' + ('General penalties are classified automatically with official caps and part floors.' if automatic_penalties else 'This point-only profile applies no general penalties.')}
    from check_accuracy_target import assess
    assessment = assess(protocol, manifest, result)
    return result, assessment


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--project', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--labels', type=Path, required=True)
    a = p.parse_args()
    result, assessment = score_run(a.project, a.run, a.labels)
    for name, value in [('metrics.json', result), ('target_assessment.json', assessment)]:
        path = a.run / name
        text = json.dumps(value, indent=2) + '\n'
        if path.exists() and path.read_text() != text:
            raise ValueError('Existing benchmark scores are immutable')
        path.write_text(text)
    print(json.dumps(assessment, indent=2))


if __name__ == '__main__':
    main()
