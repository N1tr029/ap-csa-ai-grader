"""Check exact published-score agreement on every registered test response."""
import argparse
import json
from pathlib import Path


def assess(protocol, manifest, metrics):
    test = protocol['published_score_test']
    expected = {f"{test['year']}-q{q}-{letter}" for q in test['question_numbers'] for letter in test['sample_letters']}
    if metrics.get('partial_point_probe') or manifest.get('selected_points'):
        raise ValueError('A partial-point probe cannot satisfy the score benchmark')
    if len(manifest['case_ids']) != len(expected) or set(manifest['case_ids']) != expected:
        raise ValueError('Run does not contain the registered complete test set')
    rows = metrics['scores']
    if len(rows) != len(expected) or {row['id'] for row in rows} != expected:
        raise ValueError('Missing, repeated, or extra benchmark response')
    exact = sum(row['complete'] and row['predicted_score'] == row['reference_score'] for row in rows)
    failures = sum(not row['complete'] for row in rows)
    agreement = exact / len(expected)
    return {'metric': protocol['primary_metric'], 'target': protocol['target'],
            'expected_responses': len(expected), 'exact_matches': exact,
            'failed_responses_counted_as_incorrect': failures,
            'exact_agreement_all_attempts': agreement, 'target_met': agreement >= protocol['target'],
            'teacher_review_required': False,
            'scope': 'Agreement on this registered published-score set; no population reliability claim'}


def main():
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--run',type=Path,required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    result=assess(json.loads((a.project/'research/benchmark_protocol.json').read_text()),json.loads((a.run/'manifest.json').read_text()),json.loads((a.run/'metrics.json').read_text()))
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))


if __name__=='__main__':main()
