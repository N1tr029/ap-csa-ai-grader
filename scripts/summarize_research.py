"""Summarize point and score errors from saved research outputs without inference."""
import argparse
import json
from pathlib import Path

def summarize(run,data):
    metrics=json.loads((run/'metrics.json').read_text())
    refs={r['id']:r for r in map(json.loads,(data/'reference_labels.jsonl').read_text().splitlines())}
    records=[json.loads(p.read_text()) for p in sorted((run/'points').glob('*.json'))]
    cases=[];tp=fp=fn=tn=0
    for score in metrics['scores']:
        cid=score['id'];rows=[r for r in records if r['case_id']==cid];wrong=[]
        for r in rows:
            if r['status']!='ok':continue
            expected=refs[cid]['points'][r['point']];actual=r['prediction']['awarded']
            tp+=expected and actual;fp+=not expected and actual;fn+=expected and not actual;tn+=not expected and not actual
            if actual!=expected:wrong.append(r['point'])
        cases.append({**score,'wrong_points':wrong,'total_matches_but_points_wrong':score['predicted_score']==score['reference_score'] and bool(wrong)})
    return {'run':str(run),'model':json.loads((run/'manifest.json').read_text())['model_manifest']['repo'],**metrics,'point_confusion':{'tp':tp,'fp':fp,'fn':fn,'tn':tn},'cases':cases,'matching_totals_with_wrong_points':[c['id'] for c in cases if c['total_matches_but_points_wrong']]}

def main():
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--run',action='append',type=Path,required=True);p.add_argument('--data',type=Path);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
    data=a.data or a.project/'data/processed'
    result={'reserved_2026_exam_opened':False,'use':'Older development comparisons only; not real-exam reliability evidence','runs':[summarize(r,data) for r in a.run]}
    a.output.parent.mkdir(parents=True,exist_ok=True);a.output.write_text(json.dumps(result,indent=2)+'\n')
    for r in result['runs']:print(r['run'],r['exact_count'],r['n_responses'],r['mae_complete'],r['point_accuracy_all_attempts'],r['matching_totals_with_wrong_points'])

if __name__=='__main__':main()
