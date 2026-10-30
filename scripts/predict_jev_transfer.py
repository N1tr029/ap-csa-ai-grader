"""Predict the fixed nine anonymous public examples without opening labels."""
import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
from pathlib import Path

def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--project',type=Path,required=True);parser.add_argument('--freeze',type=Path,required=True);parser.add_argument('--output',type=Path,required=True);args=parser.parse_args()
    root=args.project.resolve();sys.path[:0]=[str(root/'src'),str(root/'scripts')]
    from csa_grader.core import digest
    from jev_client import build_payload,read_api_key,call_api,parse_awards
    frozen=json.loads((root/args.freeze).read_text());data=root/frozen['input_data']
    for name,value in frozen['source_sha256'].items():
        if sha(root/name)!=value:raise ValueError('Frozen source changed: '+name)
    for name,value in frozen['input_sha256'].items():
        if sha(data/name)!=value:raise ValueError('Frozen input changed: '+name)
    if (data/'reference_labels.jsonl').exists():raise ValueError('This first transfer prediction must precede opening reference labels')
    questions={q['id']:q for q in json.loads((data/'questions.json').read_text())}
    cases=[json.loads(x) for x in (data/'responses.jsonl').read_text().splitlines() if x.strip()]
    if len(cases)!=9 or {c['id'] for c in cases}!=set(frozen['case_ids']):raise ValueError('Require every fixed transfer response exactly once')
    if any(q['year']!=2019 or q['question_number'] not in [2,3,4] for q in questions.values()):raise ValueError('Only fixed older transfer questions are authorized')
    out=root/args.output
    if out.exists():raise ValueError('Preserve original predictions; choose a new output')
    out.mkdir();(out/'requests').mkdir();(out/'responses').mkdir()
    payloads={c['id']:build_payload(questions[c['question_id']],c,model=frozen['requested_model'],primitive=frozen['primitive'],reading_guide=frozen['reading_guide']) for c in cases}
    for cid,payload in payloads.items():(out/'requests'/f'{cid}.json').write_text(json.dumps(payload,indent=2,ensure_ascii=False)+'\n')
    key=read_api_key();responses={}
    with ThreadPoolExecutor(max_workers=2) as pool:
        jobs={pool.submit(call_api,payloads[c['id']],key):c['id'] for c in cases}
        for job in as_completed(jobs):
            cid=jobs[job]
            try:row=job.result()
            except Exception as e:row={'status':'error','error_type':type(e).__name__,'attempts':[]}
            row['input_hash']=digest(payloads[cid]);responses[cid]=row
            (out/'responses'/f'{cid}.json').write_text(json.dumps(row,indent=2)+'\n')
            print(cid,row['status'],flush=True)
    predictions=[]
    for case in cases:
        row=responses[case['id']];response=row.get('response',{})
        if response.get('model')!=frozen['expected_returned_model']:
            points={};errors={p:'Provider model differs from frozen expected release' for p in questions[case['question_id']]['criteria']}
        else:
            points,errors=parse_awards(response,questions[case['question_id']]['criteria'],primitive=frozen['primitive'],threshold=frozen['threshold'])
        predictions.append({'id':case['id'],'question_id':case['question_id'],'points':points,'failed_points':errors,
                            'rubric_total':sum(v['awarded'] for v in points.values()) if len(points)==9 else None,
                            'status':'complete' if len(points)==9 else 'incomplete','penalty_assessment':'not implemented'})
    (out/'predictions.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in predictions))
    files={str(p.relative_to(out)):sha(p) for p in sorted(out.rglob('*.json'))}
    files['predictions.jsonl']=sha(out/'predictions.jsonl')
    manifest={'created_at':datetime.now(timezone.utc).isoformat(),'role':'First label-free transfer prediction after supervised development threshold fit. All nine expected responses retained.',
              'freeze_path':str(args.freeze),'freeze_sha256':sha(root/args.freeze),'source_sha256':frozen['source_sha256'],
              'input_sha256':frozen['input_sha256'],'expected_responses':9,'expected_points':81,
              'complete_responses':sum(x['status']=='complete' for x in predictions),
              'invalid_points':sum(len(x['failed_points']) for x in predictions),
              'reference_labels_or_scores_opened':False,'input_hashes':{c:digest(p) for c,p in payloads.items()},
              'evidence_sha256':files,'sealed_evidence_digest':digest(files),'all_2026_content_unopened':True,
              'registered_2023_student_responses_and_scores_unopened':True,
              'api_attempts':sum(len(x.get('attempts',[])) for x in responses.values())}
    (out/'prediction-manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({k:manifest[k] for k in ['complete_responses','expected_responses','invalid_points','reference_labels_or_scores_opened','sealed_evidence_digest']}),flush=True)

if __name__=='__main__':main()
