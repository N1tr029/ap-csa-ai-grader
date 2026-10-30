"""Bounded complete ten-response JEV development check; no labels in requests."""
import argparse
import hashlib
import json
import sys
from concurrent.futures import ThreadPoolExecutor,as_completed
from datetime import datetime,timezone
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--primitive',choices=['choice','noul'],default='choice');p.add_argument('--reading-guide',action='store_true');a=p.parse_args()
    root=a.project.resolve();sys.path[:0]=[str(root/'src'),str(root/'scripts')]
    from csa_grader.core import load_dataset,digest
    from csa_grader.pointwise import point_rules
    from jev_client import build_payload,read_api_key,call_api,parse_awards,BASE_URL,MODEL,API_PATH
    questions,cases,labels=load_dataset(root/'data/rubric-supervision-v1')
    cases=[c for c in cases if c['question_id'].startswith('2022-')]
    if len(cases)!=10 or sum(len(questions[c['question_id']]['criteria']) for c in cases)!=90:
        raise ValueError('Require the complete current ten-response cohort and all 90 points')
    output=root/a.output
    if output.exists():raise ValueError('Preserve previous trials; choose a fresh directory')
    key=read_api_key()
    payloads={case['id']:build_payload(questions[case['question_id']],case,primitive=a.primitive,reading_guide=a.reading_guide) for case in cases}
    output.mkdir(parents=True);(output/'requests').mkdir();(output/'responses').mkdir()
    for cid,payload in payloads.items():
        (output/'requests'/f'{cid}.json').write_text(json.dumps(payload,indent=2,ensure_ascii=False)+'\n')
    manifest={'created_at':datetime.now(timezone.utc).isoformat(),'role':'Previously inspected ten-response development check; not an untouched test. No project fine-tuning of JEV.',
              'provider':'TypeSafe official hosted JEV','endpoint':BASE_URL+API_PATH,'requested_model':MODEL,
              'primary_metric':'Exact published response-total agreement on all ten responses.',
              'max_successful_case_requests':10,'max_transport_attempts_per_case':3,'concurrency':2,
              'question_type':a.primitive,'reading_guide':a.reading_guide,'decision_rule':'Returned Choice label, or native Noul probability strictly greater than 0.5; deterministic addition.',
              'case_ids':[c['id'] for c in cases],'expected_responses':10,'expected_points':90,
              'input_hashes':{cid:digest(payload) for cid,payload in payloads.items()},
              'source_sha256':{n:hashlib.sha256((root/n).read_bytes()).hexdigest() for n in ['scripts/jev_client.py','scripts/evaluate_jev.py','src/csa_grader/pointwise.py']},
              'reference_scores_or_commentary_in_requests':False,'credentials_in_requests_or_logs':False,
              'reference_deductions':sum(bool(labels[c['id']].get('penalty')) for c in cases),
              'penalty_assessment':'not implemented; preserve all published-score failures',
              'reserved_2023_student_responses_or_scores_opened':False,'all_2026_content_opened':False,
              'prior_2023_excerpt_disclosure':'research/protocol-incidents/2026-10-29-search-excerpt.json'}
    (output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    responses={}
    with ThreadPoolExecutor(max_workers=2) as pool:
        futures={pool.submit(call_api,payloads[c['id']],key):c['id'] for c in cases}
        for future in as_completed(futures):
            cid=futures[future]
            try:result=future.result()
            except Exception as exc:result={'status':'error','error_type':type(exc).__name__,'attempts':[]}
            result['input_hash']=manifest['input_hashes'][cid]
            responses[cid]=result
            (output/'responses'/f'{cid}.json').write_text(json.dumps(result,indent=2)+'\n')
            print(cid,result['status'],flush=True)
    # Labels are evaluation-only; predictions above are already sealed on disk.
    scores=[];errors=[];correct=valid=0;point_rows=[]
    for case in cases:
        q=questions[case['question_id']];ref=labels[case['id']];raw=responses[case['id']]
        pred,invalid=parse_awards(raw.get('response',{}),q['criteria'],primitive=a.primitive)
        valid+=len(pred);prediction=sum(x['awarded'] for x in pred.values()) if len(pred)==9 else None
        wrong=[]
        for point in q['criteria']:
            truth=ref['points'][point];award=pred.get(point,{}).get('awarded')
            match=award==truth;correct+=match
            point_rows.append({'case_id':case['id'],'point':point,'predicted':award,'official':truth,'correct':match,'error':invalid.get(point)})
            if not match:
                wrong.append(point)
                errors.append({'case_id':case['id'],'point':point,'official_criterion_and_rules':point_rules(q,point),
                               'official_scope':q.get('rubric_scopes',{}).get(point),
                               'literal_code_with_lines':'\n'.join(f'{i}: {line}' for i,line in enumerate(case['response'].splitlines(),1)),
                               'prediction':pred.get(point),'original_model_answer':raw.get('response',{}).get('answers',{}).get(point),
                               'official_awarded':truth,'official_evidence':ref.get('point_label_evidence',{}).get(point),
                               'official_commentary':ref.get('commentary'),'source_url':ref['source_url'],
                               'transcription_uncertainties':case.get('transcription_uncertainties',[]),
                               'cause':'No generated model rationale; this records a demonstrated mismatch, not its hidden cause.'})
        scores.append({'id':case['id'],'predicted_score':prediction,'reference_score':ref['total_score'],
                       'exact':prediction==ref['total_score'],'wrong_points':wrong,
                       'cancelling_point_errors':prediction==ref['total_score'] and bool(wrong),'invalid_points':invalid})
    models=sorted({row.get('response',{}).get('model','not_returned') for row in responses.values() if row['status']=='ok'})
    exact=sum(row['exact'] for row in scores)
    result={'role':manifest['role'],'n_responses':10,'expected_points':90,'attempted_points':90,
            'correct_points':correct,'invalid_points':90-valid,'exact_count':exact,'exact_agreement':exact/10,
            'target_7_of_10_met':exact>=7,'complete_responses':sum(row['predicted_score'] is not None for row in scores),
            'within_one_count':sum(row['predicted_score'] is not None and abs(row['predicted_score']-row['reference_score'])<=1 for row in scores),
            'models_returned':models,'api_request_attempts':sum(len(r.get('attempts',[])) for r in responses.values()),
            'usage':{'input_tokens':sum(r.get('response',{}).get('usage',{}).get('input_tokens',0) for r in responses.values()),
                     'output_tokens':sum(r.get('response',{}).get('usage',{}).get('output_tokens',0) for r in responses.values())},
            'scores':scores,'point_decisions':point_rows,
            'limitations':['Inspected development cohort; no untouched-test or general human-replacement claim.','Manual prepared text; automated handwriting OCR is not implemented.','No penalty assessment; keep any penalty-bearing total failure.','Hosted API depends on provider availability and a valid credential.','Provider confidence is not AP-grading calibration evidence.']}
    (output/'metrics.json').write_text(json.dumps(result,indent=2)+'\n')
    (output/'point-evidence.json').write_text(json.dumps({'wrong_points':errors,'include_cancelling_point_errors':True,'rationale_available':False},indent=2)+'\n')
    print(json.dumps({k:result[k] for k in ['exact_count','n_responses','correct_points','expected_points','invalid_points','models_returned','usage']}),flush=True)

if __name__=='__main__':main()
