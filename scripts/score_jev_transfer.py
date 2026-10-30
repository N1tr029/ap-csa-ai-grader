"""Audit frozen first-transfer predictions against explicit published references."""
import json,hashlib,sys
from datetime import datetime,timezone
from pathlib import Path

def main():
    root=Path(__file__).resolve().parents[1];sys.path[:0]=[str(root/'src'),str(root/'scripts')]
    from csa_grader.core import load_dataset,digest
    from csa_grader.pointwise import point_rules
    from jev_client import parse_awards,build_payload
    run=root/'runs/jev-frozen-transfer-v1-2019';frozen=json.loads((root/'research/jev-frozen-transfer-candidate-v1.json').read_text())
    q,cases,labels=load_dataset(root/frozen['input_data'])
    predictions={x['id']:x for x in map(json.loads,(run/'predictions.jsonl').read_text().splitlines())}
    manifest=json.loads((run/'prediction-manifest.json').read_text())
    for name,sha in manifest['evidence_sha256'].items():assert hashlib.sha256((run/name).read_bytes()).hexdigest()==sha
    for name,sha in frozen['source_sha256'].items():assert hashlib.sha256((root/name).read_bytes()).hexdigest()==sha
    scores=[];evidence=[];correct=valid=0
    for case in cases:
        cid=case['id'];question=q[case['question_id']];truth=labels[cid];pred=predictions[cid]
        request=json.loads((run/'requests'/f'{cid}.json').read_text());raw=json.loads((run/'responses'/f'{cid}.json').read_text())
        assert digest(request)==raw['input_hash']==manifest['input_hashes'][cid]
        assert request==build_payload(question,case,model=frozen['requested_model'],primitive=frozen['primitive'],reading_guide=frozen['reading_guide'])
        if raw.get('response',{}).get('model')==frozen['expected_returned_model']:
            points,errors=parse_awards(raw.get('response',{}),question['criteria'],primitive=frozen['primitive'],threshold=frozen['threshold'])
            assert points==pred['points'] and errors==pred['failed_points']
        valid+=len(pred['points']);wrong=[]
        for p in question['criteria']:
            award=pred['points'].get(p,{}).get('awarded');match=award==truth['points'][p];correct+=match
            if not match:
                wrong.append(p)
                evidence.append({'case_id':cid,'point':p,'model_awarded':award,'official_awarded':truth['points'][p],
                    'official_rule':point_rules(question,p),'official_scope':question['rubric_scopes'][p],
                    'literal_code_with_lines':'\n'.join(f'{i}: {s}' for i,s in enumerate(case['response'].splitlines(),1)),
                    'model_answer':raw.get('response',{}).get('answers',{}).get(p),
                    'official_explicit_award':truth['point_label_evidence'][p],'source_url':truth['source_url'],
                    'source_pages':truth['source_pages'],'transcription_uncertainties':case.get('transcription_uncertainties',[]),
                    'model_rationale_available':False})
        expected=sum(v['awarded'] for v in pred['points'].values()) if len(pred['points'])==9 else None
        assert expected==pred['rubric_total']
        exact=expected==truth['total_score']
        scores.append({'id':cid,'predicted_score':expected,'reference_score':truth['total_score'],
                       'exact':exact,'wrong_points':wrong,'cancelling_point_errors':exact and bool(wrong),
                       'reference_penalty':truth.get('penalty',0),'invalid_points':pred['failed_points']})
    n=len(cases);exact=sum(x['exact'] for x in scores)
    metrics={'created_at':datetime.now(timezone.utc).isoformat(),'role':'First separate nine-response transfer check, frozen before labels. Outside project threshold/prompt tuning; public pretraining exposure unknown.',
        'requested_model':frozen['requested_model'],'expected_returned_model':frozen['expected_returned_model'],'threshold':frozen['threshold'],
        'n_responses':n,'expected_points':n*9,'attempted_points':n*9,'correct_points':correct,'invalid_points':n*9-valid,
        'exact_count':exact,'exact_agreement':exact/n,'within_one_count':sum(x['predicted_score'] is not None and abs(x['predicted_score']-x['reference_score'])<=1 for x in scores),
        'complete_responses':sum(x['predicted_score'] is not None for x in scores),'scores':scores,
        'exact_totals_with_cancelling_point_errors':sum(x['cancelling_point_errors'] for x in scores),
        'model_or_threshold_tuned_on_these_labels':False,'prediction_seal':manifest['sealed_evidence_digest'],
        'limitations':['Nine selected public examples, not a population accuracy estimate.','Handwriting was visually transcribed; automated OCR is not implemented.','Known ten-response 7/10 threshold fit is training replay, with two cancelling-error totals.','General penalties are not assessed; any corresponding score failure remains in the denominator.','2023 registered test and all 2026 content remain reserved; prior limited 2023 topic/policy excerpt disclosure remains.']}
    for path,value in [(run/'metrics.json',metrics),(run/'point-evidence.json',{'all_wrong_point_evidence':evidence,'rationale_available':False,'include_cancelling_point_errors':True})]:
        if path.exists():raise ValueError('Preserve first scored transfer result')
        path.write_text(json.dumps(value,indent=2)+'\n')
    print(json.dumps({k:metrics[k] for k in ['exact_count','n_responses','correct_points','expected_points','invalid_points','within_one_count','exact_totals_with_cancelling_point_errors']}))

if __name__=='__main__':main()
