"""Evaluate a frozen local MLX base or adapter, keeping 2026 sealed."""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

def main():
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--data',type=Path);p.add_argument('--contracts',type=Path);p.add_argument('--model',type=Path,required=True);p.add_argument('--adapter',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--questions',nargs='+',default=['2025-q4']);p.add_argument('--limit',type=int);p.add_argument('--primary-scoring-view',action='store_true');p.add_argument('--normalize-ap-syntax',action='store_true');p.add_argument('--code-facts',action='store_true');p.add_argument('--full-policy',action='store_true');p.add_argument('--thinking',action='store_true');p.add_argument('--point',action='append');p.add_argument('--evidence-first',action='store_true');p.add_argument('--acceptance-reader',action='store_true');p.add_argument('--binary-output',action='store_true');p.add_argument('--control-flow-facts',action='store_true');p.add_argument('--self-review',action='store_true');p.add_argument('--thinking-budget',type=int);p.add_argument('--max-tokens',type=int,default=256);p.add_argument('--study-role',choices=['development-validation','training-replay'],default='development-validation');a=p.parse_args()
    study_role='training replay correction cohort; not independent validation or final trial' if a.study_role=='training-replay' else 'development validation; not the 2026 final trial'
    if a.acceptance_reader and (a.thinking or a.self_review):raise ValueError('Acceptance reader is a single direct non-thinking JSON pass')
    if a.self_review and (not a.evidence_first or a.binary_output or a.thinking):raise ValueError('Self-review requires non-thinking evidence-first JSON output')
    if a.binary_output:
        if a.evidence_first or (a.thinking and a.thinking_budget is None):raise ValueError('Invalid binary inference profile')
        a.max_tokens=1
    if a.thinking_budget is not None and (not a.thinking or not 32<=a.thinking_budget<=4096):raise ValueError('Invalid reasoning budget')
    os.environ['HF_HUB_OFFLINE']='1';os.environ['HF_DATASETS_OFFLINE']='1'
    sys.path.insert(0,str(a.project/'src'))
    from csa_grader.core import load_dataset,digest
    from csa_grader.pointwise import point_messages,parse_point,verify_evidence,VERSION
    q,cases,gold=load_dataset(a.data or a.project/'data/processed')
    if a.contracts:
        from csa_grader.pointwise import apply_question_contracts
        q=apply_question_contracts(q,json.loads(a.contracts.read_text()))
    cases=[c for c in cases if c['question_id'] in a.questions]
    if not cases:raise ValueError('No cases selected')
    if a.limit:cases=cases[:a.limit]
    def request_messages(question,case,point):
        messages=point_messages(question,case,point,evidence_first=a.evidence_first,full_policy=a.full_policy,code_facts=a.code_facts,normalize_ap=a.normalize_ap_syntax,primary_view=a.primary_scoring_view,compact_contract=bool(a.contracts),binary_output=a.binary_output,control_flow_facts=a.control_flow_facts,acceptance_reader=a.acceptance_reader)
        return [{**m,'content':m['content'].replace('/no_think','')} for m in messages] if a.thinking else messages
    from csa_grader.frozen_benchmark import inference_sources, generation_policy
    adapter_hash=None
    if a.adapter:
        adapter_hash=hashlib.sha256((a.adapter/'adapters.safetensors').read_bytes()).hexdigest()
    identity={'version':VERSION,'inference_sha256':inference_sources(a.project),'generation_policy':generation_policy(a.binary_output,a.self_review),'backend':'mlx','control_flow_facts':a.control_flow_facts,'self_review':a.self_review,'official_rubric_scope':all(bool(q[c['question_id']].get('rubric_scopes')) for c in cases),'model_manifest':json.loads((a.model/'download-manifest.json').read_text()),'adapter_sha256':adapter_hash,'max_tokens':a.max_tokens,'temperature':0.6 if a.thinking else 0,'thinking':a.thinking,'thinking_budget':a.thinking_budget,'binary_output':a.binary_output,'answer_temperature':0 if a.binary_output or a.thinking_budget else (0.6 if a.thinking else 0),'evidence_first':a.evidence_first,'acceptance_reader':a.acceptance_reader,'full_policy':a.full_policy,'code_facts':a.code_facts,'normalize_ap_syntax':a.normalize_ap_syntax,'primary_scoring_view':a.primary_scoring_view,'compact_contract':bool(a.contracts),'selected_points':a.point,'seed':42,'seed_scope':'reset before each point','top_p':0.95 if a.thinking else None,'top_k':20 if a.thinking else None,'data_hash':digest({'questions':q,'cases':cases,'gold':gold}),'case_ids':[c['id'] for c in cases],'input_hashes':{c['id']:{point:digest(request_messages(q[c['question_id']],c,point)) for point in q[c['question_id']]['criteria']} for c in cases},'study_role':study_role,'training_replay':a.study_role=='training-replay'}
    a.output.mkdir(parents=True,exist_ok=True)
    manifest=a.output/'manifest.json'
    if manifest.exists() and json.loads(manifest.read_text())['identity_hash']!=digest(identity):raise ValueError('Run identity differs; use a new output directory')
    manifest.write_text(json.dumps({**identity,'identity_hash':digest(identity)},indent=2)+'\n')
    from csa_grader.gpu_job import acquire_gpu_lock
    gpu_lock=acquire_gpu_lock('evaluation')
    import mlx.core as mx
    from mlx_lm import load
    from csa_grader.local_generation import generate_answer
    mx.random.seed(42)
    model,tok=load(str(a.model),adapter_path=str(a.adapter) if a.adapter else None,tokenizer_config={'trust_remote_code':False})
    rows=[]
    for case in cases:
        question=q[case['question_id']]
        for point in question['criteria']:
            if a.point and point not in a.point:continue
            path=a.output/'points'/f'{case["id"]}-{point}.json';path.parent.mkdir(exist_ok=True)
            if path.exists():
                row=json.loads(path.read_text());rows.append(row);continue
            messages=request_messages(question,case,point)
            mx.random.seed(42)
            prompt=tok.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,enable_thinking=a.thinking)
            begin=time.monotonic()
            request_file=a.output/'requests'/f'{case["id"]}-{point}.json';request_file.parent.mkdir(exist_ok=True)
            request_file.write_text(json.dumps({'messages':messages,'input_hash':digest(messages)},indent=2)+'\n')
            row={'case_id':case['id'],'point':point,'raw':None,'generated':None,'generation_metadata':None}
            try:
                generated,generation_metadata=generate_answer(model,tok,prompt,thinking=a.thinking,max_tokens=a.max_tokens,thinking_budget=a.thinking_budget,binary_output=a.binary_output,self_review=a.self_review,messages=messages)
                raw=generated.rsplit('</think>',1)[-1].strip() if '</think>' in generated else generated
                row.update(raw=raw,generated=generated,generation_metadata=generation_metadata)
                if a.thinking and '</think>' not in generated:raise ValueError('Reasoning did not finish before the output limit')
                prediction=parse_point(raw,binary_output=a.binary_output)
                if a.evidence_first:
                    from csa_grader.ap_syntax import scoring_view
                    view=scoring_view(case['response'],question['policy']) if a.normalize_ap_syntax or a.primary_scoring_view else None
                    prediction=verify_evidence(prediction,case['response'],normalized_code=view['code'] if view else None)
                row.update(status='ok',prediction=prediction)
            except (ValueError,TypeError,FloatingPointError) as exc:row.update(status='error',error=str(exc))
            row['elapsed_seconds']=round(time.monotonic()-begin,3)
            path.write_text(json.dumps(row,indent=2)+'\n');rows.append(row)
            print(case['id'],point,row['status'],row.get('prediction',{}).get('awarded'),row['elapsed_seconds'],flush=True)
            mx.clear_cache()
    correct=0;valid=0;errors=0;score_rows=[]
    for case in cases:
        subset=[r for r in rows if r['case_id']==case['id']];prediction=0;complete=len(subset)==len(q[case['question_id']]['criteria'])
        for row in subset:
            if row['status']!='ok':complete=False;errors+=1;continue
            valid+=1;award=row['prediction']['awarded'];prediction+=award
            correct+=award==gold[case['id']]['points'][row['point']]
        score_rows.append({'id':case['id'],'predicted_score':prediction if complete else None,'reference_score':gold[case['id']]['total_score'],'complete':complete})
    complete=[s for s in score_rows if s['complete']]
    penalty_references=sum(bool(gold[c['id']].get('penalty',0)) for c in cases)
    penalty_note=(f'{penalty_references} references have deductions that this point-only scorer does not assess; their score failures remain in the denominator.' if penalty_references else 'These references have zero deductions; general-penalty assessment is not validated.')
    result={'role':study_role,'training_replay':a.study_role=='training-replay','n_responses':len(cases),'attempted_points':len(rows),'expected_points':sum(len(q[c['question_id']]['criteria']) for c in cases),'correct_points':correct,'references_with_unassessed_penalties':penalty_references,'valid_points':valid,'failed_points':errors,'point_accuracy_all_attempts':correct/len(rows),'point_accuracy_valid':correct/valid if valid else None,'exact_count':sum(s['predicted_score']==s['reference_score'] for s in complete),'within_one_count':sum(abs(s['predicted_score']-s['reference_score'])<=1 for s in complete),'partial_point_probe':bool(a.point),'complete_responses':len(complete),'exact_agreement_all_attempts':None if a.point else sum(s['predicted_score']==s['reference_score'] for s in complete)/len(cases),'mae_complete':sum(abs(s['predicted_score']-s['reference_score']) for s in complete)/len(complete) if complete else None,'elapsed_seconds':sum(r.get('elapsed_seconds',0) for r in rows),'scores':score_rows,'limitations':['Correction-cohort training replay; no independent validation claim.' if a.study_role=='training-replay' else 'Only older public development data. No 2026 content used.',penalty_note,'No claim of calibrated confidence or real-exam readiness.']}
    (a.output/'metrics.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2),flush=True)

if __name__=='__main__':main()
