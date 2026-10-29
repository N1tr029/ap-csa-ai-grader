"""Prepare pointwise supervised data using only older released exams."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

def validation_question_ids(questions, requested=None):
    from csa_grader.pointwise import ensure_development_year
    selected = set(requested) if requested is not None else {qid for qid, q in questions.items() if q['question_number'] == 4}
    if not selected or not selected <= set(questions):
        raise ValueError('Validation question identities must exist and be nonempty')
    for qid in selected:
        ensure_development_year(questions[qid])
    return selected


def main():
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--data',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--extra-data',type=Path,action='append');p.add_argument('--validation-questions',nargs='+');p.add_argument('--contracts',type=Path);p.add_argument('--binary-output',action='store_true');p.add_argument('--automatic-penalties',action='store_true');p.add_argument('--penalty-annotations',type=Path);p.add_argument('--ap-keyword-case',action='store_true');p.add_argument('--control-flow-facts',action='store_true');p.add_argument('--primary-scoring-view',action='store_true');p.add_argument('--code-facts',action='store_true');p.add_argument('--normalize-ap-syntax',action='store_true');p.add_argument('--full-policy',action='store_true');p.add_argument('--model',type=Path,required=True);a=p.parse_args()
    if a.automatic_penalties and not a.binary_output:raise ValueError('Penalty tasks require binary supervision')
    if a.ap_keyword_case and not a.primary_scoring_view:raise ValueError('Keyword-case handling requires the primary AP view')
    sys.path.insert(0,str(a.project/'src'))
    from csa_grader.core import load_dataset, digest
    from csa_grader.pointwise import point_messages,commentary_reason,ensure_development_year,VERSION
    from transformers import AutoTokenizer
    q,cases,labels=load_dataset(a.data or a.project/'data/processed')
    for extra in a.extra_data or []:
        eq,ec,el=load_dataset(extra)
        if set(q)&set(eq) or {c['id'] for c in cases}&{c['id'] for c in ec}:raise ValueError('Duplicate question or response across datasets')
        q.update(eq);cases.extend(ec);labels.update(el)
    if a.contracts:
        from csa_grader.pointwise import apply_question_contracts
        q=apply_question_contracts(q,json.loads(a.contracts.read_text()))
    validation_ids=validation_question_ids(q,a.validation_questions)
    annotations=json.loads(a.penalty_annotations.read_text()) if a.penalty_annotations else {}
    tokenizer=AutoTokenizer.from_pretrained(str(a.model),local_files_only=True)
    # The dataset and inference must use the identical non-thinking chat template.
    tokenizer.init_kwargs['enable_thinking']=False
    train=[];valid=[];audit=[];maximum=0
    for case in cases:
        question=q[case['question_id']];ensure_development_year(question)
        split='valid' if question['id'] in validation_ids else 'train'
        for point in question['criteria']:
            messages=point_messages(question,case,point,full_policy=a.full_policy,code_facts=a.code_facts,normalize_ap=a.normalize_ap_syntax,primary_view=a.primary_scoring_view,compact_contract=bool(a.contracts),binary_output=a.binary_output,control_flow_facts=a.control_flow_facts,ap_keyword_case=a.ap_keyword_case)
            completion=labels[case['id']]['points'][point] if a.binary_output else {'awarded':labels[case['id']]['points'][point],'reason':commentary_reason(labels[case['id']],point)}
            row={'messages':messages+[{'role':'assistant','content':json.dumps(completion,ensure_ascii=False)}]}
            tokens=tokenizer.apply_chat_template(row['messages'],return_dict=False,enable_thinking=False)
            maximum=max(maximum,len(tokens))
            (train if split=='train' else valid).append(row)
            audit.append({'case_id':case['id'],'question_id':question['id'],'year':question['year'],'point':point,'split':split,'tokens':len(tokens),'input_hash':digest(messages)})
        if a.automatic_penalties:
            from csa_grader.penalties import penalty_tasks
            from penalty_training_labels import penalty_targets
            targets=penalty_targets(question,case['id'],labels[case['id']],annotations)
            for task in penalty_tasks(question,case,compact_contract=bool(a.contracts)):
                messages=task['messages']
                row={'messages':messages+[{'role':'assistant','content':json.dumps(targets[task['id']])}]}
                tokens=tokenizer.apply_chat_template(row['messages'],return_dict=False,enable_thinking=False)
                maximum=max(maximum,len(tokens));(train if split=='train' else valid).append(row)
                audit.append({'case_id':case['id'],'question_id':question['id'],'year':question['year'],'point':'penalty-'+task['id'],'task_kind':'general_penalty','split':split,'tokens':len(tokens),'input_hash':digest(messages)})
    a.output.mkdir(parents=True,exist_ok=True)
    for name,rows in [('train',train),('valid',valid)]:
        (a.output/(name+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in rows))
    manifest={'version':VERSION,'automatic_penalties':a.automatic_penalties,'ap_keyword_case':a.ap_keyword_case,'penalty_annotations_sha256':hashlib.sha256(a.penalty_annotations.read_bytes()).hexdigest() if a.penalty_annotations else None,'control_flow_facts':a.control_flow_facts,'binary_output':a.binary_output,'full_policy':a.full_policy,'code_facts':a.code_facts,'normalize_ap_syntax':a.normalize_ap_syntax,'primary_scoring_view':a.primary_scoring_view,'compact_contract':bool(a.contracts),'train_examples':len(train),'valid_examples':len(valid),'max_tokens':maximum,'reserved_year':2026,'validation_question_ids':sorted(validation_ids),'split':('Explicit development validation questions; other older questions train.' if a.validation_questions else 'Older question-number 4 families validate; other older questions train.')+' All are development data; registered 2023 responses/scores and the 2026 exam remain excluded.','rows':audit,'source_dataset_sha256':digest({'questions':q,'cases':cases,'labels':labels})}
    (a.output/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
    print(json.dumps({k:v for k,v in manifest.items() if k!='rows'}))

if __name__=='__main__':main()
