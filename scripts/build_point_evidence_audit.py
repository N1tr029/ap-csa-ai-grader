"""Build a post-evaluation evidence report; never alter predictions or infer hidden reasoning."""
import argparse
import json
import re
import sys
from datetime import datetime,timezone
from pathlib import Path


def original_scope_lines(code,part):
    lines=code.splitlines()
    if part:
        markers=[(i,m[1].lower()) for i,line in enumerate(lines) if (m:=re.search(r'//\s*Part\s*\(([a-z])\)',line,re.I))]
        starts=[i for i,label in markers if label==part]
        if len(starts)==1:
            start=starts[0];end=next((i for i,label in markers if i>start),len(lines))
            return start+1,end,lines[start:end]
    return 1,len(lines),lines


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--project',type=Path,default=Path(__file__).resolve().parents[1]);parser.add_argument('--run',type=Path,required=True);parser.add_argument('--data',type=Path,default=Path('data/rubric-only-2022-v1'));parser.add_argument('--output-prefix',type=Path,default=Path('research/round-14b-point-evidence'));args=parser.parse_args();root=args.project.resolve();run=root/args.run
    sys.path[:0]=[str(root/'src'),str(root/'scripts')]
    from csa_grader.core import load_dataset,digest
    from csa_grader.pointwise import parse_point,point_rules
    from freeze_candidate import verify_validation_inputs
    metrics=json.loads((run/'metrics.json').read_text());manifest=json.loads((run/'manifest.json').read_text());verify_validation_inputs(root,manifest,root/args.data)
    q,c,g=load_dataset(root/args.data);cases={row['id']:row for row in c}
    if len(manifest['case_ids'])!=10 or metrics['n_responses']!=10 or metrics['attempted_points']!=90:raise ValueError('Require the complete registered ten-case development check')
    records=[];case_summaries=[];correct=failed=0
    for score in metrics['scores']:
        cid=score['id'];case=cases[cid];question=q[case['question_id']];predictions={};wrong=[]
        for point,truth in g[cid]['points'].items():
            raw_path=run/'points'/f'{cid}-{point}.json';request_path=run/'requests'/f'{cid}-{point}.json'
            raw=json.loads(raw_path.read_text());request=json.loads(request_path.read_text())
            if digest(request['messages'])!=request['input_hash'] or request['input_hash']!=manifest['input_hashes'][cid][point]:raise ValueError('Saved request does not match validated inputs')
            award=None
            if raw['status']=='ok':
                award=parse_point(raw['raw'],binary_output=True)['awarded']
                if award!=raw['prediction']['awarded']:raise ValueError('Parsed decision differs from saved raw output')
                predictions[point]=award;correct+=award==truth
            else:failed+=1
            if award!=truth:wrong.append(point)
            scope=question.get('rubric_scopes',{}).get(point,{})
            start,end,code_lines=original_scope_lines(case['response'],scope.get('part'))
            commentary=g[cid]['commentary'];number=point[1:]
            sentences=re.split(r'(?<=[.!?])\s+(?=[A-Z])',commentary)
            mentions=[sentence for sentence in sentences if re.search(r'\bpoint\s*'+number+r'\b',sentence,re.I)]
            records.append({'case_id':cid,'point':point,'is_error':award!=truth,'official_criterion':question['criteria'][point],
                'official_target_rules':point_rules(question,point),'official_scope':scope,'model_awarded':award,'official_awarded':truth,
                'original_model_output':raw.get('raw'),'original_model_rationale_available':False,
                'model_request_path':str(request_path.relative_to(root)),'model_output_path':str(raw_path.relative_to(root)),'model_input_hash':request['input_hash'],
                'code_evidence':{'start_line':start,'end_line':end,'literal_lines':code_lines,'selection':'Full original official part or whole class; context is preserved and no code is repaired.'},
                'official_commentary_point_mentions':mentions,'official_commentary_full':commentary,'official_source':g[cid].get('source_url'),
                'transcription_uncertainties':case.get('transcription_uncertainties',[]),
                'demonstrated_mismatch':('Failed inference, counted as an error.' if award is None else 'Model '+('awarded' if award else 'denied')+' this point; College Board '+('awarded' if truth else 'denied')+' it.') if award!=truth else None,
                'cause_hypothesis':'Not established by the binary output; use the rule/code evidence to investigate.' if award!=truth else None})
        complete=len(predictions)==9;total=sum(predictions.values()) if complete else None
        if complete!=score['complete'] or total!=score['predicted_score']:raise ValueError('Replayed total differs from original score')
        case_summaries.append({**score,'wrong_points':wrong,'matching_total_with_point_errors':complete and total==score['reference_score'] and bool(wrong)})
    errors=[row for row in records if row['is_error']]
    if correct/90!=metrics['point_accuracy_all_attempts'] or failed!=metrics['failed_points']:raise ValueError('Point audit differs from completed metrics')
    exact=sum(row['complete'] and row['predicted_score']==row['reference_score'] for row in case_summaries)
    if exact!=metrics['exact_count']:raise ValueError('Exact-score audit differs from completed metrics')
    report={'created_at':datetime.now(timezone.utc).isoformat(),'role':'Post-test evidence audit; original predictions and metrics are unchanged','run':str(run.relative_to(root)),
        'exact_count':exact,'n_responses':10,'correct_points':correct,'attempted_points':90,'failed_points':failed,'wrong_point_count':len(errors),
        'target_7_of_10_achieved':exact>=7,'case_summaries':case_summaries,'point_decisions':records,
        'reasoning_limit':'The model returned a boolean per point, not a rationale. These are observed rule/code mismatches. Any proposed causal explanation must be labeled as a hypothesis.',
        'next_action':'Below target: present evidence and wait for user direction before further model changes.' if exact<7 else 'Target met: update the authorized poster, milestone report and walkthrough script with verified development results.',
        'reserved_2023_responses_or_scores_opened':False,'reserved_2026_content_opened':False}
    out=root/args.output_prefix
    if out.with_suffix('.json').exists() or out.with_suffix('.txt').exists():raise ValueError('Preserve the earlier audit; choose another output prefix')
    out.with_suffix('.json').write_text(json.dumps(report,indent=2)+'\n')
    text=['CRITERION EVIDENCE AUDIT',f'Completed development result: {exact}/10 exact totals; {correct}/90 point decisions.',report['reasoning_limit'],'Original score files are unchanged.','']
    for case in case_summaries:text.append(f"{case['id']}: predicted {case['predicted_score']}; official {case['reference_score']}; wrong points {', '.join(case['wrong_points']) or 'none'}"+(' [matching total contains point errors]' if case['matching_total_with_point_errors'] else ''))
    for row in errors:
        text+=['','='*72,row['case_id']+' '+row['point'],row['demonstrated_mismatch'],'Official scope: '+json.dumps(row['official_scope']),
               'OFFICIAL TARGET CRITERION AND EXCEPTIONS',row['official_target_rules'],'ORIGINAL STUDENT CODE IN THAT PART (line numbers preserved)']
        text.extend(f'{i:>3} {line}' for i,line in enumerate(row['code_evidence']['literal_lines'],row['code_evidence']['start_line']))
        text+=['OFFICIAL COMMENTARY: '+' '.join(row['official_commentary_point_mentions'] or [row['official_commentary_full']]),'SOURCE: '+str(row['official_source']),
               'ORIGINAL MODEL OUTPUT: '+str(row['original_model_output']),'SAVED PROMPT: '+row['model_request_path'],'CAUSE: '+str(row['cause_hypothesis'])]
    out.with_suffix('.txt').write_text('\n'.join(text)+'\n')
    print(json.dumps({key:report[key] for key in ['exact_count','n_responses','correct_points','wrong_point_count','target_7_of_10_achieved']}))


if __name__=='__main__':main()
