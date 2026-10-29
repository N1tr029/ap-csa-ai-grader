"""Invented frozen-test fixtures only: never official reserved exam content."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from csa_grader.core import digest, load_dataset
from csa_grader.pointwise import apply_question_contracts, point_messages, VERSION
from csa_grader.penalties import penalty_tasks, score_with_penalties
from csa_grader.frozen_benchmark import file_sha256, inference_sources, generation_policy
from grade_pointwise import load_profile
from freeze_candidate import verify_validation_inputs
from score_published_test import score_run


class FrozenPenaltyTests(unittest.TestCase):
    def make_fixture(self,folder):
        # Policy comes from already-inspected 2021 development data. All code,
        # awards, and fabricated 2023-named identities here are unit fixtures.
        q,_,_=load_dataset(ROOT/'data/development-multiyear-v4')
        question={'criteria':{f'p{i}':'invented criterion' for i in range(1,10)},
                  'rubric_scopes':{f'p{i}':{'part':None,'heading':'Whole class response','source_page':1} for i in range(1,10)},
                  'policy':q['2021-q1']['policy']}
        ids=[f'2023-q{n}-{letter}' for n in range(1,5) for letter in 'ABC']
        metadata={f'2023-q{n}':question for n in range(1,5)}
        (folder/'scoring_metadata.json').write_text(json.dumps(metadata))
        predictions,labels=[],[];hashes={}
        for index,cid in enumerate(ids):
            records={}
            for code in 'vwxyz':
                key='whole-'+code
                record={'status':'ok','applicable':index==0 and code=='y','raw':'true' if index==0 and code=='y' else 'false'}
                if index==1 and code=='x':record={'status':'error','error':'synthetic invalid output','raw':'maybe'}
                path=folder/'penalties'/cid/(key+'.json');path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(record));hashes[str(path.relative_to(folder))]=file_sha256(path);records[key]=record
            points={f'p{i}':True for i in range(1,10)}
            incomplete=index==1;score=None if incomplete else score_with_penalties(question,points,records)
            predictions.append({'id':cid,'points':points,'failed_points':{},'complete':not incomplete,
                'predicted_score':None if incomplete else score['total_score'],'penalty':None if incomplete else score['penalty'],
                'penalty_flags':{k:r['applicable'] for k,r in records.items() if r['status']=='ok'},
                'failed_penalties':{k:r['error'] for k,r in records.items() if r['status']!='ok'},'penalty_details':score})
            labels.append({'id':cid,'points':points,'penalty':int(index==0),'total_score':8 if index==0 else 9})
        manifest={'role':'registered frozen published-score test','year':2023,'automatic_penalties':True,
                  'candidate_sha256':'a'*64,'input_sha256':{},'case_ids':ids}
        (folder/'manifest.json').write_text(json.dumps(manifest))
        (folder/'predictions.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in predictions))
        (folder/'reference_labels.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in labels))
        proof={'candidate_sha256':'a'*64,'input_sha256':{},'point_sha256':{},'penalty_sha256':hashes,
               'scoring_metadata_sha256':file_sha256(folder/'scoring_metadata.json'),
               'predictions_sha256':file_sha256(folder/'predictions.jsonl'),'manifest_sha256':file_sha256(folder/'manifest.json')}
        (folder/'prediction_complete.json').write_text(json.dumps(proof))

    def test_net_scores_use_penalties_and_invalid_penalty_counts_as_failure(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);self.make_fixture(folder)
            result,assessment=score_run(ROOT,folder,folder/'reference_labels.jsonl')
            self.assertEqual(result['n_responses'],12);self.assertEqual(result['exact_count'],11)
            self.assertEqual(result['failed_penalty_decisions'],1)
            self.assertEqual(result['scores'][0]['predicted_score'],8)
            self.assertFalse(result['scores'][1]['complete'])
            self.assertEqual(assessment['failed_responses_counted_as_incorrect'],1)

    def test_penalty_evidence_is_verified_before_labels_are_opened(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);self.make_fixture(folder)
            (folder/'penalties/2023-q1-A/whole-y.json').write_text('altered')
            original=Path.read_text
            def read(path,*args,**kwargs):
                if path.name=='reference_labels.jsonl':self.fail('Reference file opened before evidence validation')
                return original(path,*args,**kwargs)
            with patch.object(Path,'read_text',read):
                with self.assertRaisesRegex(ValueError,'Penalty evidence changed'):score_run(ROOT,folder,folder/'reference_labels.jsonl')

    def test_freeze_and_profile_validate_penalty_generation_and_inputs(self):
        q,c,g=load_dataset(ROOT/'data/development-multiyear-v4')
        contract=ROOT/'data/question_contracts_v8_ordered.json';q=apply_question_contracts(q,json.loads(contract.read_text()))
        cases=[c[0]];question=q[cases[0]['question_id']]
        flags={'full_policy':True,'primary_view':True,'compact_contract':True,'binary_output':True,'ap_keyword_case':True}
        m={'version':VERSION,'max_tokens':1,'binary_output':True,'automatic_penalties':True,'ap_keyword_case':True,
           'full_policy':True,'primary_scoring_view':True,'compact_contract':True,
           'inference_sha256':inference_sources(ROOT),'generation_policy':generation_policy(True,False,True),
           'data_hash':digest({'questions':q,'cases':cases,'gold':g}),'case_ids':[r['id'] for r in cases],
           'input_hashes':{r['id']:{p:digest(point_messages(q[r['question_id']],r,p,**flags)) for p in q[r['question_id']]['criteria']} for r in cases},
           'penalty_input_hashes':{r['id']:{t['id']:digest(t['messages']) for t in penalty_tasks(q[r['question_id']],r,compact_contract=True)} for r in cases}}
        verify_validation_inputs(ROOT,m,ROOT/'data/development-multiyear-v4',contract)
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/'profile.json';p.write_text(json.dumps(m));_,profile=load_profile(p);self.assertTrue(profile['automatic_penalties'])
            broken={**m,'generation_policy':generation_policy(True,False,False)};p.write_text(json.dumps(broken))
            with self.assertRaises(ValueError):load_profile(p)
        task=next(iter(m['penalty_input_hashes'][cases[0]['id']]))
        m['penalty_input_hashes'][cases[0]['id']][task]='changed'
        with self.assertRaisesRegex(ValueError,'Penalty inputs changed'):verify_validation_inputs(ROOT,m,ROOT/'data/development-multiyear-v4',contract)


if __name__=='__main__':unittest.main()
