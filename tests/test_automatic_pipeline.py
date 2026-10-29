"""CPU integration of real CLI paths with an invented deterministic model backend."""
import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'src'),str(ROOT/'scripts')]
from csa_grader.core import load_dataset
from csa_grader.frozen_benchmark import file_sha256
from score_published_test import score_run


def script(name):
    spec=importlib.util.spec_from_file_location(name+'_integration',ROOT/'scripts'/(name+'.py'))
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module


class AutomaticPipelineTests(unittest.TestCase):
    def test_evaluate_grade_predict_and_score_share_automatic_penalty_profile(self):
        # All question/code/award content below is invented. The ordinary 2021
        # policy is already inspected development material, not reserved content.
        questions,_,_=load_dataset(ROOT/'data/development-multiyear-v4')
        policy=questions['2021-q1']['policy']
        criteria={f'p{i}':'invented criterion' for i in range(1,10)}
        cells={p:{'criterion':text,'decision_rules':'Apply the invented criterion.',
                  'scope':{'part':'a' if int(p[1:])<=5 else 'b','heading':'inventedMethod','source_page':1}}
               for p,text in criteria.items()}
        code='Public int inventedMethod() { return 0; }'
        q={'id':'2021-q1','year':2021,'question_number':1,'max_score':9,'prompt':'Invented unit requirement',
           'criteria':criteria,'rubric':'\n'.join(p[1:]+' '+v for p,v in criteria.items()),'policy':policy}
        class Tokenizer:
            def apply_chat_template(self,messages,**kwargs):return json.dumps(messages)
        mx=types.ModuleType('mlx.core');mx.random=types.SimpleNamespace(seed=lambda seed:None);mx.clear_cache=lambda:None
        mlx=types.ModuleType('mlx');mlx.core=mx
        lm=types.ModuleType('mlx_lm');lm.load=lambda *args,**kwargs:(object(),Tokenizer())
        def generate(model,tok,prompt,**kwargs):
            return ('true' if 'TARGET GENERAL PENALTY' not in prompt or 'TARGET GENERAL PENALTY y:' in prompt else 'false'), {'method':'invented CPU test backend'}
        import csa_grader.local_generation as generation
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp);data=folder/'data';data.mkdir();model=folder/'model';model.mkdir()
            (model/'download-manifest.json').write_text(json.dumps({'repo':'invented-unit-model'}))
            (data/'questions.json').write_text(json.dumps([q]));(data/'responses.jsonl').write_text(json.dumps({'id':'2021-q1-A','question_id':'2021-q1','split':'development','response':code})+'\n')
            (data/'reference_labels.jsonl').write_text(json.dumps({'id':'2021-q1-A','points':{p:True for p in criteria},'penalty':1,'total_score':8})+'\n')
            contract=folder/'contracts.json';contract.write_text(json.dumps({'questions':{q['id']:{'year':2021,'contract':'Invented unit requirement','rubric_points':cells}}}))
            evaluation=folder/'evaluation';response=folder/'response.java';response.write_text(code)
            with patch.dict(sys.modules,{'mlx':mlx,'mlx.core':mx,'mlx_lm':lm}), patch.object(generation,'generate_answer',generate), patch('csa_grader.gpu_job.acquire_gpu_lock',return_value=None), contextlib.redirect_stdout(io.StringIO()):
                evaluate=script('evaluate_pointwise')
                args=['eval','--project',str(ROOT),'--data',str(data),'--contracts',str(contract),'--questions','2021-q1','--model',str(model),'--output',str(evaluation),'--binary-output','--automatic-penalties','--primary-scoring-view','--ap-keyword-case']
                with patch.object(sys,'argv',args):evaluate.main()
                metrics=json.loads((evaluation/'metrics.json').read_text());self.assertEqual(metrics['scores'][0]['predicted_score'],8);self.assertEqual(metrics['attempted_penalty_decisions'],10)
                grade=script('grade_pointwise');grade_path=folder/'grade.json'
                with patch.object(sys,'argv',['grade','--project',str(ROOT),'--data',str(data),'--contracts',str(contract),'--profile',str(evaluation/'manifest.json'),'--question','2021-q1','--response',str(response),'--model',str(model),'--output',str(grade_path)]):grade.main()
                result=json.loads(grade_path.read_text());self.assertEqual(result['total_score'],8);self.assertEqual(result['score']['penalty'],1);self.assertEqual(result['status'],'complete')
                # The fake frozen identities are unit fixtures, not real test data.
                inputs=folder/'synthetic-frozen-inputs';inputs.mkdir();reserved_questions=[{**q,'id':f'2023-q{n}','year':2023,'question_number':n} for n in range(1,5)]
                cases=[{'id':f'2023-q{n}-{letter}','question_id':f'2023-q{n}','response':code} for n in range(1,5) for letter in 'ABC']
                (inputs/'questions.json').write_text(json.dumps(reserved_questions));(inputs/'responses.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in cases))
                (inputs/'question_contracts.json').write_text(json.dumps({'questions':{r['id']:{'year':2023,'contract':'Invented unit requirement','rubric_points':cells} for r in reserved_questions}}))
                (inputs/'source_manifest.json').write_text(json.dumps({'input_sha256':{name:file_sha256(inputs/name) for name in ['questions.json','responses.jsonl','question_contracts.json']},'sources':[{'url':'https://example.test/invented.pdf','sha256':'b'*64}],'transcription_uncertainty':[]}))
                auth=types.SimpleNamespace(candidate={'validation_manifest':json.loads((evaluation/'manifest.json').read_text())},freeze_hash='a'*64,case_ids=[r['id'] for r in cases],question_ids={r['id'] for r in reserved_questions},check_question=lambda question:None)
                predict=script('predict_published_test');frozen=folder/'synthetic-frozen-run'
                with patch('csa_grader.frozen_benchmark.FrozenBenchmark',return_value=auth), patch.object(sys,'argv',['predict','--project',str(ROOT),'--candidate',str(folder/'invented-candidate.json'),'--inputs',str(inputs),'--model',str(model),'--output',str(frozen)]):predict.main()
                labels=folder/'synthetic-labels.jsonl';labels.write_text(''.join(json.dumps({'id':r['id'],'points':{p:True for p in criteria},'penalty':1,'total_score':8})+'\n' for r in cases))
                scored,assessment=score_run(ROOT,frozen,labels)
                self.assertEqual(scored['exact_count'],12);self.assertTrue(scored['automatic_penalties'])
                self.assertEqual(len(json.loads((frozen/'prediction_complete.json').read_text())['penalty_sha256']),120)


if __name__=='__main__':unittest.main()
