"""Run bounded local experiments sequentially, preserving every completed result."""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main():
    p=argparse.ArgumentParser();p.add_argument('--project',type=Path,default=Path(__file__).resolve().parents[1]);p.add_argument('--config',type=Path,required=True);a=p.parse_args()
    root=a.project.resolve();config=json.loads(a.config.read_text())
    if config.get('reserved_exam_year')!=2026:raise ValueError('Reserved-year protocol is missing')
    lock=(root/'research/round.lock').open('a+')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise RuntimeError('Another research round is active')
    state_path=root/'research/active_round.json';logs=root/'research/logs';logs.mkdir(exist_ok=True)
    state={'config':str(a.config),'pid':os.getpid(),'status':'running','phase':'waiting','started_at':time.time(),'reserved_2026_opened':False,'reserved_2023_opened':False,'step_failures':[]}
    def save():
        protocol=json.loads((root/'research/benchmark_protocol.json').read_text())
        state['published_test_incidental_excerpt_exposure']=protocol['published_score_test'].get('incidental_excerpt_exposure',{}).get('occurred',False)
        state_path.write_text(json.dumps(state,indent=2)+'\n')
    def wait_for(path,seconds=3600):
        started=time.monotonic()
        while not Path(path).exists():
            if time.monotonic()-started>seconds:raise RuntimeError('Prerequisite did not become available: '+str(path))
            time.sleep(10)
    save();child=None
    try:
        if config.get('wait_for_result'):wait_for(root/config['wait_for_result'])
        for step in config['steps']:
            complete=step.get('skip_if_complete_manifest')
            if complete and Path(complete).exists() and json.loads(Path(complete).read_text()).get('status')=='complete':continue
            if step.get('skip_if_exists') and Path(step['skip_if_exists']).exists():continue
            required=step.get('requires_complete_manifest')
            if required and (not Path(required).exists() or json.loads(Path(required).read_text()).get('status')!='complete'):
                state.setdefault('skipped_steps',[]).append({'name':step['name'],'reason':'Required training did not complete'});save();continue
            for prerequisite in step.get('wait_for_files',[]):
                state.update(phase='waiting for '+step['name']);save();wait_for(prerequisite,step.get('wait_timeout_seconds',3600))
            state.update(phase=step['name'],log=str(logs/(step['name']+'.log')));save()
            with open(state['log'],'w') as output:
                child=subprocess.Popen([sys.executable,*step['args']],cwd=root,stdout=output,stderr=subprocess.STDOUT)
                state['child_pid']=child.pid;save();result=child.wait()
            if result:
                error={'step':step['name'],'exit_code':result,'log':state['log']}
                state['step_failures'].append(error);save()
                if step.get('continue_on_error'):continue
                raise RuntimeError(f"{step['name']} failed with exit {result}; inspect the saved log")
            if step.get('stop_if_target_met'):
                metrics=json.loads((root/step['metrics']).read_text())
                if (not metrics.get('partial_point_probe') and metrics['n_responses']>=config.get('minimum_validation_responses',6)
                        and metrics['exact_count']/metrics['n_responses']>=config.get('target_exact_agreement',.90)):
                    state.update(status='validation_target_met',phase='freeze candidate before published test',finished_at=time.time(),candidate_run=step['metrics']);save();return
        state.update(status='complete',phase='complete',finished_at=time.time());save()
    except BaseException as exc:
        if child is not None and child.poll() is None:
            child.terminate()
            try:child.wait(timeout=10)
            except subprocess.TimeoutExpired:child.kill();child.wait()
        state.update(status='failed',error=str(exc),finished_at=time.time());save();raise


if __name__=='__main__':main()
