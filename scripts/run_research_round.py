"""Run one bounded, sequential local training/evaluation round and record progress."""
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
    state={'config':str(a.config),'pid':os.getpid(),'status':'running','phase':'waiting','started_at':time.time(),'reserved_2026_opened':False}
    def save():state_path.write_text(json.dumps(state,indent=2)+'\n')
    save();py=sys.executable
    try:
        wait_for=config.get('wait_for_result')
        start=time.monotonic()
        while wait_for and not (root/wait_for).exists():
            if time.monotonic()-start>3600:raise RuntimeError('Prerequisite evaluation did not finish within one hour')
            time.sleep(10)
        for step in config['steps']:
            complete_manifest=step.get('skip_if_complete_manifest')
            if complete_manifest and Path(complete_manifest).exists() and json.loads(Path(complete_manifest).read_text()).get('status')=='complete':continue
            if step.get('skip_if_exists') and Path(step['skip_if_exists']).exists():continue
            state.update(phase=step['name'],log=str(logs/(step['name']+'.log')));save()
            with open(state['log'],'w') as output:
                child=subprocess.Popen([py,*step['args']],cwd=root,stdout=output,stderr=subprocess.STDOUT)
                state['child_pid']=child.pid;save()
                result=child.wait()
            if result:raise RuntimeError(f"{step['name']} failed with exit {result}; inspect the saved log")
        state.update(status='complete',phase='complete',finished_at=time.time());save()
    except BaseException as exc:
        state.update(status='failed',error=str(exc),finished_at=time.time());save();raise

if __name__=='__main__':main()
