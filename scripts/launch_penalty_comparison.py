"""Start the prepared profile comparison only after the primary round finishes.

This is a dependent local process in the same research task. It never opens
exam content, starts a second GPU owner, or changes the primary checkout.
"""
import argparse
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def locks_available(paths):
    handles = []
    try:
        for path in paths:
            handle = path.open('a+')
            handles.append(handle)
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except BlockingIOError:
        return False
    finally:
        for handle in handles:
            handle.close()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--primary',type=Path,required=True)
    parser.add_argument('--project',type=Path,default=Path(__file__).resolve().parents[1])
    parser.add_argument('--config',type=Path,default=Path('research/round-11-config.json'))
    parser.add_argument('--timeout',type=int,default=21600)
    args=parser.parse_args();root=args.project.resolve();state_path=root/'research/penalty-launcher-state.json'
    state={'pid':os.getpid(),'status':'waiting','primary':str(args.primary.resolve()),'project':str(root),'config':str(args.config),'started_at':time.time()}
    def save():state_path.write_text(json.dumps(state,indent=2)+'\n')
    save();deadline=time.monotonic()+args.timeout
    try:
        while True:
            previous=json.loads((args.primary/'research/active_round.json').read_text())
            if previous['config']!='research/round-9-10-config.json':raise ValueError('Primary research plan changed; inspect newer steering')
            if previous['status']=='validation_target_met':
                state.update(status='candidate_needs_freeze_audit',reason='Primary candidate reached its development threshold; do not start another comparison automatically');save();return
            if previous['status']=='failed' or previous.get('step_failures'):raise RuntimeError('Primary experiment failed; preserve and inspect it first')
            if previous['status']=='complete':
                if locks_available([args.primary/'research/round.lock',Path('/Users/hassanahmed/Library/Caches/csa-grader/gpu-job.lock')]):
                    break
                # The predecessor writes its completion state just before
                # exiting, so its round lock may still be held briefly.
                if time.monotonic()>deadline:raise TimeoutError('Predecessor locks did not become available')
                time.sleep(30)
                continue
            try:os.kill(previous['pid'],0)
            except ProcessLookupError:raise RuntimeError('Primary orchestrator disappeared before completion')
            if time.monotonic()>deadline:raise TimeoutError('Primary round did not complete within the bounded wait')
            time.sleep(30)
        adapter=Path('/Users/hassanahmed/Library/Caches/csa-grader/adapters/pointwise-v8-qwen25-coder-year-r1/run_manifest.json')
        if json.loads(adapter.read_text()).get('status')!='complete':raise ValueError('Required adapter is not complete')
        state.update(status='running',phase='new-profile base/adapted evaluation');save()
        result=subprocess.run([sys.executable,'-u','scripts/run_research_round.py','--project',str(root),'--config',str(args.config)],cwd=root)
        if result.returncode:raise RuntimeError('Prepared comparison failed; inspect its saved evidence')
        state.update(status='complete',finished_at=time.time());save()
    except BaseException as exc:
        state.update(status='failed',error=str(exc),finished_at=time.time());save();raise


if __name__=='__main__':main()
