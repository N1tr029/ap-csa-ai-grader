"""Wait for local space, then supervise the prepared bounded adapter run."""
import argparse
import fcntl
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path


def stop_owned_child(child):
    if child is not None and child.poll() is None:
        child.send_signal(signal.SIGINT)
        try:child.wait(timeout=20)
        except subprocess.TimeoutExpired:child.kill();child.wait()


def monitor_child(child,root,state,save,*,free_bytes=None,sleep=None):
    free_bytes=free_bytes or (lambda:shutil.disk_usage(root).free)
    sleep=sleep or time.sleep
    while child.poll() is None:
        available=free_bytes();state['observed_free_bytes']=available
        if available<300000000:
            stop_owned_child(child)
            raise RuntimeError('Stopped the owned training/evaluation round because free space fell below 300 MB; saved checkpoints and logs are preserved')
        save();sleep(5)
    return child.returncode


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--project',type=Path,default=Path(__file__).resolve().parents[1]);parser.add_argument('--timeout',type=int,default=21600);parser.add_argument('--config',default='research/round-14-rubric-acceptance-config.json');args=parser.parse_args();root=args.project.resolve()
    os.environ['PYTHONUNBUFFERED']='1'
    state_path=root/'research/training-launcher-state.json';minimum=1000000000
    state={'pid':os.getpid(),'status':'waiting_for_disk','minimum_free_bytes':minimum,'low_disk_stop_bytes':300000000,'config':args.config,'started_at':time.time()}
    def save():state_path.write_text(json.dumps(state,indent=2)+'\n')
    save();deadline=time.monotonic()+args.timeout;child=None
    try:
        while True:
            available=shutil.disk_usage(root).free;state['observed_free_bytes']=available
            if available>=minimum:
                handles=[]
                try:
                    for path in [root/'research/round.lock',Path('/Users/hassanahmed/Library/Caches/csa-grader/gpu-job.lock')]:
                        handle=path.open('a+');handles.append(handle);fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    break
                except BlockingIOError:state['status']='waiting_for_existing_job'
                finally:
                    for handle in handles:handle.close()
            else:state['status']='waiting_for_disk'
            save()
            if time.monotonic()>deadline:raise TimeoutError('Training not started: required disk space or locks did not become available within six hours')
            time.sleep(30)
        child=subprocess.Popen([sys.executable,'-u','scripts/run_research_round.py','--project',str(root),'--config',state['config']],cwd=root)
        state.update(status='running',child_pid=child.pid,phase='bounded training followed by identical-input evaluation');save()
        if monitor_child(child,root,state,save):raise RuntimeError('Training/evaluation did not complete; inspect preserved active state and logs')
        state.update(status='complete',finished_at=time.time());save()
    except BaseException as exc:
        stop_owned_child(child);state.update(status='failed',error=str(exc),finished_at=time.time());save();raise


if __name__=='__main__':main()
