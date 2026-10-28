"""Prevent local training and evaluation processes from sharing the GPU at once."""
import atexit
import fcntl
import json
import os
import sys
import time
from pathlib import Path

_HELD=[]

def acquire_gpu_lock(role):
    path=Path.home()/'Library/Caches/csa-grader/gpu-job.lock'
    path.parent.mkdir(parents=True,exist_ok=True)
    handle=path.open('a+')
    try:fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:
        handle.close();raise RuntimeError('Another grader GPU job is active; wait for it to finish')
    handle.seek(0);handle.truncate()
    handle.write(json.dumps({'pid':os.getpid(),'role':role,'started_at':time.time(),'command':sys.argv})+'\n');handle.flush()
    _HELD.append(handle);atexit.register(handle.close)
    return handle
