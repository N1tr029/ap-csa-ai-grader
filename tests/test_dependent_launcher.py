"""The dependent launcher waits on predecessor/GPU locks without owning inference."""
import fcntl
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
from launch_penalty_comparison import locks_available


class DependentLauncherTests(unittest.TestCase):
    def test_busy_lock_is_waitable_and_partial_acquisitions_are_released(self):
        with tempfile.TemporaryDirectory() as tmp:
            paths=[Path(tmp)/'round.lock',Path(tmp)/'gpu.lock']
            with paths[1].open('a+') as owner:
                fcntl.flock(owner,fcntl.LOCK_EX|fcntl.LOCK_NB)
                self.assertFalse(locks_available(paths))
                with paths[0].open('a+') as probe:
                    fcntl.flock(probe,fcntl.LOCK_EX|fcntl.LOCK_NB)
                fcntl.flock(owner,fcntl.LOCK_UN)
                self.assertTrue(locks_available(paths))
            self.assertTrue(locks_available(paths))


if __name__=='__main__':unittest.main()
