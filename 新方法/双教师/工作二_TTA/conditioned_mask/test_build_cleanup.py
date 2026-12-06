#!/usr/bin/env python3
"""Test cleanup when a compiler leader exits before its descendant."""
import importlib.util
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import time
import unittest
from unittest import mock

spec = importlib.util.spec_from_file_location('private_build', Path(__file__).with_name('build_private_torkit.py'))
build = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build)


class CleanupTest(unittest.TestCase):
    def test_exited_leader_term_ignoring_descendant_is_killed(self):
        with tempfile.TemporaryDirectory(prefix='n5_owned_group_') as folder:
            ready = Path(folder)/'ready'
            child_code = "import os,signal,sys,time; from pathlib import Path; signal.signal(signal.SIGTERM,signal.SIG_IGN); Path(sys.argv[1]).write_text(str(os.getpid())); time.sleep(30)"
            leader_code = "import subprocess,sys,time; from pathlib import Path; subprocess.Popen([sys.executable,'-I','-c',sys.argv[1],sys.argv[2]]); deadline=time.monotonic()+5\nwhile not Path(sys.argv[2]).exists() and time.monotonic()<deadline: time.sleep(.01)"
            leader = subprocess.Popen([sys.executable, '-I', '-c', leader_code, child_code, str(ready)],
                                      start_new_session=True)
            real_kill = os.killpg
            signals = []
            try:
                leader.wait(timeout=10)
                self.assertTrue(ready.exists())
                self.assertTrue(build.group_alive(leader.pid))

                def kill(pgid, sig):
                    self.assertEqual(pgid, leader.pid)
                    signals.append(sig)
                    return real_kill(pgid, sig)

                with mock.patch.object(build.os, 'killpg', side_effect=kill):
                    build.stop(leader, grace_seconds=0.1)
                self.assertFalse(build.group_alive(leader.pid))
                self.assertEqual(signals, [signal.SIGTERM, signal.SIGKILL])
                self.assertEqual(leader.returncode, 0)
            finally:
                if build.group_alive(leader.pid):
                    real_kill(leader.pid, signal.SIGKILL)
                leader.wait(timeout=5)


if __name__ == '__main__':
    unittest.main(verbosity=2)
