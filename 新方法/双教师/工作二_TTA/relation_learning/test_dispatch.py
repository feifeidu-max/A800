#!/usr/bin/env python3
"""Inject dispatcher faults using only owned CPU subprocesses and temporary locks."""
import contextlib
import fcntl
import importlib.util
import io
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest import mock


spec = importlib.util.spec_from_file_location('n4_dispatch', Path(__file__).with_name('dispatch_probe.py'))
dispatch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dispatch)


class DispatcherTests(unittest.TestCase):
    def test_state_write_failure_reaps_owned_child_before_unlock(self):
        with tempfile.TemporaryDirectory(prefix='n4_dispatch_test_') as folder:
            root = Path(folder)
            (root/'jobs').mkdir()
            lockpath = root/'gpu.lock'
            fixed = {'argv': [sys.executable, '-I', '-B', '-c', 'import time; time.sleep(300)']}
            (root/'jobs/probe.launch.json').write_text(json.dumps(fixed))
            real_save, real_popen, real_kill = dispatch.save, subprocess.Popen, os.killpg
            children, killed = [], []
            calls = [0]

            def launch(*args, **kwargs):
                child = real_popen(*args, **kwargs)
                children.append(child)
                return child

            def save(path, value):
                calls[0] += 1
                if calls[0] == 2:
                    self.assertIsNone(children[0].poll())
                    raise OSError('injected child-state write failure')
                real_save(path, value)

            def kill(pid, sig):
                self.assertEqual(pid, children[0].pid)
                with lockpath.open('a') as other:
                    with self.assertRaises(BlockingIOError):
                        fcntl.flock(other.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                killed.append((pid, sig))
                return real_kill(pid, sig)

            try:
                with mock.patch.object(dispatch, 'ROOT', root), \
                        mock.patch.object(dispatch, 'GPU_LOCK', lockpath), \
                        mock.patch.object(dispatch, 'specification', return_value=fixed), \
                        mock.patch.object(dispatch, 'save', side_effect=save), \
                        mock.patch.object(dispatch.subprocess, 'Popen', side_effect=launch), \
                        mock.patch.object(dispatch.os, 'killpg', side_effect=kill), \
                        mock.patch.object(sys, 'argv', ['dispatch_probe.py', '--worker']), \
                        contextlib.redirect_stdout(io.StringIO()):
                    rc = dispatch.main()
                self.assertEqual(rc, 1)
                self.assertEqual(len(children), 1)
                self.assertIsNotNone(children[0].poll())
                self.assertEqual(killed, [(children[0].pid, signal.SIGTERM)])
                state = json.loads((root/'jobs/probe.json').read_text())
                self.assertEqual(state['status'], 'failed')
                self.assertEqual(state['error'], 'injected child-state write failure')
                with lockpath.open('a') as other:
                    fcntl.flock(other.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            finally:
                for child in children:
                    if child.poll() is None:
                        real_kill(child.pid, signal.SIGKILL)
                    child.wait()

    def test_term_timeout_kills_and_reaps_only_owned_group(self):
        child = mock.Mock(pid=123456)
        child.poll.return_value = None
        child.wait.side_effect = [subprocess.TimeoutExpired('owned child', 15), -9]
        with mock.patch.object(dispatch.os, 'killpg') as kill:
            dispatch.stop_owned_child(child)
        self.assertEqual(kill.call_args_list, [mock.call(child.pid, signal.SIGTERM),
                                               mock.call(child.pid, signal.SIGKILL)])
        self.assertEqual(child.wait.call_args_list, [mock.call(timeout=15), mock.call()])

    def test_finished_child_is_reaped_without_signal(self):
        child = mock.Mock(pid=123456)
        child.poll.return_value = 0
        with mock.patch.object(dispatch.os, 'killpg') as kill:
            dispatch.stop_owned_child(child)
        kill.assert_not_called()
        child.wait.assert_called_once_with()


if __name__ == '__main__':
    unittest.main(verbosity=2)
