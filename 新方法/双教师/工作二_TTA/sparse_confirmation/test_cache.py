#!/usr/bin/env python3
"""Check the confirmation wrapper's identity adaptation without loading a model."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent
SPEC = importlib.util.spec_from_file_location('_confirmation_cache_test', HERE / 'cache.py')
CACHE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(CACHE)


def fixture():
    return dict(scenes=[dict(physical_room='new%03d' % i) for i in range(24)],
                excluded_support_rooms=['support%03d' % i for i in range(191)],
                excluded_locked_rooms=['locked%02d' % i for i in range(7)],
                excluded_selection_rooms=['selected%02d' % i for i in range(12)],
                confirmation_role='disjoint_from_selection', selection_plan_sha256=CACHE.SELECTION_SHA,
                labels_read=False, selection_used_labels=False, selection_used_predictions=False)


class TestWrapper(unittest.TestCase):
    def test_bound_plan_and_room_exclusions(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'plan.json'
            value = fixture()
            path.write_text(json.dumps(value), encoding='utf-8')
            self.assertEqual(CACHE.confirmation_plan(path, CACHE.sha(path)), value)
            with self.assertRaises(ValueError):
                CACHE.confirmation_plan(path, '0' * 64)
            value['scenes'][0]['physical_room'] = value['excluded_selection_rooms'][0]
            path.write_text(json.dumps(value), encoding='utf-8')
            with self.assertRaises(ValueError):
                CACHE.confirmation_plan(path, CACHE.sha(path))

    def test_wrapper_and_reference_bound_separately(self):
        calls = []
        module = SimpleNamespace(execute=lambda: calls.append('source-execute'))
        def run(forwarded):
            self.assertEqual(module.SCENES, 24)
            self.assertEqual(module.PLAN_SHA, 'a' * 64)
            self.assertEqual(module.__file__, str((HERE / 'cache.py').resolve()))
            self.assertNotIn('--reference-worker', forwarded)
            module.execute()
            return 0
        module.main = run
        loader = SimpleNamespace(exec_module=lambda obj: None)
        with mock.patch.object(CACHE, 'sha', return_value=CACHE.REFERENCE_SHA) as digest, \
             mock.patch.object(CACHE, 'confirmation_plan'), \
             mock.patch.object(CACHE.importlib.util, 'spec_from_file_location', return_value=SimpleNamespace(loader=loader)), \
             mock.patch.object(CACHE.importlib.util, 'module_from_spec', return_value=module):
            result = CACHE.main(['--reference-worker', 'frozen.py', '--reference-worker-sha256', CACHE.REFERENCE_SHA,
                                 '--scene-plan', 'plan.json', '--scene-plan-sha256', 'a' * 64,
                                 '--worker-sha256', 'b' * 64])
        self.assertEqual(result, 0)
        self.assertEqual(calls, ['source-execute'])
        self.assertGreaterEqual(digest.call_count, 3)

    def test_changed_reference_refused_before_execution(self):
        with mock.patch.object(CACHE, 'sha', return_value='c' * 64):
            with self.assertRaises(ValueError):
                CACHE.main(['--reference-worker', 'frozen.py', '--reference-worker-sha256', CACHE.REFERENCE_SHA,
                            '--scene-plan', 'plan.json', '--scene-plan-sha256', 'a' * 64])


if __name__ == '__main__':
    unittest.main()
