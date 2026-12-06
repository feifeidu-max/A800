#!/usr/bin/env python3
"""CPU-only synthetic dispatch and supervision checks; no real SSH or experiment files."""
import ast
import importlib.util
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent


def load(name, filename):
    spec = importlib.util.spec_from_file_location(name, str(HERE / filename))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


D = load('_evaluation_dispatch_test', 'eval_dispatch.py')
S = load('_evaluation_supervisor_test', 'eval_supervise.py')


class FakeChild:
    pid = 42123
    def __init__(self, timeout=False):
        self.timeout = timeout
    def wait(self, timeout=None):
        if self.timeout:
            raise D.subprocess.TimeoutExpired('fake', timeout)
        return 0


class FakeHelper:
    def __init__(self):
        self.stopped = []
    def save(self, path, value):
        path.write_text(json.dumps(value), encoding='utf-8')
    def stop_owned_child(self, child):
        self.stopped.append(child.pid)


class EvaluationTest(unittest.TestCase):
    def test_external_binding_and_argv(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            for directory in ('plans_v1', 'runs', 'code_eval_dispatch_v1', 'supervision_eval_v1',
                              'code_evaluate_v1', 'code_v1'):
                (root / directory).mkdir()
            paths = dict(SELF=root / 'code_eval_dispatch_v1/eval_dispatch.py',
                         SUPERVISOR=root / 'supervision_eval_v1/eval_supervise.py',
                         EVALUATOR=root / 'code_evaluate_v1/evaluate.py', PREDICTION_WORKER=root / 'code_v1/run.py',
                         PLAN=root / 'plans_v1/scene_plan.json', PROTOCOL=root / 'protocol_v1.md',
                         REFERENCE=root / 'reference.py')
            for key, path in paths.items():
                path.write_text(key, encoding='utf-8')
            fixed = dict(PROTOCOL_SHA=D.sha(paths['PROTOCOL']), PLAN_SHA=D.sha(paths['PLAN']),
                         EVALUATOR_SHA=D.sha(paths['EVALUATOR']), PREDICTION_WORKER_SHA=D.sha(paths['PREDICTION_WORKER']),
                         REFERENCE_SHA=D.sha(paths['REFERENCE']))
            manifest_path = root / 'code_manifest_evaluate_v1.json'
            manifest = dict(schema_version=1, protocol_sha256=fixed['PROTOCOL_SHA'], plan_sha256=fixed['PLAN_SHA'],
                evaluator_sha256=fixed['EVALUATOR_SHA'], prediction_worker_sha256=fixed['PREDICTION_WORKER_SHA'],
                evaldispatcher_sha256=D.sha(paths['SELF']), evalsupervisor_sha256=D.sha(paths['SUPERVISOR']))
            manifest_path.write_text(json.dumps(manifest), encoding='utf-8')
            dirs = ('support_full_seed20261106_attempt1', 'select_seed20261106_attempt1',
                    'full_seed20261106_attempt1', 'full_seed20261107_attempt1')
            for directory in dirs:
                (root / 'runs' / directory).mkdir()
            binding = dict(schema_version=1, manifest_sha256=D.sha(manifest_path), protocol_sha256=fixed['PROTOCOL_SHA'],
                plan_sha256=fixed['PLAN_SHA'], worker_sha256=fixed['EVALUATOR_SHA'],
                prediction_worker_sha256=fixed['PREDICTION_WORKER_SHA'],
                support_dir=str(root / 'runs' / dirs[0]), support_seal_sha256='1' * 64,
                selection_dir=str(root / 'runs' / dirs[1]), selection_seal_sha256='2' * 64,
                seed06_dir=str(root / 'runs' / dirs[2]), seed06_seal_sha256='3' * 64,
                seed07_dir=str(root / 'runs' / dirs[3]), seed07_seal_sha256='4' * 64)
            binding_path = root / 'plans_v1/binding_evaluation_attempt1.json'
            binding_path.write_text(json.dumps(binding), encoding='utf-8')
            expected = D.sha(binding_path)
            with mock.patch.multiple(D, ROOT=root, **paths, **fixed), mock.patch.object(D, 'check_stage') as check:
                spec = D.specification(1, binding_path, expected, manifest_path)
                self.assertEqual(check.call_count, 4)
                self.assertEqual(spec['argv'][spec['argv'].index('--seed07-seal-sha256') + 1], '4' * 64)
                self.assertEqual((spec['wall_seconds'], spec['outer_wall_seconds']), (600, 630))
                self.assertEqual(spec['device'], 'cpu')
                self.assertFalse(spec['automatic_next_stage'])
                binding['seed07_seal_sha256'] = '5' * 64
                binding_path.write_text(json.dumps(binding), encoding='utf-8')
                with self.assertRaises(ValueError):
                    D.specification(1, binding_path, expected, manifest_path)

    def test_cpu_owned_and_timeouts(self):
        with tempfile.TemporaryDirectory() as temp:
            state = Path(temp) / 'state.json'
            helper = FakeHelper()
            spec = dict(argv=['fake'], outer_wall_seconds=630)
            with mock.patch.object(D.subprocess, 'Popen', return_value=FakeChild()) as popen, \
                 mock.patch.object(D, 'completed_evaluation', return_value='a' * 64):
                info = {}
                self.assertEqual(D.run_owned(spec, info, state, helper), (0, 'completed'))
                self.assertEqual(info['evaluation_seal_sha256'], 'a' * 64)
                self.assertEqual(popen.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'], '')
                self.assertEqual(popen.call_args.kwargs['env']['OMP_NUM_THREADS'], '4')
                self.assertTrue(popen.call_args.kwargs['start_new_session'])
            with mock.patch.object(D.subprocess, 'Popen', return_value=FakeChild(timeout=True)):
                self.assertEqual(D.run_owned(spec, {}, state, helper), (124, 'budget_exhausted'))
            self.assertEqual(helper.stopped, [42123, 42123])

    def test_watch_seal_and_python38(self):
        for filename in ('eval_dispatch.py', 'eval_supervise.py', 'test_eval_dispatch.py'):
            ast.parse((HERE / filename).read_text(encoding='utf-8'), filename=filename, feature_version=(3, 8))
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            (root / 'jobs').mkdir()
            out = root / 'runs/evaluate_attempt1'
            out.mkdir(parents=True)
            seal = dict(schema_version=1, status='sealed', stage=S.STAGE)
            (out / 'evaluation_seal.json').write_text(json.dumps(seal), encoding='utf-8')
            seal_sha = S.sha(out / 'evaluation_seal.json')
            summary = dict(status='completed', completed=True, engineering_passed=True, evaluation_performed=True,
                           stage=S.STAGE, evaluation_seal_sha256=seal_sha)
            (out / 'summary.json').write_text(json.dumps(summary), encoding='utf-8')
            job = dict(status='completed', returncode=0, evaluation_seal_sha256=seal_sha, elapsed_seconds=10)
            (root / 'jobs/evaluate_attempt1.json').write_text(json.dumps(job), encoding='utf-8')
            with mock.patch.object(S, 'ROOT', root), mock.patch.object(S, 'process_alive', return_value=False):
                state = S.probe(1)
                self.assertTrue(state['done'])
                (out / 'evaluation_seal.json').write_text('{}', encoding='utf-8')
                self.assertTrue(S.probe(1)['error'])
            running = dict(state, done=False, alive=True, elapsed=1)
            with mock.patch.object(S, 'fetch', side_effect=[None, running, state]), mock.patch.object(S.time, 'sleep'):
                self.assertEqual(S.main(['watch', '--attempt', '1']), 0)
            with mock.patch.object(S.subprocess, 'run', return_value=types.SimpleNamespace(returncode=255, stdout='')):
                self.assertIsNone(S.fetch(1))


if __name__ == '__main__':
    unittest.main()
