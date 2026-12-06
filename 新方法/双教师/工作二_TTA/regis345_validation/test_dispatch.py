#!/usr/bin/env python3
"""CPU-only orchestration tests with synthetic files and mocked subprocesses."""
import ast
import importlib.util
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent


def load(name, file):
    spec = importlib.util.spec_from_file_location(name, str(HERE / file))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


D = load('_regis345_dispatch_test', 'dispatch.py')
S = load('_regis345_supervise_test', 'supervise.py')


class FakeChild:
    pid = 12345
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


class DispatchTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name).resolve()
        for name in ('jobs', 'runs', 'plans_v1', 'source_v1', 'code_dispatch_v1', 'supervision_v1',
                     'code_support_v1', 'code_v1', 'code_evaluate_v1', 'projection'):
            (self.root / name).mkdir()
        names = dict(SELF='code_dispatch_v1/dispatch.py', SUPERVISOR='supervision_v1/supervise.py',
                     LEDGER='source_v1/source_ledger.json', PROTOCOL='protocol_v1.md',
                     SUPPORT_WORKER='code_support_v1/build_support.py', RUN_WORKER='code_v1/run.py',
                     EVALUATOR='code_evaluate_v1/evaluate.py', REFERENCE_EVALUATOR='reference_evaluator.py')
        self.paths = {key: self.root / value for key, value in names.items()}
        for key, path in self.paths.items():
            path.write_text(key, encoding='utf-8')
        self.extra = {}
        for key in ('extractor', 'builder', 'cache_worker', 'random_core', 'calibration_core',
                    'calibration_worker', 'reference_plan'):
            self.extra[key] = self.root / (key + '.py')
            self.extra[key].write_text(key, encoding='utf-8')
        for name in ('selection_seal.json', 'models.npz'):
            (self.root / 'projection' / name).write_text(name, encoding='utf-8')
        self.fixed = {key: D.sha(path) for key, path in self.extra.items()}
        self.fixed.update(projection_seal=D.sha(self.root / 'projection/selection_seal.json'),
                          projection_models=D.sha(self.root / 'projection/models.npz'),
                          reference_evaluator=D.sha(self.paths['REFERENCE_EVALUATOR']))
        self.row = {}
        for key in ('config', 'checkpoint', 'registration'):
            path = self.root / (key + '.bin')
            path.write_text(key, encoding='utf-8')
            self.row[key + '_path'] = str(path)
            self.row[key + '_sha256'] = D.sha(path)
        self.manifest_path = self.root / 'plans_v1/regis3_code_manifest_support_v1.json'
        self.manifest = dict(schema_version=1, regis=3, dispatcher_sha256=D.sha(self.paths['SELF']),
                             supervisor_sha256=D.sha(self.paths['SUPERVISOR']),
                             source_ledger_sha256=D.sha(self.paths['LEDGER']),
                             protocol_sha256=D.sha(self.paths['PROTOCOL']),
                             support_worker_sha256=D.sha(self.paths['SUPPORT_WORKER']))
        self.write(self.manifest_path, self.manifest)
        self.patchers = [mock.patch.multiple(D, ROOT=self.root, PROJECTION=self.root / 'projection',
                                            FIXED=self.fixed, **self.paths),
                         mock.patch.object(D, 'input_paths', return_value=self.extra),
                         mock.patch.object(D, 'source_identity', return_value=self.row)]
        for patch in self.patchers:
            patch.start()
        self.addCleanup(self.tmp.cleanup)
        self.addCleanup(self.stop)

    def stop(self):
        for patch in reversed(self.patchers):
            patch.stop()

    def write(self, path, value):
        path.write_text(json.dumps(value), encoding='utf-8')

    def phase(self):
        plan = self.root / 'plans_v1/regis3_scene_plan.json'
        plan.write_text('plan', encoding='utf-8')
        self.manifest_path = self.root / 'plans_v1/regis3_code_manifest_query_v1.json'
        self.manifest.update(worker_sha256=D.sha(self.paths['RUN_WORKER']), plan_sha256=D.sha(plan),
                             evaluator_sha256=D.sha(self.paths['EVALUATOR']))
        self.write(self.manifest_path, self.manifest)
        names = ('regis3_support_full_seed20261106_attempt1', 'regis3_select_seed20261106_attempt1',
                 'regis3_full_seed20261106_attempt1', 'regis3_full_seed20261107_attempt1')
        for name in names:
            (self.root / 'runs' / name).mkdir()
        phase = dict(schema_version=1, regis=3, manifest_sha256=D.sha(self.manifest_path),
                     source_ledger_sha256=self.manifest['source_ledger_sha256'],
                     protocol_sha256=self.manifest['protocol_sha256'], plan_sha256=self.manifest['plan_sha256'],
                     worker_sha256=self.manifest['worker_sha256'], support_worker_sha256=self.manifest['support_worker_sha256'],
                     evaluator_sha256=self.manifest['evaluator_sha256'], support_dir=str(self.root / 'runs' / names[0]),
                     support_seal_sha256='1' * 64, selection_dir=str(self.root / 'runs' / names[1]),
                     selection_seal_sha256='2' * 64, seed06_dir=str(self.root / 'runs' / names[2]),
                     seed06_seal_sha256='3' * 64, seed07_dir=str(self.root / 'runs' / names[3]),
                     seed07_seal_sha256='4' * 64)
        path = self.root / 'plans_v1/regis3_binding_evaluate_attempt1.json'
        self.write(path, phase)
        return path, phase

    def test_support_without_future_workers(self):
        for stage, budget in (('support-smoke', (300, 330)), ('support-full', (7200, 7230))):
            spec = D.specification(3, stage, 20261106, 1, self.manifest_path)
            self.assertEqual((spec['wall_seconds'], spec['outer_wall_seconds']), budget)
            self.assertIn('--source-ledger-sha256', spec['argv'])
            self.assertEqual(spec['device'], 'gpu7')
            self.assertFalse(spec['automatic_next_stage'])
        with self.assertRaises(ValueError):
            D.specification(4, 'support-smoke', 20261106, 1, self.manifest_path)
        with self.assertRaises(ValueError):
            D.specification(3, 'support-full', 20261107, 1, self.manifest_path)

    def test_evaluate_requires_two_bound_fulls(self):
        path, phase = self.phase()
        with mock.patch.object(D, 'check_stage') as check:
            spec = D.specification(3, 'evaluate', 20261106, 1, self.manifest_path, path)
            self.assertEqual(check.call_count, 4)
            self.assertEqual(spec['device'], 'cpu')
            self.assertEqual(spec['outer_wall_seconds'], 630)
            self.assertEqual(spec['argv'][spec['argv'].index('--seed07-seal-sha256') + 1], '4' * 64)
            self.assertIn('--support-worker-sha256', spec['argv'])
            phase.pop('seed07_seal_sha256')
            self.write(path, phase)
            with self.assertRaises(ValueError):
                D.specification(3, 'evaluate', 20261106, 1, self.manifest_path, path)
            phase['seed07_seal_sha256'] = '4' * 64
            phase['regis'] = 4
            self.write(path, phase)
            with self.assertRaises(ValueError):
                D.specification(3, 'evaluate', 20261106, 1, self.manifest_path, path)

    def test_owned_cpu_gpu_timeout(self):
        helper = FakeHelper()
        for stage, cuda in (('support-smoke', '7'), ('evaluate', '')):
            spec = dict(stage=stage, argv=['fake'], outer_wall_seconds=330)
            with mock.patch.object(D.subprocess, 'Popen', return_value=FakeChild(timeout=True)) as popen:
                self.assertEqual(D.run_owned(spec, {}, self.root / 'state.json', helper), (124, 'budget_exhausted'))
                self.assertTrue(popen.call_args.kwargs['start_new_session'])
                self.assertEqual(popen.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'], cuda)
                self.assertEqual(popen.call_args.kwargs['env']['OMP_NUM_THREADS'], '4')
        self.assertEqual(helper.stopped, [12345, 12345])

    def test_monitor_fragment_ssh_and_syntax(self):
        for filename in ('dispatch.py', 'supervise.py', 'test_dispatch.py'):
            ast.parse((HERE / filename).read_text(encoding='utf-8'), filename=filename, feature_version=(3, 8))
        name = S.name_of(3, 'support-full', 20261106, 1)
        output = self.root / 'runs' / name
        output.mkdir()
        self.write(self.root / 'jobs' / (name + '.json'), dict(status='running', pid=12345, started_unix=1))
        (self.root / 'jobs' / (name + '.log')).write_text(
            '[REGIS-SUPPORT] support_scene  / 99 scene0001_00\n', encoding='utf-8')
        self.write(output / 'progress.json', dict(regis=3, phase='fragment', index=None, total=None,
                                                  scene='scene0001_00', fragment=3))
        with mock.patch.object(S, 'ROOT', self.root), mock.patch.object(S, 'gpu_stats', return_value=None), \
             mock.patch.object(S, 'process_alive', return_value=True):
            state = S.probe(3, 'support-full', 20261106, 1)
        self.assertEqual((state['index'], state['total'], state['fragment_index']), (0, 99, 3))
        line, previous = S.render(state, None)
        self.assertIn('估算中', line)
        self.assertIn('约', S.render(dict(state, index=1, elapsed=state['elapsed'] + 10), previous)[0])
        with mock.patch.object(S.subprocess, 'run', return_value=types.SimpleNamespace(returncode=255, stdout='')):
            self.assertIsNone(S.fetch(3, 'support-full', 20261106, 1))


if __name__ == '__main__':
    unittest.main()
