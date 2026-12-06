#!/usr/bin/env python3
"""CPU-only synthetic orchestration tests; no server, CUDA, or model access."""
import ast
import importlib.util
import json
from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock


HERE = Path(__file__).resolve().parent


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


D = load('_regis2_dispatch_test', HERE / 'dispatch.py')
S = load('_regis2_supervise_test', HERE / 'supervise.py')


class FakeChild:
    pid = 32123
    def __init__(self, rc=0, timeout=False):
        self.rc, self.timeout = rc, timeout
    def wait(self, timeout=None):
        if self.timeout and timeout is not None:
            raise D.subprocess.TimeoutExpired('fake', timeout)
        return self.rc


class FakeHelper:
    def __init__(self):
        self.stopped = []
    def save(self, path, value):
        path.write_text(json.dumps(value), encoding='utf-8')
    def stop_owned_child(self, child):
        self.stopped.append(child.pid)


class DispatchTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name).resolve()
        for folder in ('jobs', 'runs', 'code_dispatch_v1', 'code_support_v1', 'code_v1', 'plans_v1', 'reference'):
            (self.root / folder).mkdir()
        self.files = {}
        for name in ('protocol', 'config', 'checkpoint', 'registration', 'extractor', 'builder', 'cache_worker',
                     'random_core', 'calibration_core', 'calibration_worker', 'reference_plan', 'plan'):
            path = self.root / (name + '.txt')
            path.write_text(name, encoding='utf-8')
            self.files[name] = path
        self.worker = self.root / 'code_v1/run.py'
        self.support_worker = self.root / 'code_support_v1/build_support.py'
        self.dispatcher = self.root / 'code_dispatch_v1/dispatch.py'
        for path in (self.worker, self.support_worker, self.dispatcher):
            path.write_text(path.name, encoding='utf-8')
        self.projection = self.root / 'reference'
        for name in ('selection_seal.json', 'models.npz'):
            (self.projection / name).write_text(name, encoding='utf-8')
        self.fixed = {name: D.sha(path) for name, path in self.files.items() if name != 'plan'}
        self.fixed['projection_seal'] = D.sha(self.projection / 'selection_seal.json')
        self.fixed['projection_models'] = D.sha(self.projection / 'models.npz')
        self.manifest_path = self.root / 'code_manifest.json'
        self.manifest = dict(schema_version=1, dispatcher_sha256=D.sha(self.dispatcher),
                             support_worker_sha256=D.sha(self.support_worker), worker_sha256=D.sha(self.worker),
                             plan_sha256=D.sha(self.files['plan']), protocol_sha256=self.fixed['protocol'])
        self.save(self.manifest_path, self.manifest)
        self.patches = [mock.patch.object(D, 'ROOT', self.root), mock.patch.object(D, 'SELF', self.dispatcher),
                        mock.patch.object(D, 'FIXED', self.fixed), mock.patch.object(D, 'PROJECTION_DIR', self.projection),
                        mock.patch.object(D, 'fixed_paths', return_value=self.files)]
        for patch in self.patches:
            patch.start()
        self.addCleanup(self.temp.cleanup)
        self.addCleanup(self.stop_patches)

    def stop_patches(self):
        for patch in reversed(self.patches):
            patch.stop()

    def save(self, path, obj):
        path.write_text(json.dumps(obj), encoding='utf-8')

    def support_binding(self):
        directory = self.root / 'runs/support_full_seed20261106_attempt1'
        directory.mkdir()
        inputs = {key: self.fixed[key] for key in ('protocol', 'config', 'checkpoint', 'registration',
                                                   'extractor', 'builder', 'cache_worker')}
        inputs['worker'] = self.manifest['support_worker_sha256']
        self.save(directory / 'support_seal.json', dict(schema_version=1, status='sealed', stage='full',
                  query_labels_read=False, same_pass=True, inputs=inputs))
        seal = D.sha(directory / 'support_seal.json')
        self.save(directory / 'summary.json', dict(status='completed', stage='full', completed=True,
                  engineering_passed=True, query_labels_read=False, support_seal_sha256=seal))
        binding = dict(schema_version=1, manifest_sha256=D.sha(self.manifest_path),
                       protocol_sha256=self.fixed['protocol'], worker_sha256=self.manifest['worker_sha256'],
                       plan_sha256=self.manifest['plan_sha256'], support_dir=str(directory), support_seal_sha256=seal)
        return binding

    def test_support_and_phase_budgets(self):
        for stage, budgets in D.BUDGETS.items():
            if not stage.startswith('support-'):
                continue
            spec = D.specification(stage, 20261106, 1, self.manifest_path)
            self.assertEqual((spec['wall_seconds'], spec['outer_wall_seconds']), budgets)
            self.assertEqual(spec['argv'][spec['argv'].index('--stage') + 1], stage.split('-')[1])
            self.assertFalse(spec['automatic_next_stage'])
            self.assertEqual(spec['physical_gpu'], 7)
            self.assertEqual(spec['cpu_threads'], 4)
        with self.assertRaises(ValueError):
            D.specification('support-smoke', 20261107, 1, self.manifest_path)
        with self.assertRaises(ValueError):
            D.specification('evaluate', 20261106, 1, self.manifest_path)

    def test_binding_and_mutation_fail_closed(self):
        binding = self.support_binding()
        path = self.root / 'binding_select.json'
        self.save(path, binding)
        spec = D.specification('select', 20261106, 1, self.manifest_path, path)
        self.assertEqual(spec['argv'][spec['argv'].index('--support-seal-sha256') + 1], binding['support_seal_sha256'])
        self.assertNotIn('--selection-dir', spec['argv'])
        binding['support_seal_sha256'] = '0' * 64
        self.save(path, binding)
        with self.assertRaises(ValueError):
            D.specification('select', 20261106, 1, self.manifest_path, path)
        binding['support_seal_sha256'] = D.sha(Path(binding['support_dir']) / 'support_seal.json')
        binding['manifest_sha256'] = '0' * 64
        self.save(path, binding)
        with self.assertRaises(ValueError):
            D.specification('select', 20261106, 1, self.manifest_path, path)

    def test_query_must_bind_both_seals(self):
        binding = self.support_binding()
        select = self.root / 'runs/select_seed20261106_attempt1'
        select.mkdir()
        inputs = dict(plan=self.manifest['plan_sha256'], worker=self.manifest['worker_sha256'],
                      protocol=self.fixed['protocol'], support_seal=binding['support_seal_sha256'])
        self.save(select / 'selection_seal.json', dict(schema_version=1, status='sealed', stage='select',
                  seed=20261106, query_labels_read=False, inputs=inputs))
        seal = D.sha(select / 'selection_seal.json')
        self.save(select / 'summary.json', dict(status='completed', completed=True, engineering_passed=True,
                  stage='select', seed=20261106, query_labels_read=False, selection_seal_sha256=seal))
        binding.update(selection_dir=str(select), selection_seal_sha256=seal)
        path = self.root / 'binding_query.json'
        self.save(path, binding)
        for seed in (20261106, 20261107):
            spec = D.specification('full', seed, 2, self.manifest_path, path)
            self.assertEqual(spec['argv'][spec['argv'].index('--selection-seal-sha256') + 1], seal)
            self.assertEqual(spec['outer_wall_seconds'], 10830)
        binding['support_seal_sha256'] = '1' * 64
        self.save(path, binding)
        with self.assertRaises(ValueError):
            D.specification('full', 20261106, 2, self.manifest_path, path)

    def test_owned_subprocess_environment_and_timeout(self):
        helper = FakeHelper()
        child = FakeChild(timeout=True)
        with mock.patch.object(D.subprocess, 'Popen', return_value=child) as popen:
            rc, status = D.run_owned(dict(argv=['fake'], outer_wall_seconds=330), {}, self.root / 'state.json', helper)
        self.assertEqual((rc, status), (124, 'budget_exhausted'))
        self.assertEqual(helper.stopped, [child.pid])
        kwargs = popen.call_args.kwargs
        self.assertTrue(kwargs['start_new_session'])
        self.assertEqual(kwargs['env']['CUDA_VISIBLE_DEVICES'], '7')
        self.assertEqual(kwargs['env']['OMP_NUM_THREADS'], '4')

    def test_fresh_submit_worker_no_overwrite(self):
        helper = FakeHelper()
        fake_fcntl = types.SimpleNamespace(LOCK_EX=1, LOCK_NB=2, flock=lambda *_: None)
        lock = self.root / 'gpu7.lock'
        with mock.patch.dict('sys.modules', {'fcntl': fake_fcntl}), mock.patch.object(D, 'GPU_LOCK', lock), \
             mock.patch.object(D, 'helper_module', return_value=helper), \
             mock.patch.object(D.signal, 'SIGHUP', 1, create=True), mock.patch.object(D.signal, 'signal'), \
             mock.patch.object(D.subprocess, 'Popen', return_value=FakeChild()) as popen:
            argv = ['--stage', 'support-smoke', '--manifest', str(self.manifest_path)]
            self.assertEqual(D.main(argv), 0)
            launch = self.root / 'jobs/support_smoke_seed20261106_attempt1.launch.json'
            payload = json.loads(launch.read_text(encoding='utf-8'))
            self.assertEqual(D.main(argv + ['--worker-token', payload['token']]), 0)
            state = json.loads((self.root / 'jobs/support_smoke_seed20261106_attempt1.json').read_text())
            self.assertEqual(state['status'], 'completed')
            self.assertEqual(popen.call_count, 2)
            with self.assertRaises(ValueError):
                D.main(argv)

    def test_progress_fragment_null_and_eta(self):
        name = S.name_of('support-full', 20261106, 1)
        out = self.root / 'runs' / name
        out.mkdir()
        self.save(self.root / 'jobs' / (name + '.json'), dict(status='running', pid=32123, started_unix=1))
        (self.root / 'jobs' / (name + '.log')).write_text(
            '[REGIS2-SUPPORT] support_scene  / 99 scene0001_00\n', encoding='utf-8')
        self.save(out / 'progress.json', dict(phase='fragment', index=None, total=None, scene='scene0001_00',
                                             fragment=3, fragment_index=None))
        with mock.patch.object(S, 'ROOT', self.root), mock.patch.object(S, 'gpu_stats', return_value=None), \
             mock.patch.object(S, 'process_alive', return_value=True):
            state = S.probe('support-full', 20261106, 1)
        self.assertEqual((state['index'], state['total'], state['fragment_index']), (0, 99, 3))
        line, previous = S.render(state, None)
        self.assertIn('估算中', line)
        self.assertIn('当前片段3', line)
        later = dict(state, index=1, elapsed=state['elapsed'] + 10)
        self.assertIn('约', S.render(later, previous)[0])

    def test_remote_watch_retries_ssh(self):
        running = dict(stage='support-full', seed=20261106, attempt=1, done=False, error=False,
                       submitted=True, alive=True, gpu=None, index=0, total=10, phase='fragment',
                       scene='scene0001_00', branch=None, fragment_index=1, fit_count=None, elapsed=5., reason='未知')
        done = dict(running, done=True)
        with mock.patch.object(S, 'fetch', side_effect=[None, running, done]) as fetch, \
             mock.patch.object(S.time, 'sleep') as sleep:
            self.assertEqual(S.main(['watch', '--stage', 'support-full']), 0)
        self.assertEqual(fetch.call_count, 3)
        self.assertEqual(sleep.call_count, 2)
        response = types.SimpleNamespace(returncode=255, stdout='')
        with mock.patch.object(S.subprocess, 'run', return_value=response) as ssh:
            self.assertIsNone(S.fetch('support-full', 20261106, 1))
            self.assertIn('a800', ssh.call_args.args[0])

    def test_python38_syntax(self):
        for path in (HERE / 'dispatch.py', HERE / 'supervise.py', Path(__file__)):
            ast.parse(path.read_text(encoding='utf-8'), filename=str(path), feature_version=(3, 8))


if __name__ == '__main__':
    unittest.main()
