#!/usr/bin/env python3
"""Local, mock-only checks for the independent GPU1 routing scripts."""
import ast
from contextlib import redirect_stdout
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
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


D = load('_regis345_gpu1_dispatch', HERE / 'dispatch_gpu1.py')
S = load('_regis345_gpu1_supervise', HERE / 'supervise_gpu1.py')


class GPU1RoutingTest(unittest.TestCase):
    def test_only_requested_source_changes_and_python38_syntax(self):
        cases = {
            'dispatch': [
                ("code_dispatch_v1/dispatch.py", "code_dispatch_gpu1_v1/dispatch_gpu1.py"),
                ("supervision_v1/supervise.py", "supervision_gpu1_v1/supervise_gpu1.py"),
                ("work2_joint_20261106/runs/gpu7.lock", "work2_joint_20261106/runs/gpu1.lock"),
                ("ROOT / 'code_support_v1/build_support.py'", "ROOT / 'gpu1_code_support_v1/build_support.py'"),
                ("ROOT / 'code_v1/run.py'", "ROOT / 'gpu1_code_v1/run.py'"),
                ("ROOT / 'code_evaluate_v1/evaluate.py'", "ROOT / 'gpu1_code_evaluate_v1/evaluate.py'"),
                ('6338b3322c66bd48fea8be6c7253871126c313fa0c8f9b312935c38a7b9bd96c',
                 '72eb42a258fea277c58a41d2e72cc412672353e0e0e1828161e254aa6b4425d7'),
                ("BASE / 'work2_frozen_cache_20261108/code_v1/run.py'", "ROOT / 'gpu1_runtime_v1/cache_runtime.py'"),
                ("else 'gpu7'", "else 'gpu1'"),
                ("env.update(CUDA_VISIBLE_DEVICES='' if spec['stage'] == 'evaluate' else '7', OMP_NUM_THREADS='4',\n"
                 "               MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4', PYTHONUNBUFFERED='1')",
                 "env.update(CUDA_VISIBLE_DEVICES='' if spec['stage'] == 'evaluate' else '1', CUDA_DEVICE_ORDER='PCI_BUS_ID',\n"
                 "               OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4',\n"
                 "               PYTHONUNBUFFERED='1')"),
            ],
            'supervise': [
                ('code_dispatch_v1/dispatch.py', 'code_dispatch_gpu1_v1/dispatch_gpu1.py'),
                ("['nvidia-smi', '-i', '7'", "['nvidia-smi', '-i', '1'"),
                ('supervision_v1/supervise.py', 'supervision_gpu1_v1/supervise_gpu1.py'),
                ('GPU7', 'GPU1'),
            ],
            'bind_phase': [
                ('code_dispatch_v1/dispatch.py', 'code_dispatch_gpu1_v1/dispatch_gpu1.py'),
                ('supervision_v1/supervise.py', 'supervision_gpu1_v1/supervise_gpu1.py'),
                ("ROOT / 'code_support_v1/build_support.py'", "ROOT / 'gpu1_code_support_v1/build_support.py'"),
                ("ROOT / 'code_v1/run.py'", "ROOT / 'gpu1_code_v1/run.py'"),
                ("ROOT / 'code_evaluate_v1/evaluate.py'", "ROOT / 'gpu1_code_evaluate_v1/evaluate.py'"),
            ],
        }
        for name, changes in cases.items():
            with self.subTest(name=name):
                old = (HERE / (name + '.py')).read_text(encoding='utf-8')
                new = (HERE / (name + '_gpu1.py')).read_text(encoding='utf-8')
                for before, after in changes:
                    self.assertEqual(old.count(before), 2 if before == 'GPU7' else 1)
                    old = old.replace(before, after)
                self.assertEqual(old, new)
                ast.parse(new, filename=name + '_gpu1.py', feature_version=(3, 8))
        ast.parse(Path(__file__).read_text(encoding='utf-8'), feature_version=(3, 8))
        self.assertEqual(D.GPU_LOCK, D.BASE / 'work2_joint_20261106/runs/gpu1.lock')

    def test_dispatch_help_with_mocked_linux_fcntl(self):
        output = io.StringIO()
        with mock.patch.dict(sys.modules, {'fcntl': types.ModuleType('fcntl')}), redirect_stdout(output):
            with self.assertRaises(SystemExit) as result:
                D.main(['--help'])
        self.assertEqual(result.exception.code, 0)
        for option in ('--regis', '--stage', '--seed', '--attempt', '--manifest', '--binding'):
            self.assertIn(option, output.getvalue())

    def test_gpu1_inputs_and_runtime_digests(self):
        gpu1 = HERE / 'gpu1_v1'
        expected = {
            'cache_runtime.py': '72eb42a258fea277c58a41d2e72cc412672353e0e0e1828161e254aa6b4425d7',
            'build_support.py': '022dbf51db09d8a24a5137bd825a2b0a94c737a3eeebf607ae608b4f89b12bc5',
            'run.py': 'cb4b808eaa205b9f089e165ef24a0c6076937794af4a1258e2a08d14c21b58d0',
            'evaluate.py': 'da67622c96441e33065784c77e95aaf8f6e40a65edd8e1acc8e08a260de13c5a',
        }
        for name, digest in expected.items():
            self.assertEqual(D.sha(gpu1 / name), digest)
        self.assertEqual(D.FIXED['cache_worker'], expected['cache_runtime.py'])
        self.assertEqual(D.input_paths()['cache_worker'], D.ROOT / 'gpu1_runtime_v1/cache_runtime.py')
        self.assertEqual(D.SUPPORT_WORKER, D.ROOT / 'gpu1_code_support_v1/build_support.py')
        self.assertEqual(D.RUN_WORKER, D.ROOT / 'gpu1_code_v1/run.py')
        self.assertEqual(D.EVALUATOR, D.ROOT / 'gpu1_code_evaluate_v1/evaluate.py')

    def test_environment_and_cleanup_on_timeout_and_error(self):
        helper = mock.Mock()
        child = mock.Mock(pid=12345)
        for stage in D.BUDGETS:
            for inherited in ('', '7', '0,1', 'GPU-old'):
                with self.subTest(stage=stage, inherited=inherited):
                    helper.reset_mock()
                    child.reset_mock()
                    child.wait.side_effect = subprocess.TimeoutExpired('mock', 10)
                    spec = dict(stage=stage, argv=['worker'], outer_wall_seconds=10)
                    with mock.patch.dict(D.os.environ, {'CUDA_VISIBLE_DEVICES': inherited,
                                                        'CUDA_DEVICE_ORDER': 'FASTEST_FIRST'}), \
                         mock.patch.object(D.subprocess, 'Popen', return_value=child) as popen:
                        self.assertEqual(D.run_owned(spec, {}, Path('unused'), helper), (124, 'budget_exhausted'))
                    kwargs = popen.call_args.kwargs
                    self.assertEqual(kwargs['env']['CUDA_VISIBLE_DEVICES'], '' if stage == 'evaluate' else '1')
                    self.assertEqual(kwargs['env']['CUDA_DEVICE_ORDER'], 'PCI_BUS_ID')
                    self.assertEqual(kwargs['env']['OMP_NUM_THREADS'], '4')
                    self.assertEqual(kwargs['cwd'], str(D.SELF.parent))
                    self.assertTrue(kwargs['start_new_session'])
                    helper.stop_owned_child.assert_called_once_with(child)
        child.wait.side_effect = RuntimeError('mock failure')
        helper.reset_mock()
        with mock.patch.object(D.subprocess, 'Popen', return_value=child):
            with self.assertRaisesRegex(RuntimeError, 'mock failure'):
                D.run_owned(dict(stage='full', argv=['worker'], outer_wall_seconds=1), {}, Path('unused'), helper)
        helper.stop_owned_child.assert_called_once_with(child)

    def test_fixed_cleanup_uses_only_owned_child_group(self):
        helper_path = HERE.parent / 'native_semantics' / 'dispatch_smoke.py'
        source = helper_path.read_text(encoding='utf-8')
        tree = ast.parse(source)
        node = next(item for item in tree.body if isinstance(item, ast.FunctionDef) and item.name == 'stop_owned_child')
        code = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
        fake_os = types.SimpleNamespace(killpg=mock.Mock())
        fake_signal = types.SimpleNamespace(SIGTERM=15, SIGKILL=9)
        scope = {'os': fake_os, 'signal': fake_signal, 'subprocess': subprocess, 'ProcessLookupError': ProcessLookupError}
        exec(compile(code, str(helper_path), 'exec'), scope)
        self.assertEqual(D.sha(helper_path), D.FIXED['helper'])
        child = mock.Mock(pid=12345)
        child.poll.return_value = None
        child.wait.side_effect = [subprocess.TimeoutExpired('mock', 15), 0]
        scope['stop_owned_child'](child)
        self.assertEqual(fake_os.killpg.call_args_list,
                         [mock.call(12345, fake_signal.SIGTERM), mock.call(12345, fake_signal.SIGKILL)])
        child.reset_mock()
        fake_os.killpg.reset_mock()
        child.poll.return_value = 0
        child.wait.side_effect = None
        scope['stop_owned_child'](child)
        fake_os.killpg.assert_not_called()
        child.wait.assert_called_once_with()

    def test_gpu1_spec_and_cpu_evaluate(self):
        digest = 'a' * 64
        manifest = dict(schema_version=1, regis=5, dispatcher_sha256=digest, supervisor_sha256=digest,
                        source_ledger_sha256=digest, protocol_sha256=digest, support_worker_sha256=digest,
                        worker_sha256=digest, plan_sha256=digest, evaluator_sha256=digest)
        row = {}
        for key in ('config', 'checkpoint', 'registration'):
            row[key + '_path'] = '/synthetic/' + key
            row[key + '_sha256'] = digest
        extra = {key: Path('/synthetic') / key for key in ('extractor', 'builder', 'cache_worker', 'reference_plan')}
        phase = dict(schema_version=1, regis=5, manifest_sha256=digest, source_ledger_sha256=digest,
                     protocol_sha256=digest, plan_sha256=digest, worker_sha256=digest,
                     support_worker_sha256=digest, evaluator_sha256=digest, support_dir='/synthetic/support',
                     support_seal_sha256=digest, selection_dir='/synthetic/select', selection_seal_sha256=digest,
                     seed06_dir='/synthetic/seed06', seed06_seal_sha256=digest,
                     seed07_dir='/synthetic/seed07', seed07_seal_sha256=digest)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            plans = root / 'plans_v1'
            plans.mkdir()
            manifest_file = plans / 'regis5_code_manifest_gpu1_v1.json'
            binding_file = plans / 'regis5_binding_gpu1_evaluate_v1.json'
            manifest_file.touch()
            binding_file.touch()
            def read(path):
                return manifest if Path(path) == manifest_file else phase
            with mock.patch.object(D, 'ROOT', root), mock.patch.object(D, 'sha', return_value=digest), \
                 mock.patch.object(D, 'bind') as bind, mock.patch.object(D, 'source_identity', return_value=row), \
                 mock.patch.object(D, 'input_paths', return_value=extra), mock.patch.object(D, 'read_json', side_effect=read), \
                 mock.patch.object(D, 'sealed_dir', side_effect=lambda path, *args: Path(path)), \
                 mock.patch.object(D, 'check_stage') as check:
                gpu = D.specification(5, 'support-full', 20261106, 1, manifest_file)
                cpu = D.specification(5, 'evaluate', 20261106, 1, manifest_file, binding_file)
            self.assertEqual(gpu['device'], 'gpu1')
            self.assertEqual(cpu['device'], 'cpu')
            self.assertFalse(gpu['automatic_next_stage'])
            self.assertFalse(cpu['automatic_next_stage'])
            self.assertEqual((gpu['wall_seconds'], gpu['outer_wall_seconds']), (7200, 7230))
            self.assertEqual((cpu['wall_seconds'], cpu['outer_wall_seconds']), (600, 630))
            self.assertEqual(check.call_count, 4)
            bind.assert_any_call(D.SELF, digest)
            bind.assert_any_call(D.SUPERVISOR, digest)
            self.assertIn('regis5_support_full_seed20261106_attempt1', gpu['argv'][gpu['argv'].index('--out-dir') + 1])
            self.assertIn('regis5_evaluate_attempt1', cpu['argv'][cpu['argv'].index('--out-dir') + 1])

    def test_nonblocking_gpu1_lock_and_cpu_no_lock(self):
        fake_fcntl = types.SimpleNamespace(LOCK_EX=1, LOCK_NB=2, flock=mock.Mock())
        for stage in ('support-full', 'evaluate'):
            with self.subTest(stage=stage), tempfile.TemporaryDirectory() as directory:
                fake_fcntl.flock.reset_mock()
                root = Path(directory)
                (root / 'jobs').mkdir()
                gpu1_lock = root / 'gpu1.lock'
                name = D.name_of(5, stage, 20261106, 1)
                launch = root / 'jobs' / (name + '.launch.json')
                spec = {'device': 'cpu' if stage == 'evaluate' else 'gpu1'}
                launch.write_text(json.dumps({'token': 'synthetic', 'spec': spec}), encoding='utf-8')
                argv = ['--regis', '5', '--stage', stage, '--attempt', '1', '--manifest', 'unused',
                        '--worker-token', 'synthetic']
                with mock.patch.dict(sys.modules, {'fcntl': fake_fcntl}), mock.patch.object(D, 'ROOT', root), \
                     mock.patch.object(D, 'GPU_LOCK', gpu1_lock), mock.patch.object(D, 'helper_module'), \
                     mock.patch.object(D, 'specification', return_value=spec), \
                     mock.patch.object(D, 'run_owned', return_value=(0, 'completed')) as run, \
                     mock.patch.object(D.signal, 'signal'), mock.patch.object(D.signal, 'SIGHUP', 1, create=True), \
                     redirect_stdout(io.StringIO()):
                    self.assertEqual(D.main(argv), 0)
                run.assert_called_once()
                if stage == 'evaluate':
                    fake_fcntl.flock.assert_not_called()
                    self.assertFalse(gpu1_lock.exists())
                else:
                    self.assertTrue(gpu1_lock.exists())
                    fake_fcntl.flock.assert_called_once()
                    self.assertEqual(fake_fcntl.flock.call_args.args[1], fake_fcntl.LOCK_EX | fake_fcntl.LOCK_NB)

    def test_fresh_submission_preserves_existing_attempts(self):
        fake_fcntl = types.SimpleNamespace(LOCK_EX=1, LOCK_NB=2, flock=mock.Mock())
        argv = ['--regis', '5', '--stage', 'support-full', '--attempt', '1', '--manifest', 'unused']
        for suffix in ('.json', '.launch.json', '.log', '.submitted.json', 'run'):
            with self.subTest(existing=suffix), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                (root / 'jobs').mkdir()
                (root / 'runs').mkdir()
                name = D.name_of(5, 'support-full', 20261106, 1)
                existing = root / ('runs' if suffix == 'run' else 'jobs') / (name if suffix == 'run' else name + suffix)
                if suffix == 'run':
                    existing.mkdir()
                else:
                    existing.write_text('sentinel', encoding='utf-8')
                with mock.patch.dict(sys.modules, {'fcntl': fake_fcntl}), mock.patch.object(D, 'ROOT', root), \
                     mock.patch.object(D, 'helper_module') as helper, mock.patch.object(D.subprocess, 'Popen') as popen:
                    with self.assertRaisesRegex(ValueError, 'existing attempt retained'):
                        D.main(argv)
                helper.assert_not_called()
                popen.assert_not_called()
                self.assertTrue(existing.exists())
                if suffix != 'run':
                    self.assertEqual(existing.read_text(encoding='utf-8'), 'sentinel')

    def test_supervisor_exact_process_gpu_and_fetch(self):
        proc = mock.MagicMock()
        proc.__truediv__.side_effect = lambda key: {
            'cmdline': types.SimpleNamespace(read_bytes=lambda: command[0]),
            'stat': types.SimpleNamespace(read_text=lambda: '123 (python) S 1'),
        }[key]
        proc.stat.return_value = types.SimpleNamespace(st_uid=123)
        path = (S.ROOT_POSIX + '/code_dispatch_gpu1_v1/dispatch_gpu1.py').encode()
        command = [b'python\0' + path + b'\0--regis\05\0']
        with mock.patch.object(S, 'Path') as path_class, mock.patch.object(S.os, 'getuid', return_value=123, create=True):
            path_class.return_value.__truediv__.return_value = proc
            self.assertTrue(S.process_alive(123))
            command[0] = b'python\0' + path + b'.other\0'
            self.assertFalse(S.process_alive(123))
            command[0] = b'python\0' + (S.ROOT_POSIX + '/code_dispatch_v1/dispatch.py').encode() + b'\0'
            self.assertFalse(S.process_alive(123))
        gpu_result = types.SimpleNamespace(returncode=0, stdout='12, 1024, 4096, 3072')
        with mock.patch.object(S.subprocess, 'run', return_value=gpu_result) as run:
            self.assertEqual(S.gpu_stats(), [12., 1024., 4096., 3072.])
            self.assertEqual(run.call_args.args[0][:3], ['nvidia-smi', '-i', '1'])
        state = dict(regis=5, stage='full', seed=20261106, attempt=1, done=False, error=False,
                     submitted=True, alive=True, gpu=[12., 1024., 4096., 3072.], index=None, total=None,
                     phase='load', scene=None, branch=None, fragment_index=None, fit_count=None, elapsed=1., reason=None)
        with mock.patch.object(S.subprocess, 'run', return_value=types.SimpleNamespace(returncode=0, stdout=json.dumps(state))) as run:
            self.assertEqual(S.fetch(5, 'full', 20261106, 1), state)
            self.assertIn('/supervision_gpu1_v1/supervise_gpu1.py probe ', run.call_args.args[0][-1])
        self.assertIn('GPU1', S.render(state, None)[0])
        with tempfile.TemporaryDirectory() as directory, mock.patch.object(S, 'ROOT', Path(directory)), \
             mock.patch.object(S, 'gpu_stats') as gpu_stats, mock.patch.object(S, 'process_alive', return_value=False):
            cpu = S.probe(5, 'evaluate', 20261106, 1)
            gpu_stats.assert_not_called()
            self.assertIsNone(cpu['gpu'])
            self.assertIn('CPU评价不使用GPU', S.render(cpu, None)[0])


if __name__ == '__main__':
    unittest.main()
