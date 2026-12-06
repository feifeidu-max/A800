#!/usr/bin/env python3
"""CPU-only tests of the manual diagnostic dispatch contract."""
import ast
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest import mock

HERE = Path(__file__).resolve().parent


def load(name, filename):
    path = HERE / filename
    if filename == 'supervise.py' and not path.is_file():
        path = HERE.parent / 'supervision_v1' / filename
    spec = importlib.util.spec_from_file_location(name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


D = load('_parity_dispatch', 'dispatch.py')
S = load('_parity_supervise', 'supervise.py')


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        for directory in ('runs', 'jobs', 'plans_v1'):
            (self.root / directory).mkdir()
        patch = mock.patch.object(D, 'ROOT', self.root)
        patch.start()
        self.addCleanup(patch.stop)
        self.manifest = self.root / 'plans_v1/code_manifest_v1.json'
        self.write(self.manifest, dict(schema_version=1, protocol_sha256=D.FIXED['protocol'],
                   worker_sha256='1' * 64, dispatcher_sha256='2' * 64, supervisor_sha256='3' * 64))
        self.manifest_sha = D.sha(self.manifest)
        self.selection = ({'mock': '4' * 64}, {'source': '5' * 64})
        self.inputs = D.expected_inputs(D.read_json(self.manifest), self.selection)

    def write(self, path, value):
        path.write_text(json.dumps(value), encoding='utf-8')

    def spec(self, probe, binding=None, binding_sha=None):
        original = D.bind
        def bind(path, expected):
            path = Path(path)
            if path == self.manifest or path == binding or self.root / 'runs' in path.parents:
                return original(path, expected)
            D.digest(expected)
        with mock.patch.object(D, 'bind', side_effect=bind), \
             mock.patch.object(D, 'selection_inputs', return_value=self.selection), \
             mock.patch.object(D, 'verify_reference'):
            return D.specification(probe, 2, self.manifest, self.manifest_sha, binding, binding_sha)

    def binding(self, out, seal, **extra):
        path = self.root / 'plans_v1/binding.json'
        self.write(path, dict(schema_version=1, manifest_sha256=self.manifest_sha,
                              previous_dir=str(out), previous_seal_sha256=seal, **extra))
        return path, D.sha(path)

    def result(self, parity=False):
        out = self.root / 'runs' / D.name_of(1, 1)
        out.mkdir()
        files = {}
        for name in D.MEMBERS:
            (out / name).write_bytes(b'mock')
            files[name] = D.sha(out / name)
        self.write(out / 'probe_seal.json', dict(schema_version=1, status='sealed', stage='parity', probe=1,
                   seed=D.SEED, scene=D.SCENE, inputs=self.inputs, files=files, query_labels_read=False,
                   parity_passed=parity))
        value = D.sha(out / 'probe_seal.json')
        self.write(out / 'summary.json', dict(status='completed', completed=True, probe=1, seed=D.SEED,
                   scene_count=1, source_model_forward_executed=True, query_labels_read=False,
                   automatic_next_stage=False, fit_count=0, temperature_fit_count=0,
                   source_model_update_count=0, probe_seal_sha256=value, parity_passed=parity))
        self.write(self.root / 'jobs' / (out.name + '.json'), dict(status='completed', returncode=0,
                   probe=1, probe_seal_sha256=value))
        return out, value

    def test_ast_and_cli_contract(self):
        for module in (D, S):
            path = Path(module.__file__)
            ast.parse(path.read_text(encoding='utf-8'), filename=str(path), feature_version=(3, 8))
        ast.parse(Path(__file__).read_text(encoding='utf-8'), filename=__file__, feature_version=(3, 8))
        spec = self.spec(1)
        self.assertEqual((spec['wall_seconds'], spec['outer_wall_seconds']), (600, 630))
        self.assertEqual(len(spec['inputs']), 17)
        self.assertFalse(spec['automatic_next_stage'])
        self.assertEqual(set(spec['argv'][4::2]), {'--probe', '--plan', '--protocol', '--worker-sha256',
            '--fee-worker', '--fee-reference', '--full-reference', '--full-worker', '--adapter-worker', '--core',
            '--cache-worker', '--extractor', '--config', '--checkpoint', '--selection-dir',
            '--reference-prediction-dir', '--out-dir'})
        self.assertEqual(spec['argv'][1:3], ['-I', '-B'])
        self.assertEqual(D.GPU_LOCK.name, 'gpu7.lock')

    def test_false_parity_is_valid_predecessor(self):
        out, seal = self.result(False)
        path, sha = self.binding(out, seal)
        self.spec(2, path, sha)
        job = D.read_json(self.root / 'jobs' / (out.name + '.json'))
        summary = D.read_json(out / 'summary.json')
        self.assertTrue(S.valid_completion(1, job, summary, out))
        state = dict(probe=1, done=True, error=False, parity_passed=False, reason=None, gpu=None,
                     fragment_index=None, fragment_total=None, phase='completed', scene=D.SCENE, elapsed=10)
        self.assertIn('定位结果已保存', S.render(state))

    def test_binding_schema_and_external_hash(self):
        with self.assertRaises(ValueError):
            self.spec(2)
        out, seal = self.result()
        path, sha = self.binding(out, seal)
        with self.assertRaises(ValueError):
            self.spec(1, path, sha)
        with self.assertRaises(ValueError):
            self.spec(2, path, '0' * 64)
        path, sha = self.binding(out, seal, extra=True)
        with self.assertRaises(ValueError):
            self.spec(2, path, sha)

    def test_tamper_and_failed_job_rejected(self):
        out, seal = self.result()
        path, sha = self.binding(out, seal)
        (out / 'raw.npz').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            self.spec(2, path, sha)
        (out / 'raw.npz').write_bytes(b'mock')
        self.write(self.root / 'jobs' / (out.name + '.json'), dict(status='failed', returncode=1))
        with self.assertRaises(ValueError):
            self.spec(2, path, sha)

    def test_summary_no_gt_no_fit(self):
        out, seal = self.result()
        summary = D.read_json(out / 'summary.json')
        for key, value in (('query_labels_read', True), ('fit_count', 1), ('temperature_fit_count', 1),
                           ('source_model_update_count', 1), ('source_model_forward_executed', False)):
            broken = dict(summary, **{key: value})
            self.write(out / 'summary.json', broken)
            with self.assertRaises(ValueError):
                D.verify_probe(out, 1, seal, self.inputs, True)
        self.write(out / 'summary.json', summary)
        D.verify_probe(out, 1, seal, self.inputs, True)

    def test_owned_timeout(self):
        helper = mock.Mock()
        child = mock.Mock(pid=123)
        child.wait.side_effect = subprocess.TimeoutExpired('worker', 1)
        spec = dict(probe=1, attempt=1, argv=['worker'], outer_wall_seconds=630,
                    manifest_path='m', manifest_sha256='s', binding_path=None, binding_sha256=None)
        with mock.patch.object(D.subprocess, 'Popen', return_value=child) as popen, \
             mock.patch.object(D, 'specification', return_value=spec):
            self.assertEqual(D.run_owned(spec, {}, self.root / 'job', helper), (124, 'budget_exhausted'))
        helper.stop_owned_child.assert_called_once_with(child)
        kwargs = popen.call_args.kwargs
        self.assertTrue(kwargs['start_new_session'])
        self.assertEqual(kwargs['env']['CUDA_VISIBLE_DEVICES'], '7')
        self.assertEqual(kwargs['env']['CUDA_DEVICE_ORDER'], 'PCI_BUS_ID')
        self.assertTrue(all(kwargs['env'][key] == '4' for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                                                                    'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')))


if __name__ == '__main__':
    unittest.main()
