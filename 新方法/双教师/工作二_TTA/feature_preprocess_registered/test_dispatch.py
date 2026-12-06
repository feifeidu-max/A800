#!/usr/bin/env python3
"""CPU-only isolated tests for registered-validation orchestration."""
import ast
import importlib.util
import json
from pathlib import Path
import subprocess
import tempfile
import types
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


D = load('_registered_dispatch', 'dispatch.py')
S = load('_registered_supervise', 'supervise.py')


class RoutingTests(unittest.TestCase):
    def test_syntax_and_budgets(self):
        for module in (D, S):
            path = Path(module.__file__)
            ast.parse(path.read_text(encoding='utf-8'), filename=str(path), feature_version=(3, 8))
        ast.parse(Path(__file__).read_text(encoding='utf-8'), filename=__file__, feature_version=(3, 8))
        self.assertEqual(D.BUDGETS, {'select': (600, 630), 'smoke': (600, 630),
                                     'full': (10800, 10830), 'evaluate': (600, 630)})

    def test_device_and_cpu_environment(self):
        for regis, gpu in ((2, 1), (3, 7), (4, 1), (5, 7)):
            self.assertEqual(D.gpu_lock(regis).name, 'gpu{}.lock'.format(gpu))
            for stage in D.BUDGETS:
                env = D.child_environment(stage, regis)
                self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '' if stage in ('select', 'evaluate') else str(gpu))
                self.assertEqual(env['CUDA_DEVICE_ORDER'], 'PCI_BUS_ID')
                self.assertTrue(all(env[k] == '4' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                                                            'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')))
        with self.assertRaises(ValueError):
            D.gpu_lock(1)

    def test_binding_fields_and_routing(self):
        self.assertEqual(D.binding_fields('select', None), [])
        self.assertEqual([v[0] for v in D.binding_fields('smoke', 20261106)], ['selection'])
        self.assertEqual([v[0] for v in D.binding_fields('full', 20261106)], ['selection', 'smoke'])
        self.assertEqual([v[0] for v in D.binding_fields('full', 20261107)], ['selection', 'smoke', 'first'])
        self.assertEqual([v[0] for v in D.binding_fields('evaluate', None)], ['selection', 'first', 'second'])
        self.assertEqual(D.name_of(3, 'full', 20261107, 1), 'regis3_full_seed20261107_attempt1')
        phase = dict(selection_dir='s', selection_seal_sha256='a' * 64)
        argv = D.worker_argv(3, 'smoke', 20261106, 1, 'manifest', 'b' * 64, phase)
        self.assertEqual(argv[1:3], ['-I', '-B'])
        self.assertEqual(argv[argv.index('--selection-dir') + 1], 's')
        self.assertEqual(argv[argv.index('--regis') + 1], '3')

    def test_external_binding_and_cross_registration(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            (root / 'plans_v1').mkdir()
            (root / 'runs').mkdir()
            out = root / 'runs' / D.name_of(2, 'select', None, 1)
            out.mkdir()
            path = root / 'plans_v1/binding.json'
            payload = dict(schema_version=1, manifest_sha256='1' * 64, regis=2,
                           selection_dir=str(out), selection_seal_sha256='2' * 64)
            path.write_text(json.dumps(payload), encoding='utf-8')
            with mock.patch.object(D, 'ROOT', root):
                digest = D.sha(path)
                self.assertEqual(D.read_binding(2, 'smoke', 20261106, '1' * 64, path, digest), payload)
                with self.assertRaises(ValueError):
                    D.read_binding(3, 'smoke', 20261106, '1' * 64, path, digest)
                with self.assertRaises(ValueError):
                    D.read_binding(2, 'smoke', 20261106, '1' * 64, path, '0' * 64)
                payload['unexpected'] = 1
                path.write_text(json.dumps(payload), encoding='utf-8')
                with self.assertRaises(ValueError):
                    D.read_binding(2, 'smoke', 20261106, '1' * 64, path, D.sha(path))

    def test_selection_completion_and_member_tamper(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            (root / 'jobs').mkdir()
            (root / 'runs').mkdir()
            out = root / 'runs' / D.name_of(2, 'select', None, 1)
            out.mkdir()
            for name in D.SELECT_FILES:
                (out / name).write_bytes(b'content')
            seal = dict(schema_version=1, status='sealed', stage='select', regis=2, inputs={'source': 'bound'},
                        query_labels_read=False, files={name: D.sha(out / name) for name in D.SELECT_FILES})
            (out / 'selection_seal.json').write_text(json.dumps(seal), encoding='utf-8')
            digest = D.sha(out / 'selection_seal.json')
            summary = dict(status='completed', completed=True, engineering_passed=True, automatic_next_stage=False,
                           regis=2, stage='select', selection_seal_sha256=digest, query_labels_read=False,
                           source_model_forward_executed=False, fit_count=2, temperature_fit_count=6,
                           source_model_update_count=0)
            (out / 'summary.json').write_text(json.dumps(summary), encoding='utf-8')
            (root / 'jobs' / (out.name + '.json')).write_text(json.dumps(dict(status='completed', returncode=0,
                 regis=2, stage='select', seed=None, selection_seal_sha256=digest)), encoding='utf-8')
            def verify(folder, filename, expected, **kwargs):
                D.bind(folder / filename, expected)
                value = D.read_json(folder / filename)
                self.assertEqual(value['inputs'], kwargs['inputs'])
                self.assertEqual(set(value['files']), kwargs['member_names'])
                for name, member_hash in value['files'].items():
                    D.bind(folder / name, member_hash)
                return value
            def rebind(folder, filename, expected, value, skip=()):
                D.bind(folder / filename, expected)
                for name, member_hash in value['files'].items():
                    if name not in skip:
                        D.bind(folder / name, member_hash)
            common = types.SimpleNamespace(verify_seal=verify, rebind_seal=rebind,
                                           safe_path=lambda folder, filename: folder / filename)
            with mock.patch.object(D, 'ROOT', root):
                D.verify_stage(common, {'regis': 2}, out, 'select', None, digest, {'source': 'bound'},
                               require_job=True)
                (out / 'models.npz').write_bytes(b'tampered')
                with self.assertRaises(ValueError):
                    D.verify_stage(common, {'regis': 2}, out, 'select', None, digest, {'source': 'bound'},
                                   require_job=True)

    def test_smoke_seal_and_no_fit_gate(self):
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            scene = 'scene0552_01'
            paths = dict(prediction='predictions_' + scene + '.npz', sample='sample_' + scene + '.npz',
                         checks='checks_' + scene + '.json')
            files = {name: '1' * 64 for name in list(paths.values()) +
                     ['input_identity.json', 'runtime.json', 'cost.json']}
            row = dict(scene=scene, points=10, paths=paths, sha256={k: files[v] for k, v in paths.items()})
            branches = ['source', 'zero_update', 'original_linear', 'l2_linear', 'cl2_linear', 'support_selected']
            seal = dict(schema_version=1, status='sealed', stage='smoke', regis=3, seed=20261106,
                        query_labels_read=False, evaluation_performed=False, no_full_probability_saved=True,
                        formal_eligible=False, selection_seal='2' * 64, branches=branches, scenes=[scene],
                        scene_predictions=[row], files=files)
            summary = dict(status='completed', completed=True, engineering_passed=True, automatic_next_stage=False,
                           regis=3, stage='smoke', seed=20261106, scene_count=1, prediction_seal_sha256='3' * 64,
                           query_labels_read=False, evaluation_performed=False, source_model_forward_executed=True,
                           physical_gpu=7, fit_count=0, temperature_fit_count=0, source_model_update_count=0)
            (out / 'summary.json').write_text(json.dumps(summary), encoding='utf-8')
            common = types.SimpleNamespace(verify_seal=lambda *a, **kw: seal, BRANCHES=branches,
                load_plan=lambda ctx: ({}, [dict(scene=scene, points=10)]), rebind_seal=lambda *a, **kw: None)
            D.verify_stage(common, {'regis': 3}, out, 'smoke', 20261106, '3' * 64, {}, '2' * 64)
            summary['fit_count'] = 1
            (out / 'summary.json').write_text(json.dumps(summary), encoding='utf-8')
            with self.assertRaises(ValueError):
                D.verify_stage(common, {'regis': 3}, out, 'smoke', 20261106, '3' * 64, {}, '2' * 64)

    def test_owned_timeout_and_rebind(self):
        helper = mock.Mock()
        child = mock.Mock(pid=123)
        child.wait.side_effect = subprocess.TimeoutExpired('worker', 1)
        spec = dict(regis=3, stage='full', argv=['worker'], outer_wall_seconds=10830)
        with mock.patch.object(D.subprocess, 'Popen', return_value=child) as popen:
            self.assertEqual(D.run_owned(spec, {}, Path('unused'), helper), (124, 'budget_exhausted'))
        helper.stop_owned_child.assert_called_once_with(child)
        self.assertTrue(popen.call_args.kwargs['start_new_session'])
        self.assertEqual(popen.call_args.kwargs['env']['CUDA_VISIBLE_DEVICES'], '7')

    def test_gpu_statistics_and_cpu_render(self):
        for gpu in (1, 7):
            with mock.patch.object(S.subprocess, 'run', return_value=types.SimpleNamespace(
                    returncode=0, stdout='50, 1024, 4096, 3072')) as run:
                self.assertEqual(S.gpu_stats(gpu), [50., 1024., 4096., 3072.])
                self.assertEqual(run.call_args.args[0][:3], ['nvidia-smi', '-i', str(gpu)])
        state = dict(regis=3, stage='select', done=False, error=False, elapsed=0, gpu=None)
        self.assertIn('CPU阶段不使用GPU', S.render(state, None)[0])


if __name__ == '__main__':
    unittest.main()
