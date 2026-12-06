#!/usr/bin/env python3
"""CPU-only isolated tests for manual full-validation orchestration."""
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


D = load('_full_dispatch', 'dispatch.py')
S = load('_full_supervise', 'supervise.py')


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        for name in ('plans_v1', 'jobs', 'runs'):
            (self.root / name).mkdir()
        self.patches = [mock.patch.object(D, 'ROOT', self.root),
                        mock.patch.object(D, 'PLAN', self.root / 'plans_v1/scene_plan.json')]
        for patch in self.patches:
            patch.start()
            self.addCleanup(patch.stop)
        self.scenes = ['scene{:04d}_00'.format(i) for i in range(312)]
        self.write(D.PLAN, {'scenes': [dict(scene=s) for s in self.scenes]})
        self.manifest = self.root / 'plans_v1/code_manifest_v1.json'
        self.write(self.manifest, dict(schema_version=1, core_sha256=D.FIXED['core'],
                   protocol_sha256=D.FIXED['protocol'], plan_sha256=D.FIXED['plan'],
                   worker_sha256='1' * 64, evaluator_sha256='2' * 64,
                   dispatcher_sha256='3' * 64, supervisor_sha256='4' * 64))
        self.manifest_sha = D.sha(self.manifest)
        self.selection = ({str(i): 'a' * 64 for i in range(6)}, {'historical': 'b' * 64})
        self.inputs = D.expected_inputs(D.read_json(self.manifest), self.selection)

    def write(self, path, value):
        path.write_text(json.dumps(value), encoding='utf-8')

    def spec(self, stage, seed=20261106, binding=None, binding_sha=None):
        original = D.bind
        def bind(path, value):
            path = Path(path)
            if path == self.manifest or path == binding or self.root / 'runs' in path.parents:
                return original(path, value)
            D.digest(value)
        with mock.patch.object(D, 'bind', side_effect=bind), \
             mock.patch.object(D, 'selection_inputs', return_value=self.selection):
            return D.specification(stage, seed, 2, self.manifest, self.manifest_sha, binding, binding_sha)

    def make_prediction(self, stage, seed, attempt=1):
        out = self.root / 'runs' / D.name_of(stage, seed, attempt)
        out.mkdir()
        scenes = ['scene0081_00'] if stage == 'smoke' else self.scenes
        files = {}
        def member(name, content=b'mock'):
            (out / name).write_bytes(content)
            files[name] = D.sha(out / name)
        member('input_identity.json', json.dumps(dict(inputs=self.inputs, inference_seed=seed,
                                                       query_labels_read=False, physical_gpu=1)).encode())
        member('runtime.json')
        member('cost.json', json.dumps(dict(fit_count=0, temperature_fit_count=0,
                                             source_model_forward_executed=True)).encode())
        rows = []
        for scene in scenes:
            paths = dict(prediction='predictions_' + scene + '.npz', sample='sample_' + scene + '.npz',
                         checks='checks_' + scene + '.json')
            for kind, name in paths.items():
                content = (json.dumps(dict(source_model_forward_executed=True, query_labels_read=False,
                                           adapter_checks=dict(source_model_forward_executed=False))).encode()
                           if kind == 'checks' else b'mock')
                member(name, content)
            rows.append(dict(scene=scene, points=1, paths=paths, sha256={k: files[v] for k, v in paths.items()}))
        seal = dict(schema_version=1, status='sealed', stage=stage, seed=seed, inputs=self.inputs,
                    query_labels_read=False, evaluation_performed=False, formal_eligible=False,
                    no_full_probability_saved=True, selection_seal=D.FIXED['selection_seal'],
                    branches=D.BRANCHES, scenes=scenes, scene_predictions=rows, files=files)
        self.write(out / 'prediction_seal.json', seal)
        digest = D.sha(out / 'prediction_seal.json')
        self.write(out / 'summary.json', dict(status='completed', completed=True, engineering_passed=True,
                   stage=stage, seed=seed, fit_count=0, temperature_fit_count=0,
                   source_model_forward_executed=True, query_labels_read=False, prediction_seal_sha256=digest))
        self.write(self.root / 'jobs' / (out.name + '.json'),
                   dict(status='completed', returncode=0, prediction_seal_sha256=digest))
        return out, digest

    def binding(self, **kwargs):
        path = self.root / 'plans_v1/binding.json'
        self.write(path, dict(schema_version=1, manifest_sha256=self.manifest_sha, **kwargs))
        return path, D.sha(path)

    def test_ast_and_contract(self):
        for module in (D, S):
            path = Path(module.__file__)
            ast.parse(path.read_text(encoding='utf-8'), filename=str(path), feature_version=(3, 8))
        ast.parse(Path(__file__).read_text(encoding='utf-8'), filename=__file__, feature_version=(3, 8))
        self.assertEqual(D.BUDGETS, {'smoke': (600, 630), 'full': (10800, 10830), 'evaluate': (600, 630)})
        self.assertEqual(D.GPU_LOCK.name, 'gpu1.lock')
        self.assertEqual(D.name_of('full', 20261107, 3), 'full_seed20261107_attempt3')

    def test_smoke_spec_without_future_binding(self):
        spec = self.spec('smoke')
        self.assertEqual(spec['argv'][3], str(D.WORKER))
        self.assertEqual(spec['argv'][spec['argv'].index('--selection-dir') + 1], str(D.SELECTION))
        self.assertEqual(spec['device'], 'gpu1')
        self.assertFalse(spec['automatic_next_stage'])
        with self.assertRaises(ValueError):
            self.spec('smoke', 20261107)
        with self.assertRaises(ValueError):
            self.spec('full')

    def test_binding_order_and_completed_jobs(self):
        smoke, smoke_sha = self.make_prediction('smoke', 20261106)
        path, sha = self.binding(smoke_dir=str(smoke), smoke_seal_sha256=smoke_sha)
        self.assertEqual(self.spec('full', binding=path, binding_sha=sha)['stage'], 'full')
        with self.assertRaises(ValueError):
            self.spec('full', 20261107, path, sha)
        first, first_sha = self.make_prediction('full', 20261106, 3)
        path, sha = self.binding(smoke_dir=str(smoke), smoke_seal_sha256=smoke_sha,
                                 first_dir=str(first), first_seal_sha256=first_sha)
        self.spec('full', 20261107, path, sha)
        job = self.root / 'jobs' / (first.name + '.json')
        self.write(job, dict(status='failed', returncode=1, prediction_seal_sha256=first_sha))
        with self.assertRaises(ValueError):
            self.spec('full', 20261107, path, sha)

    def test_prediction_integrity_and_actual_forward(self):
        out, sha = self.make_prediction('smoke', 20261106)
        D.prediction(out, 'smoke', 20261106, sha, self.inputs, True)
        summary = D.read_json(out / 'summary.json')
        for key, value in (('source_model_forward_executed', False), ('fit_count', 1), ('query_labels_read', True)):
            self.write(out / 'summary.json', dict(summary, **{key: value}))
            with self.assertRaises(ValueError):
                D.prediction(out, 'smoke', 20261106, sha, self.inputs, True)
        self.write(out / 'summary.json', summary)
        (out / 'sample_scene0081_00.npz').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            D.prediction(out, 'smoke', 20261106, sha, self.inputs, True)

    def test_evaluation_identity(self):
        first, first_sha = self.make_prediction('full', 20261106)
        second, second_sha = self.make_prediction('full', 20261107)
        path, binding_sha = self.binding(first_dir=str(first), first_seal_sha256=first_sha,
                                         second_dir=str(second), second_seal_sha256=second_sha)
        spec = self.spec('evaluate', binding=path, binding_sha=binding_sha)
        self.assertEqual(spec['device'], 'cpu')
        out = self.root / 'runs' / D.name_of('evaluate', 20261106, 2)
        out.mkdir()
        identity = dict(protocol_sha256=D.FIXED['protocol'], plan_sha256=D.FIXED['plan'],
            selection_seal_sha256=D.FIXED['selection_seal'], first_prediction_seal_sha256=first_sha,
            second_prediction_seal_sha256=second_sha, prediction_worker_sha256=self.inputs['worker'],
            evaluator_sha256=spec['evaluator_sha256'], reference_evaluator_sha256=D.FIXED['reference_evaluator'],
            prediction_inputs=self.inputs)
        self.write(out / 'input_identity.json', identity)
        self.write(out / 'cost.json', dict(fit_count=0, temperature_fit_count=0, model_forward_count=0))
        for name in ('evaluation.json', 'confusion.npz', 'results_summary.json'):
            (out / name).write_bytes(b'mock')
        seal = dict(schema_version=1, status='sealed', stage=D.EVAL_STAGE,
                    selection_seal_sha256=D.FIXED['selection_seal'], first_prediction_seal_sha256=first_sha,
                    second_prediction_seal_sha256=second_sha, files={name: D.sha(out / name) for name in D.EVAL_FILES})
        self.write(out / 'evaluation_seal.json', seal)
        digest = D.sha(out / 'evaluation_seal.json')
        self.write(out / 'summary.json', dict(status='completed', completed=True, engineering_passed=True,
                   stage=D.EVAL_STAGE, evaluation_performed=True, query_labels_read=True, evaluation_seal_sha256=digest))
        self.assertEqual(D.completed_stage(spec), ('evaluation_seal_sha256', digest))
        identity['plan_sha256'] = '0' * 64
        self.write(out / 'input_identity.json', identity)
        with self.assertRaises(ValueError):
            D.completed_stage(spec)

    def test_owned_environment_and_cleanup(self):
        helper = mock.Mock()
        for stage in D.BUDGETS:
            child = mock.Mock(pid=123)
            child.wait.side_effect = subprocess.TimeoutExpired('worker', 1)
            with mock.patch.object(D.subprocess, 'Popen', return_value=child) as popen:
                result = D.run_owned(dict(stage=stage, argv=['worker'], outer_wall_seconds=1), {}, self.root / 'job', helper)
            self.assertEqual(result, (124, 'budget_exhausted'))
            kwargs = popen.call_args.kwargs
            self.assertTrue(kwargs['start_new_session'])
            self.assertEqual(kwargs['env']['CUDA_DEVICE_ORDER'], 'PCI_BUS_ID')
            self.assertEqual(kwargs['env']['CUDA_VISIBLE_DEVICES'], '' if stage == 'evaluate' else '1')
            self.assertTrue(all(kwargs['env'][k] == '4' for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                                                                  'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')))
        self.assertEqual(helper.stop_owned_child.call_count, 3)

    def test_monitor_routing_and_cpu(self):
        with mock.patch.object(S.subprocess, 'run', return_value=types.SimpleNamespace(
                returncode=0, stdout='50, 1024, 4096, 3072')) as run:
            self.assertEqual(S.gpu_stats(), [50., 1024., 4096., 3072.])
            self.assertEqual(run.call_args.args[0][:3], ['nvidia-smi', '-i', '1'])
        with mock.patch.object(S, 'ROOT', self.root), mock.patch.object(S, 'gpu_stats') as gpu, \
             mock.patch.object(S, 'process_alive', return_value=False):
            state = S.probe('evaluate', 20261106, 1)
            gpu.assert_not_called()
            self.assertIn('CPU阶段不使用GPU', S.render(state, None)[0])
        with mock.patch.object(S.subprocess, 'run', return_value=types.SimpleNamespace(returncode=1, stdout='')) as run:
            self.assertIsNone(S.fetch('full', 20261107, 1))
            command = run.call_args.args[0][-1]
            self.assertIn(S.ROOT_POSIX + '/supervision_v1/supervise.py probe', command)
            self.assertNotIn('\\', command)


if __name__ == '__main__':
    unittest.main()
