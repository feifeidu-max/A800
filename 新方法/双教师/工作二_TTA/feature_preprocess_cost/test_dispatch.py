#!/usr/bin/env python3
"""CPU-only mocked checks for the manual GPU7 cost dispatcher."""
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


D = load('_feature_cost_dispatch', 'dispatch.py')
S = load('_feature_cost_supervise', 'supervise.py')


class Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        for directory in ('runs', 'jobs', 'plans_v1'):
            (self.root / directory).mkdir()
        self.patcher = mock.patch.object(D, 'ROOT', self.root)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)
        self.manifest = self.root / 'plans_v1/code_manifest_v1.json'
        self.write(self.manifest, dict(schema_version=1, protocol_sha256=D.FIXED['protocol'],
                   worker_sha256='1' * 64, dispatcher_sha256='2' * 64, supervisor_sha256='3' * 64))
        self.manifest_sha = D.sha(self.manifest)
        self.selection = ({'mock': '4' * 64}, {'source': '5' * 64})
        self.inputs = D.expected_inputs(D.read_json(self.manifest), self.selection)

    def write(self, path, value):
        path.write_text(json.dumps(value), encoding='utf-8')

    def spec(self, round_index, arm, binding=None, binding_sha=None):
        original = D.bind
        def bind(path, expected):
            path = Path(path)
            if path == self.manifest or path == binding or self.root / 'runs' in path.parents:
                return original(path, expected)
            D.digest(expected)
        with mock.patch.object(D, 'bind', side_effect=bind), \
             mock.patch.object(D, 'selection_inputs', return_value=self.selection), \
             mock.patch.object(D, 'verify_reference'):
            return D.specification(round_index, arm, 2, self.manifest, self.manifest_sha, binding, binding_sha)

    def binding(self, out, seal_sha, **extra):
        path = self.root / 'plans_v1/binding.json'
        self.write(path, dict(schema_version=1, manifest_sha256=self.manifest_sha,
                              previous_dir=str(out), previous_seal_sha256=seal_sha, **extra))
        return path, D.sha(path)

    def cost(self, round_index, arm):
        out = self.root / 'runs' / D.name_of(round_index, arm, 1)
        out.mkdir()
        files, rows = {}, []
        def member(name, data):
            (out / name).write_bytes(data)
            files[name] = D.sha(out / name)
        for name in ('input_identity.json', 'runtime.json', 'cost.json'):
            member(name, b'{}')
        for scene, points in D.SCENES:
            paths = D.member_paths(scene)
            for key, name in paths.items():
                data = (json.dumps(dict(reference_prediction_exact=True, reference_probability_sha_exact=True,
                                        source_model_forward_executed=True, query_labels_read=False)).encode()
                        if key == 'checks' else b'mock')
                member(name, data)
            rows.append(dict(scene=scene, points=points, paths=paths,
                             sha256={key: files[name] for key, name in paths.items()}))
        seal = dict(schema_version=1, status='sealed', arm=arm, round=round_index, seed=D.SEED,
                    inputs=self.inputs, files=files, scene_records=rows,
                    query_labels_read=False, full_probability_saved=False)
        self.write(out / 'cost_seal.json', seal)
        value = D.sha(out / 'cost_seal.json')
        summary = dict(status='completed', completed=True, engineering_passed=True, arm=arm, round=round_index,
                       seed=D.SEED, scene_count=3, source_model_forward_executed=True, query_labels_read=False,
                       automatic_next_stage=False, fit_count=0, temperature_fit_count=0, source_model_update_count=0,
                       cost_seal_sha256=value)
        self.write(out / 'summary.json', summary)
        self.write(self.root / 'jobs' / (out.name + '.json'), dict(status='completed', returncode=0,
                   arm=arm, round=round_index, cost_seal_sha256=value))
        return out, value

    def test_reference_quantiles_use_point_order(self):
        plan = self.root / 'plans_v1/scene_plan.json'
        reference = self.root / 'reference'
        reference.mkdir()
        points = ([1000 + i for i in range(77)] + [91978] +
                  [100000 + i for i in range(77)] + [145650] +
                  [150000 + i for i in range(77)] + [200947] +
                  [210000 + i for i in range(78)])
        planned = [dict(scene='scene{:04d}_00'.format(1000 + i), points=n)
                   for i, n in enumerate(points)]
        for index, (scene, _) in zip((77, 155, 233), D.SCENES):
            planned[index]['scene'] = scene
        planned.sort(key=lambda row: row['scene'])
        self.assertNotEqual([planned[i]['scene'] for i in (77, 155, 233)], [s for s, _ in D.SCENES])
        self.write(plan, dict(scenes=planned))
        files = {}
        for scene, _ in D.SCENES:
            for name in D.member_paths(scene).values():
                (reference / name).write_bytes(b'mock')
                files[name] = D.sha(reference / name)
        for name in ('input_identity.json', 'runtime.json', 'cost.json'):
            (reference / name).write_bytes(b'mock')
            files[name] = D.sha(reference / name)
        files.update({'unused_{}'.format(i): '0' * 64 for i in range(927)})
        rows = []
        for row in planned:
            paths = D.member_paths(row['scene'])
            rows.append(dict(scene=row['scene'], points=row['points'], paths=paths,
                             sha256={key: files.get(name, '0' * 64) for key, name in paths.items()}))
        inputs = dict(plan=D.FIXED['plan'], worker=D.FIXED['full_worker'],
                      full_reference=D.FIXED['full_reference'], adapter_worker=D.FIXED['adapter_worker'],
                      core=D.FIXED['core'], cache_worker=D.FIXED['cache_worker'], extractor=D.FIXED['extractor'],
                      config=D.FIXED['config'], checkpoint=D.FIXED['checkpoint'],
                      selection_seal=D.FIXED['selection_seal'], selection_files=self.selection[0],
                      selection_inputs=self.selection[1])
        seal = dict(schema_version=1, status='sealed', stage='full', seed=D.SEED, branches=D.BRANCHES,
                    selection_seal=D.FIXED['selection_seal'], query_labels_read=False, evaluation_performed=False,
                    no_full_probability_saved=True, inputs=inputs, files=files,
                    scenes=[row['scene'] for row in planned], scene_predictions=rows)
        sealpath = reference / 'prediction_seal.json'
        self.write(sealpath, seal)
        fixed = dict(D.FIXED, reference_prediction=D.sha(sealpath))
        with mock.patch.object(D, 'PLAN', plan), mock.patch.object(D, 'REFERENCE', reference), \
             mock.patch.object(D, 'FIXED', fixed):
            D.verify_reference(self.selection)
            next(row for row in planned if row['points'] == 210000)['points'] = 1
            self.write(plan, dict(scenes=planned))
            with self.assertRaisesRegex(ValueError, 'reference quantile scenes'):
                D.verify_reference(self.selection)

    def test_ast_order_and_contract(self):
        for module in (D, S):
            path = Path(module.__file__)
            ast.parse(path.read_text(encoding='utf-8'), filename=str(path), feature_version=(3, 8))
        ast.parse(Path(__file__).read_text(encoding='utf-8'), filename=__file__, feature_version=(3, 8))
        self.assertEqual(D.ORDER, [(1, 'source_with_features'), (1, 'raw'), (1, 'cl2'),
                                   (2, 'cl2'), (2, 'raw'), (2, 'source_with_features')])
        self.assertEqual(D.GPU_LOCK.name, 'gpu7.lock')
        spec = self.spec(1, 'source_with_features')
        self.assertEqual((spec['wall_seconds'], spec['outer_wall_seconds']), (1800, 1830))
        self.assertFalse(spec['automatic_next_stage'])
        self.assertEqual(set(spec['argv'][4::2]), {'--arm', '--round', '--plan', '--protocol', '--worker-sha256',
             '--fee-reference', '--full-reference', '--full-worker', '--adapter-worker', '--core', '--cache-worker',
             '--extractor', '--config', '--checkpoint', '--selection-dir', '--reference-prediction-dir', '--out-dir'})

    def test_binding_required_and_exact_schema(self):
        with self.assertRaises(ValueError):
            self.spec(1, 'raw')
        out, value = self.cost(1, 'source_with_features')
        path, digest = self.binding(out, value)
        with self.assertRaises(ValueError):
            self.spec(1, 'source_with_features', path, digest)
        self.spec(1, 'raw', path, digest)
        path, digest = self.binding(out, value, unexpected=True)
        with self.assertRaises(ValueError):
            self.spec(1, 'raw', path, digest)

    def test_direct_predecessor_and_external_digest(self):
        out, value = self.cost(1, 'source_with_features')
        path, digest = self.binding(out, value)
        with self.assertRaises(ValueError):
            self.spec(1, 'cl2', path, digest)
        path, digest = self.binding(out, 'a' * 64)
        with self.assertRaises(ValueError):
            self.spec(1, 'raw', path, digest)
        path, digest = self.binding(out, value)
        with self.assertRaises(ValueError):
            self.spec(1, 'raw', path, '0' * 64)
        self.write(self.root / 'jobs' / (out.name + '.json'), dict(status='failed', returncode=1))
        with self.assertRaises(ValueError):
            self.spec(1, 'raw', path, digest)

    def test_every_transition(self):
        for pos in range(1, len(D.ORDER)):
            previous = D.ORDER[pos - 1]
            out, value = self.cost(*previous)
            path, digest = self.binding(out, value)
            self.spec(*D.ORDER[pos], binding=path, binding_sha=digest)

    def test_tampered_members_and_reference_gates(self):
        out, value = self.cost(1, 'source_with_features')
        D.verify_cost(out, 'source_with_features', 1, value, self.inputs, True)
        scene = D.SCENES[0][0]
        checks_path = out / D.member_paths(scene)['checks']
        checks = D.read_json(checks_path)
        checks['reference_probability_sha_exact'] = False
        self.write(checks_path, checks)
        with self.assertRaises(ValueError):
            D.verify_cost(out, 'source_with_features', 1, value, self.inputs, True)
        (out / D.member_paths(scene)['sample']).write_bytes(b'tampered')
        with self.assertRaises(ValueError):
            D.verify_cost(out, 'source_with_features', 1, value, self.inputs, True)

    def test_owned_timeout_cleanup_and_recheck(self):
        helper = mock.Mock()
        child = mock.Mock(pid=123)
        child.wait.side_effect = subprocess.TimeoutExpired('worker', 1)
        spec = dict(arm='raw', round=1, attempt=1, argv=['worker'], outer_wall_seconds=1830,
                    manifest_path='m', manifest_sha256='s', binding_path='b', binding_sha256='h')
        with mock.patch.object(D.subprocess, 'Popen', return_value=child) as popen, \
             mock.patch.object(D, 'specification', return_value=spec) as check:
            self.assertEqual(D.run_owned(spec, {}, self.root / 'job', helper), (124, 'budget_exhausted'))
        helper.stop_owned_child.assert_called_once_with(child)
        check.assert_called_once()
        kwargs = popen.call_args.kwargs
        self.assertTrue(kwargs['start_new_session'])
        self.assertEqual(kwargs['env']['CUDA_VISIBLE_DEVICES'], '7')
        self.assertEqual(kwargs['env']['CUDA_DEVICE_ORDER'], 'PCI_BUS_ID')
        self.assertTrue(all(kwargs['env'][key] == '4' for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                                                                    'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')))

    def test_monitor_gpu_and_remote_path(self):
        with mock.patch.object(S.subprocess, 'run', return_value=types.SimpleNamespace(
                returncode=0, stdout='50, 1024, 4096, 3072')) as run:
            self.assertEqual(S.gpu_stats(), [50., 1024., 4096., 3072.])
            self.assertEqual(run.call_args.args[0][:3], ['nvidia-smi', '-i', '7'])
        with mock.patch.object(S.subprocess, 'run', return_value=types.SimpleNamespace(returncode=1, stdout='')) as run:
            self.assertIsNone(S.fetch('raw', 1, 1))
            command = run.call_args.args[0][-1]
            self.assertIn(S.ROOT_POSIX + '/supervision_v1/supervise.py probe', command)
            self.assertNotIn('gpu1', command.lower())


if __name__ == '__main__':
    unittest.main()
