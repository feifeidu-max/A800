#!/usr/bin/env python3
"""CPU-only synthetic checks for shrinkage-discriminant orchestration."""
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


D = load('_dual_dispatch', 'dispatch.py')
S = load('_dual_supervise', 'supervise.py')


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name).resolve()
        for name in ('plans_v1', 'jobs', 'runs'):
            (self.root / name).mkdir()
        self.patch = mock.patch.object(D, 'ROOT', self.root)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        self.manifest = self.root / 'plans_v1' / 'code_manifest_v1.json'
        self.manifest.write_text(json.dumps(dict(schema_version=1, dispatcher_sha256='1' * 64,
            supervisor_sha256='2' * 64, worker_sha256='3' * 64, evaluator_sha256='4' * 64,
            core_sha256='5' * 64, protocol_sha256=D.FIXED['protocol'])), encoding='utf-8')
        self.manifest_sha = D.sha(self.manifest)
        self.inputs = dict(core='5' * 64, protocol=D.FIXED['protocol'], worker='3' * 64,
                           cache_worker=D.FIXED['cache_worker'], runtime_worker=D.FIXED['runtime_worker'],
                           old_selection_seal=D.FIXED['old_selection'], source_support=D.FIXED['source_support'],
                           source_support_seal=D.FIXED['source_support_seal'], bank=D.FIXED['bank'],
                           bank_manifest=D.FIXED['bank_manifest'], old_selection_files={str(i): 'a' * 64 for i in range(6)},
                           old_selection_inputs={'worker': D.FIXED['old_producer']})
        self.selection_sha = self.make_stage('select', self.inputs)

    def write(self, path, data):
        path.write_text(json.dumps(data), encoding='utf-8')

    def make_stage(self, stage, inputs):
        name = D.name_of(stage, 1)
        out = self.root / 'runs' / name
        out.mkdir()
        filename = 'selection_seal.json' if stage == 'select' else 'prediction_seal.json'
        seal = dict(schema_version=1, status='sealed', stage=stage, query_labels_read=False, inputs=dict(inputs))
        if stage == 'select':
            names = {'selection.json', 'support_oof.npz', 'models.npz', 'input_identity.json', 'runtime.json', 'cost.json'}
        else:
            scenes = (['scene0081_00'] if stage == 'smoke' else
                      ['scene{:04d}_00'.format(i) for i in range({'dev12': 12, 'dev24': 24}[stage])])
            names = {'input_identity.json', 'runtime.json', 'cost.json'}
            names.update(p + scene + suffix for scene in scenes for p, suffix in
                         (('predictions_', '.npz'), ('sample_', '.npz'), ('checks_', '.json')))
            seal.update(scenes=scenes, scene_predictions=[dict(scene=s, points=1) for s in scenes],
                        branches=['source', 'zero_update', 'original_linear', 'nll_selected', 'hm_selected'],
                        selection_seal=inputs['selection_seal'], no_full_probability_saved=True,
                        evaluation_performed=False)
        for member in names:
            (out / member).write_bytes(b'mock')
        self.write(out / 'input_identity.json', dict(inputs=seal['inputs']))
        if stage == 'select':
            self.write(out / 'selection.json', dict(variants={'raw': {}, 'l2': {}, 'cl2': {}},
                winner=dict(variant=None, lambda_rel=None, temperature=None, alpha=0), model_reused=None,
                fit_count=0, temperature_fit_count=0, oof_fit_count=0, final_fit_count=0))
            self.write(out / 'cost.json', dict(fit_count=0, temperature_fit_count=0,
                                               oof_fit_count=0, final_fit_count=0))
        seal['files'] = {member: D.sha(out / member) for member in names}
        self.write(out / filename, seal)
        digest = D.sha(out / filename)
        key = filename.replace('.json', '_sha256')
        self.write(out / 'summary.json', dict(status='completed', completed=True, engineering_passed=True,
                   stage=stage, query_labels_read=False, fit_count=0, oof_fit_count=0,
                   final_fit_count=0, temperature_fit_count=0, **{key: digest}))
        self.write(self.root / 'jobs' / (name + '.json'), dict(status='completed', returncode=0, **{key: digest}))
        return digest

    def binding(self, stage):
        value = dict(schema_version=1, manifest_sha256=self.manifest_sha,
                     selection_dir=str(self.root / 'runs/select_attempt1'),
                     selection_seal_sha256=self.selection_sha)
        if stage.startswith('evaluate'):
            prediction_stage = 'dev' + stage[-2:]
            pred_inputs = dict(self.inputs, selection_seal=self.selection_sha, cache_seal=D.CACHES[prediction_stage][1])
            value.update(prediction_dir=str(self.root / 'runs' / D.name_of(prediction_stage, 1)),
                         prediction_seal_sha256=self.make_stage(prediction_stage, pred_inputs))
        path = self.root / 'plans_v1' / (stage + '_binding.json')
        self.write(path, value)
        return path, D.sha(path)

    def spec(self, stage, path=None, expected=None):
        original = D.bind
        def bind(path_value, digest):
            path_value = Path(path_value)
            if path_value == self.manifest or (path is not None and path_value == path) or self.root / 'runs' in path_value.parents:
                return original(path_value, digest)
            D.digest(digest)
        with mock.patch.object(D, 'bind', side_effect=bind):
            extra = (str(D.SOURCE_SUPPORT), str(D.BANK), str(D.BANK_MANIFEST)) if stage == 'select' else (None, None, None)
            return D.specification(stage, 1, self.manifest, self.manifest_sha, path, expected, *extra)

    def test_ast_help_and_stage_names(self):
        for path in (Path(D.__file__), Path(S.__file__), Path(__file__)):
            ast.parse(path.read_text(encoding='utf-8'), filename=path.name, feature_version=(3, 8))
        self.assertEqual(D.name_of('evaluate24', 3), 'evaluate24_attempt3')
        self.assertEqual(D.BUDGETS, {'select': (600, 630), 'smoke': (120, 150), 'dev12': (600, 630),
                                    'dev24': (1200, 1230), 'evaluate12': (300, 330), 'evaluate24': (300, 330)})
        self.assertIn('gpu1.lock', str(D.GPU_LOCK))

    def test_specifications_cache_and_external_binding(self):
        select = self.spec('select')
        self.assertEqual(select['device'], 'cpu')
        self.assertEqual(select['argv'][select['argv'].index('--stage') + 1], 'select')
        self.assertNotIn('--cache-root', select['argv'])
        for flag, expected in (('--source-support', D.SOURCE_SUPPORT), ('--bank', D.BANK),
                               ('--bank-manifest', D.BANK_MANIFEST), ('--runtime-worker', D.RUNTIME_WORKER)):
            self.assertEqual(select['argv'][select['argv'].index(flag) + 1], str(expected))
        self.assertFalse(select['automatic_next_stage'])
        for stage in ('smoke', 'dev12', 'dev24'):
            path, expected = self.binding(stage)
            spec = self.spec(stage, path, expected)
            cache, cache_sha = D.CACHES['dev12' if stage == 'smoke' else stage]
            self.assertEqual(spec['device'], 'gpu1')
            for flag in ('--source-support', '--bank', '--bank-manifest'):
                self.assertNotIn(flag, spec['argv'])
            self.assertEqual(spec['argv'][spec['argv'].index('--runtime-worker') + 1], str(D.RUNTIME_WORKER))
            self.assertEqual(spec['argv'][spec['argv'].index('--cache-root') + 1], str(cache))
            self.assertEqual(spec['argv'][spec['argv'].index('--cache-seal-sha256') + 1], cache_sha)
            self.assertEqual((spec['wall_seconds'], spec['outer_wall_seconds']), D.BUDGETS[stage])
            with self.assertRaises(ValueError):
                self.spec(stage, path, '0' * 64)
        path, expected = self.binding('evaluate12')
        spec = self.spec('evaluate12', path, expected)
        self.assertEqual(spec['device'], 'cpu')
        self.assertEqual(spec['argv'][spec['argv'].index('--stage') + 1], 'dev12')
        self.assertEqual(spec['argv'][3], str(D.EVALUATOR))
        with self.assertRaises(ValueError):
            self.spec('smoke')
        with self.assertRaises(ValueError):
            self.spec('select', path, expected)
        with self.assertRaises(ValueError):
            with mock.patch.object(D, 'bind', wraps=D.bind):
                D.specification('select', 1, self.manifest, '0' * 64)

    def test_preceding_seal_summary_and_job_fail_closed(self):
        path, expected = self.binding('smoke')
        self.spec('smoke', path, expected)
        job_path = self.root / 'jobs/select_attempt1.json'
        job = D.read_json(job_path)
        for bad in (dict(job, status='failed'), dict(job, returncode=1), dict(job, selection_seal_sha256='0' * 64)):
            self.write(job_path, bad)
            with self.assertRaises(ValueError):
                self.spec('smoke', path, expected)
        self.write(job_path, job)
        summary = self.root / 'runs/select_attempt1/summary.json'
        data = D.read_json(summary)
        self.write(summary, dict(data, engineering_passed=False))
        with self.assertRaises(ValueError):
            self.spec('smoke', path, expected)
        self.write(summary, data)
        seal = self.root / 'runs/select_attempt1/selection_seal.json'
        data = D.read_json(seal)
        data['inputs']['worker'] = '5' * 64
        self.write(seal, data)
        with self.assertRaises(ValueError):
            self.spec('smoke', path, expected)

    def test_evaluation_terminal_sealed_identity(self):
        stage = 'evaluate12'
        out = self.root / 'runs/evaluate12_attempt1'
        out.mkdir()
        prediction = self.root / 'runs/dev12_attempt1'
        prediction.mkdir()
        self.write(prediction / 'prediction_seal.json', {'inputs': {'synthetic': 'identity'}})
        values = dict(prediction_dir=str(prediction), prediction_seal_sha256=D.sha(prediction / 'prediction_seal.json'),
                      selection_seal_sha256='2' * 64, prediction_worker_sha256='3' * 64)
        identity = dict({key: value for key, value in values.items() if key != 'prediction_dir'},
                        prediction_inputs={'synthetic': 'identity'}, protocol_sha256=D.FIXED['protocol'],
                        evaluator_sha256='4' * 64, reference_evaluator_sha256=D.FIXED['reference_evaluator'],
                        cache_seal_sha256=D.CACHES['dev12'][1])
        self.write(out / 'input_identity.json', identity)
        self.write(out / 'cost.json', dict(fit_count=0, temperature_fit_count=0, model_forward_count=0))
        for name in ('evaluation.json', 'confusion.npz', 'results_summary.json'):
            (out / name).write_bytes(b'mock')
        seal = dict(schema_version=1, status='sealed', stage='support_hm_selection_dev12',
                    prediction_seal_sha256=values['prediction_seal_sha256'],
                    selection_seal_sha256=values['selection_seal_sha256'],
                    files={name: D.sha(out / name) for name in
                           ('input_identity.json', 'cost.json', 'evaluation.json', 'confusion.npz', 'results_summary.json')})
        self.write(out / 'evaluation_seal.json', seal)
        digest = D.sha(out / 'evaluation_seal.json')
        self.write(out / 'summary.json', dict(status='completed', completed=True, engineering_passed=True,
                   stage=seal['stage'], evaluation_performed=True, query_labels_read=True, evaluation_seal_sha256=digest))
        argv = ['python', '-I', '-B', 'worker']
        for key, value in values.items():
            argv.extend(['--' + key.replace('_', '-'), value])
        spec = dict(stage=stage, attempt=1, argv=argv, worker_sha256='4' * 64)
        self.assertEqual(D.completed_stage(spec), ('evaluation_seal_sha256', digest))
        identity['cache_seal_sha256'] = '0' * 64
        self.write(out / 'input_identity.json', identity)
        with self.assertRaises(ValueError):
            D.completed_stage(spec)

    def test_fit_counts_and_selection_inventory(self):
        for count in (0, 1):
            D.check_counts(dict(fit_count=count, temperature_fit_count=0), 'select')
        for count, temperature in ((0, 3), (2, 0), (573, 0), (True, 0), (1, 1)):
            with self.assertRaises(ValueError):
                D.check_counts(dict(fit_count=count, temperature_fit_count=temperature), 'select')
        path, expected = self.binding('smoke')
        selection = self.root / 'runs/select_attempt1'
        member = selection / 'models.npz'
        member.write_bytes(b'tampered')
        with self.assertRaises(ValueError):
            self.spec('smoke', path, expected)

    def test_selection_terminal_identity(self):
        spec = self.spec('select')
        self.assertEqual(D.completed_stage(spec), ('selection_seal_sha256', self.selection_sha))
        summary_path = self.root / 'runs/select_attempt1/summary.json'
        summary = D.read_json(summary_path)
        summary['fit_count'] = 1
        self.write(summary_path, summary)
        with self.assertRaises(ValueError):
            D.completed_stage(spec)

    def test_selection_counts_and_monitor_fail_closed(self):
        out = self.root / 'runs/select_attempt1'
        summary = D.read_json(out / 'summary.json')
        D.check_selection_counts(out, summary)
        selection = D.read_json(out / 'selection.json')
        selection['winner'] = dict(variant='invalid', lambda_rel=.1, temperature=1., alpha=.1)
        self.write(out / 'selection.json', selection)
        with self.assertRaises(ValueError):
            D.check_selection_counts(out, summary)
        with mock.patch.object(S, 'ROOT', self.root):
            job = D.read_json(self.root / 'jobs/select_attempt1.json')
            self.assertFalse(S.valid_completion('select', job, summary, out))

    def test_query_predecessor_does_not_open_support_oof(self):
        path, expected = self.binding('smoke')
        original = D.bind
        def bind(path_value, digest):
            self.assertNotEqual(Path(path_value).name, 'support_oof.npz')
            if Path(path_value) == self.manifest or Path(path_value) == path or self.root / 'runs' in Path(path_value).parents:
                return original(path_value, digest)
            D.digest(digest)
        with mock.patch.object(D, 'bind', side_effect=bind):
            D.specification('smoke', 1, self.manifest, self.manifest_sha, path, expected)

    def test_reuse_and_final_fit_accounting(self):
        out = self.root / 'runs/select_attempt1'
        selection = D.read_json(out / 'selection.json')
        selection['winner'] = dict(variant='raw', lambda_rel=.1, temperature=1., alpha=.1)
        selection['model_reused'] = 'raw'
        self.write(out / 'selection.json', selection)
        summary = D.read_json(out / 'summary.json')
        D.check_selection_counts(out, summary)
        selection['model_reused'] = None
        self.write(out / 'selection.json', selection)
        with self.assertRaises(ValueError):
            D.check_selection_counts(out, summary)
        for name in ('selection.json', 'cost.json'):
            data = D.read_json(out / name)
            data.update(fit_count=1, final_fit_count=1)
            self.write(out / name, data)
        summary.update(fit_count=1, final_fit_count=1)
        D.check_selection_counts(out, summary)

    def test_cleanup_targets_only_owned_group(self):
        child = mock.Mock(pid=9123)
        with mock.patch.object(D.os, 'killpg', side_effect=[None, ProcessLookupError], create=True) as killpg:
            D.stop_owned_group(child)
        self.assertEqual(killpg.call_args_list, [mock.call(9123, D.signal.SIGTERM), mock.call(9123, 0)])
        child.wait.assert_called_once()

    def test_owned_environment_cleanup_and_monitor(self):
        child = mock.Mock(pid=12345)
        child.wait.side_effect = subprocess.TimeoutExpired('mock', 1)
        helper = mock.Mock()
        for stage in D.BUDGETS:
            with mock.patch.dict(D.os.environ, {'CUDA_VISIBLE_DEVICES': '1'}), \
                 mock.patch.object(D.subprocess, 'Popen', return_value=child) as popen, \
                 mock.patch.object(D, 'stop_owned_group') as cleanup:
                self.assertEqual(D.run_owned(dict(stage=stage, argv=['worker'], outer_wall_seconds=1),
                                             {}, self.root / 'state.json', helper), (124, 'budget_exhausted'))
                env = popen.call_args.kwargs['env']
                self.assertEqual(env['CUDA_VISIBLE_DEVICES'], '1' if stage in D.GPU_STAGES else '')
                self.assertEqual(env['CUDA_DEVICE_ORDER'], 'PCI_BUS_ID')
                self.assertTrue(popen.call_args.kwargs['start_new_session'])
                self.assertTrue(all(env[key] == '4' for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                                                                 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')))
                cleanup.assert_called_once_with(child)
        for stage in ('select', 'evaluate12', 'evaluate24'):
            with mock.patch.object(S, 'ROOT', self.root), mock.patch.object(S, 'gpu_stats') as gpu, \
                 mock.patch.object(S, 'process_alive', return_value=False):
                state = S.probe(stage, 1)
                gpu.assert_not_called()
                self.assertIsNone(state['gpu'])
                self.assertIn('CPU阶段不使用GPU', S.render(state, None)[0])
        with mock.patch.object(S.subprocess, 'run', return_value=types.SimpleNamespace(
                returncode=0, stdout='50, 1024, 4096, 3072')) as run:
            self.assertEqual(S.gpu_stats(), [50., 1024., 4096., 3072.])
            self.assertEqual(run.call_args.args[0][:3], ['nvidia-smi', '-i', '1'])


if __name__ == '__main__':
    unittest.main()
