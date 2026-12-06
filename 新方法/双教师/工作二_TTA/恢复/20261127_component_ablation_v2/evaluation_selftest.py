#!/usr/bin/env python3
"""CPU-only synthetic integration checks for the v2 evaluation barrier and provenance."""
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tempfile

for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '4'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import component_core as core
import component_run as run
import component_evaluate as ev


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, ensure_ascii=False), encoding='utf-8')


def write_npz(path, **arrays):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as f:
        np.savez_compressed(f, **arrays)


def seal(path, stage, key, seed, inputs, files, extra):
    path = Path(path)
    value = {'schema_version': 1, 'status': 'complete', 'stage': stage, 'key': key,
             'seed': seed, 'inputs': inputs, 'files': {rel: run.sha(path / rel) for rel in files}, 'extra': extra}
    write_json(path / 'seal.json', value)
    return value, run.sha(path / 'seal.json')


class Adapter:
    def input_identity(self, ctx):
        return {'key': ctx['key'], 'fixture': True}


@contextlib.contextmanager
def fixture_context(root, source_root, corruption):
    source_root = Path(source_root)
    cm = core.load(source_root / 'bundle_v1/scannetpp_raw/common.py', '_fixture_common')
    native = core.load(source_root / 'bundle_v1/scannetpp_raw/evaluate.py', '_fixture_native')
    native._map_target = lambda dataset, raw: np.asarray(raw, dtype=np.int64)
    adapter = Adapter()
    ctxs, old_selects, natives, plan_entries, groups = {}, {}, {}, {}, {}
    old_plan_sha = 'c' * 64
    component_batch = root / 'component_batch.py'; component_batch.write_text('# fixture only\n', encoding='utf-8')
    plan_path = root / 'plan.json'; plan_path.write_text('{}', encoding='utf-8')
    target = np.array([0, 1, 2, 12, 13], dtype=np.int64)
    for dataset in ('sc200', 'scpp'):
        target_file = root / 'data' / dataset / 'val' / 'synthetic_scene' / ('segment200.npy' if dataset == 'sc200' else 'segment.npy')
        target_file.parent.mkdir(parents=True)
        np.save(target_file, target, allow_pickle=False)
    for key in run.KEYS:
        dataset = key.split('_')[0]; classes = 57 if dataset == 'sc200' else 30
        data_root = root / 'data' / dataset
        entry = {'dataset': dataset, 'num_classes': classes, 'num_base': 12, 'data_root': str(data_root),
                 'query_scenes': ['synthetic_scene'], 'query_geometry': {'synthetic_scene': {}}}
        ctx = {'key': key, 'entry': entry, 'manifest_sha256': 'a' * 64}
        identity = adapter.input_identity(ctx); ctxs[key] = ctx
        state = hashlib.sha256(key.encode()).hexdigest()
        old_queries = {str(s): hashlib.sha256((key + str(s) + 'old').encode()).hexdigest() for s in run.SEEDS}
        oldsel = root / 'old_select' / key
        oldsel.mkdir(parents=True)
        write_json(oldsel / 'selection.json', {'fixture': True})
        write_npz(oldsel / 'models.npz', B=np.zeros((256, classes), dtype=np.float64))
        oldsel_seal, oldsel_sha = seal(oldsel, 'select', key, run.SEEDS[0], identity,
                                      ['selection.json', 'models.npz'], {})
        old_selects[key] = oldsel
        selected = root / 'selection' / key
        files = []
        for mode in run.FIT_VARIANTS:
            write_json(selected / mode / 'selection.json', {'fixture': mode})
            write_npz(selected / mode / 'models.npz', B=np.zeros((256, classes), dtype=np.float64))
            files += [mode + '/selection.json', mode + '/models.npz']
        _, selected_sha = seal(selected, 'select', key, run.SEEDS[0], identity, files,
                               {'plan_sha256': old_plan_sha, 'query_gt_loaded': False, 'model_state_sha256': state})
        old_cm = np.zeros((2, 3, classes, classes), dtype=np.int64)
        predictions = {}
        for si, seed in enumerate(run.SEEDS):
            source = np.array([0, 1, 2, 12, 13] if si == 0 else [1, 1, 2, 12, 13], dtype=np.int16)
            raw = np.array([0, 1, 1, 12, 13], dtype=np.int16)
            pred = np.stack((source, source, raw))
            predictions[seed] = pred
            for branch in range(3):
                old_cm[si, branch] = native.confusion(target, pred[branch], classes)
        if corruption == 'native_confusion' and key == run.KEYS[0]:
            old_cm[0, 2, 0, 0] += 1
        native_dir = root / 'native' / key; native_dir.mkdir(parents=True)
        label_file = data_root / 'val' / 'synthetic_scene' / ('segment200.npy' if dataset == 'sc200' else 'segment.npy')
        gt_record = {'synthetic_scene': {'path': str(label_file.resolve()), 'sha256': run.sha(label_file),
                                         'raw_points': len(target), 'evaluated_points': len(target)}}
        write_json(native_dir / 'gt_identity.json', gt_record)
        write_json(native_dir / 'input_identity.json', {'identity': identity, 'prediction_seals': [old_queries[str(s)] for s in run.SEEDS],
                   'query_scenes': entry['query_scenes'], 'query_geometry': entry['query_geometry']})
        write_npz(native_dir / 'confusion.npz', confusion=old_cm, seeds=np.asarray(run.SEEDS, dtype=np.int64),
                  branches=np.asarray(native.BRANCHES))
        native_seal, native_sha = seal(native_dir, 'evaluate', key, run.SEEDS[0], identity,
                                        ['gt_identity.json', 'input_identity.json', 'confusion.npz'],
                                        {'prediction_seals': [old_queries[str(s)] for s in run.SEEDS],
                                         'inference_seeds': list(run.SEEDS), 'metric_recomputation_match': True})
        natives[key] = native_dir
        plan_entries[key] = {'source_model_state_sha256': state, 'selection_seal_sha256': oldsel_sha,
                             'query_seal_sha256': old_queries, 'native_evaluation_seal_sha256': native_sha,
                             'native_evaluation_files_sha256': native_seal['files']}
        for seed in run.SEEDS:
            group = root / 'query' / (key + '_s%d' % seed)
            group.mkdir(parents=True)
            audit = {'query_gt_loaded': False, 'selection_seal_sha256': selected_sha,
                     'source_query_seal_sha256': old_queries[str(seed)], 'model_state_sha256': state,
                     'scenes': [{'scene': 'synthetic_scene', 'query_gt_loaded': False, 'one_frozen_forward': True,
                                 'full_source_pointwise_match': True, 'full_raw_pointwise_match': True,
                                 'invalid_nonfinite': 0, 'invalid_zero': 0}]}
            write_json(group / 'audit.json', audit); write_json(group / 'bootstrap.json', {'fixture': True})
            variant_hashes = {}
            for variant in core.VARIANTS:
                folder = group / variant
                pred = predictions[seed].copy()
                if variant == 'source':
                    pred[2] = pred[0]
                if corruption == 'bad_prediction' and (key, seed, variant) == (run.KEYS[-1], run.SEEDS[-1], core.VARIANTS[-1]):
                    pred = pred.astype(np.int32)
                write_npz(folder / 'predictions/synthetic_scene.npz', pred=pred,
                          point_id=np.arange(len(target), dtype=np.int64))
                _, digest = seal(folder, 'query', key, seed, identity, ['predictions/synthetic_scene.npz'],
                                 {'plan_sha256': old_plan_sha, 'variant': variant, 'query_gt_loaded': False,
                                  'selection_seal_sha256': selected_sha, 'query_group_audit_sha256': run.sha(group / 'audit.json'),
                                  'model_state_sha256': state})
                variant_hashes[variant] = digest
            write_json(group / 'seal.json', {'schema_version': 1, 'status': 'complete', 'stage': 'component_query',
                       'key': key, 'seed': seed, 'plan_sha256': old_plan_sha, 'query_gt_loaded': False,
                       'source_and_full_pointwise_verified': True, 'audit_sha256': run.sha(group / 'audit.json'),
                       'bootstrap_sha256': run.sha(group / 'bootstrap.json'), 'variant_seals': variant_hashes})
            groups[(key, seed)] = (run.sha(group / 'seal.json'), selected_sha)
    if corruption == 'gt_drift':
        path = root / 'data/sc200/val/synthetic_scene/segment200.npy'
        np.save(path, target + 1, allow_pickle=False)
    plan = {'source_manifest_sha256': 'a' * 64, 'source_code_sha256': {'fixture': 'b' * 64},
            'source_tools_sha256': {'fixture': 'b' * 64}, 'code_sha256': {'fixture': 'b' * 64}, 'entries': plan_entries}
    batch_path = root / 'query_batch_plan.json'
    items = [{'key': key, 'seed': seed, 'selection_sha256': groups[(key, seed)][1]}
             for seed in run.SEEDS for key in run.KEYS]
    write_json(batch_path, {'kind': 'component_query_batch', 'parent_plan': str(plan_path.resolve()),
               'parent_plan_sha256': old_plan_sha, 'batch_script_sha256': run.sha(component_batch),
               'gpu': 7, 'maximum_preexisting_mib': 1024, 'minimum_free_mib': 24000,
               'snapshot_count': 2, 'snapshot_interval_seconds': 3, 'automatic_evaluation': False,
               'query_gt_read': False, 'items': items})
    batch_sha = run.sha(batch_path)
    done_path = root / 'jobs/synthetic/done.json'
    results = [{'key': item['key'], 'seed': item['seed'], 'returncode': 0,
                'query_seal_sha256': groups[(item['key'], item['seed'])][0]} for item in items]
    write_json(done_path, {'status': 'complete', 'plan_sha256': batch_sha, 'total': 40, 'completed': 40,
                           'automatic_evaluation': False, 'results': results})
    old_values = (ev.HERE, run.HERE, run.get_plan, run.base_context, run.original_inputs,
                  run.native_evaluation_dir, core.load)
    try:
        ev.HERE = run.HERE = root
        run.get_plan = lambda path, digest: plan
        run.base_context = lambda key, seed, stage, out, full_verify=False: (ctxs[key], cm, adapter, None)
        run.original_inputs = lambda p, key, ctx, cm0, adapter0: (None, old_selects[key])
        run.native_evaluation_dir = lambda key: natives[key]
        core.load = lambda path, name: native if name == '_component_evaluator' else old_values[6](path, name)
        yield plan_path, old_plan_sha, batch_path, batch_sha, done_path, run.sha(done_path)
    finally:
        (ev.HERE, run.HERE, run.get_plan, run.base_context, run.original_inputs,
         run.native_evaluation_dir, core.load) = old_values


def run_tests(source_root):
    result = {}
    for kind in ('valid', 'bad_prediction', 'gt_drift', 'native_confusion'):
        with tempfile.TemporaryDirectory(prefix='component_eval_cpu_', dir=str(HERE)) as folder:
            root = Path(folder)
            with fixture_context(root, source_root, kind) as args:
                target_reads = []
                old_read = Path.read_bytes
                def tracked(path):
                    if path.name in ('segment.npy', 'segment200.npy'):
                        target_reads.append(str(path))
                        if kind == 'bad_prediction':
                            raise AssertionError('GT opened before malformed prediction was detected')
                    return old_read(path)
                Path.read_bytes = tracked
                try:
                    try:
                        ev.evaluate(*args)
                    except (ValueError, ev.core.need.__globals__.get('EvaluationError', ValueError)) as exc:
                        if kind == 'valid':
                            raise
                        text = str(exc)
                        expected = {'bad_prediction': 'invalid prediction array',
                                    'gt_drift': 'query GT bytes changed',
                                    'native_confusion': 'source/FULL confusion differs'}[kind]
                        core.need(expected in text, 'wrong synthetic failure: ' + text)
                        core.need(not (root / 'evaluation/all20/seal.json').exists(), 'failed test produced a final seal')
                        if kind == 'bad_prediction':
                            core.need(not target_reads, 'bad prediction reached GT')
                    else:
                        core.need(kind == 'valid', 'invalid fixture unexpectedly succeeded')
                        output = root / 'evaluation/all20'
                        final = json.loads((output / 'seal.json').read_text(encoding='utf-8'))
                        provenance = final['inputs']
                        core.need(len(provenance['query_groups']) == 40 and len(provenance['selections']) == 20
                                  and len(provenance['native_evaluation_checks']) == 20
                                  and provenance['all_prediction_arrays_preparsed_before_any_gt'] is True
                                  and provenance['preparsed_prediction_files'] == 240
                                  and run.sha(output / 'provenance.json') == final['files']['provenance.json'], 'provenance incomplete')
                finally:
                    Path.read_bytes = old_read
                result[kind] = {'passed': True, 'gt_read_attempts': len(target_reads)}
    return result


def main():
    import argparse
    p = argparse.ArgumentParser(); p.add_argument('--source-root', required=True)
    a = p.parse_args()
    print(json.dumps({'status': 'pass', 'tests': run_tests(a.source_root)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
