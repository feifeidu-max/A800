#!/usr/bin/env python3
"""CPU-only RGB gate on sealed source probabilities and an existing sealed graph."""
import time
_ENTRY = time.monotonic()
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import sys
import threading
import traceback
from types import ModuleType

sys.dont_write_bytecode = True
import numpy as np

SCENES = ('scene0011_00', 'scene0015_00', 'scene0019_00', 'scene0025_00',
          'scene0030_00', 'scene0046_00', 'scene0050_00', 'scene0063_00',
          'scene0064_00', 'scene0077_00', 'scene0081_00', 'scene0084_00')
BRANCHES = ('source', 'ungated_l2_t10', 'rgb_gate_l2_t10')
OLD_BRANCHES = tuple(u + '__' + s for u in ('source', 'CE42_half', 'CE43_half')
                     for s in ('no_graph', 'l1_t1', 'l1_t10', 'l2_t1', 'l2_t10'))
PLAN_SHA = 'fd0b80e0294b3fc569cdf8030a0ef3669137d16b78c4f66c17497a66c204966a'
CACHE_SHA = '2df10a8368aae48b4d4774b2501e2178b02a5cd0401a156bd13e800f506a3038'
GRAPH_SHA = '779f59e43478611b05384d73fe166ff5d27795c0c42c9260c1cd15fcd9b7c769'
REFERENCE_SHA = '517789a44b4019cdb45c75d5eaf648ef2eab7d3abea6bea06b00acc815f9468e'
OLD_PROTOCOL_SHA = '18fbe01cea5c8f1d0facb524e91279720fa5efb61304c9dfcc577b54d47f70a8'
EXTRACTOR_SHA = '1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360'
CONFIG_SHA = '4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2'
CHECKPOINT_SHA = '9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65'
REGISTRATION_SHA = 'b5aee2c665bac6247f84bf2964a461523a92ce99fb73c5577bd309cbfa903945'
MODEL_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
BANK_MANIFEST_SHA = 'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42'
CLASSES, INNER, OUTER = 57, 600, 630
MUTABLE = {'summary.json', 'run.json', 'progress.json', 'prediction_seal.json'}
THREAD_ENV = ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS')


def need(condition, message):
    if not bool(condition):
        raise ValueError(message)


def valid_sha(value):
    return isinstance(value, str) and re.fullmatch(r'[0-9a-f]{64}', value) is not None


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':'), allow_nan=False).encode('utf-8')).hexdigest()


def safe_path(root, name):
    need(isinstance(name, str) and name and '\\' not in name and ':' not in name, 'unsafe sealed path')
    parts = PurePosixPath(name)
    need(not parts.is_absolute() and '..' not in parts.parts and str(parts) == name, 'unsafe sealed path')
    path = Path(root)
    need(not path.is_symlink(), 'sealed root symlink')
    for part in parts.parts:
        path = path / part
        need(not path.is_symlink(), 'sealed path symlink')
    need(path.is_file(), 'missing sealed file: ' + name)
    return path


def checked_json(path, expected):
    need(valid_sha(expected) and sha(path) == expected, 'JSON SHA before reading: ' + str(path))
    with Path(path).open(encoding='utf-8') as stream:
        result = json.load(stream)
    need(sha(path) == expected, 'JSON SHA after reading: ' + str(path))
    return result


def checked_npz(path, expected, keys, exact=False):
    need(valid_sha(expected) and sha(path) == expected, 'NPZ SHA before reading: ' + str(path))
    with np.load(path, allow_pickle=False) as data:
        need((set(data.files) == set(keys)) if exact else set(keys) <= set(data.files), 'NPZ fields')
        result = {key: data[key] for key in keys}
    need(sha(path) == expected, 'NPZ SHA after reading: ' + str(path))
    return result


def write_json(path, value, replace=False):
    path = Path(path)
    target = path.with_name(path.name + '.tmp') if replace else path
    with target.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')
        stream.flush()
        os.fsync(stream.fileno())
    if replace:
        os.replace(target, path)


def write_npz(path, **arrays):
    need(all(isinstance(v, np.ndarray) and v.dtype.kind != 'O' for v in arrays.values()), 'NPZ arrays only')
    with Path(path).open('xb') as stream:
        np.savez(stream, **arrays)
        stream.flush()
        os.fsync(stream.fileno())


def load_module(path, expected, name):
    raw = Path(path).read_bytes()
    need(valid_sha(expected) and hashlib.sha256(raw).hexdigest() == expected, 'operator SHA before import')
    module = ModuleType(name)
    module.__file__ = str(path)
    exec(compile(raw, str(path), 'exec'), module.__dict__)
    need(sha(path) == expected, 'operator SHA after import')
    return module


def validate_plan(path, expected):
    need(expected == PLAN_SHA, 'fixed scene plan SHA')
    plan = checked_json(path, expected)
    need(plan.get('schema_version') == 1 and plan.get('partition') == 'validation_development'
         and plan.get('split') == 'val' and plan.get('source_seed') == 20261106
         and plan.get('num_classes') == CLASSES and plan.get('num_base') == 12
         and plan.get('bank_manifest_sha256') == BANK_MANIFEST_SHA
         and plan.get('excluded_support_room_count') == 191, 'scene plan identity')
    need(plan.get('labels_read') is False and plan.get('selection_used_labels') is False
         and plan.get('selection_used_predictions') is False, 'scene selection must be label-free')
    rows = plan.get('scenes')
    need(isinstance(rows, list) and tuple(row['scene'] for row in rows) == SCENES, 'scene plan inventory')
    need(all(row['physical_room'] == row['scene'][:9] and row['physical_room'] not in plan['excluded_locked_rooms']
             for row in rows), 'scene room identity')
    for row in rows:
        color = row['geometry']['color']
        need(valid_sha(color['sha256']) and Path(color['path']) == Path(plan['data_root']) / 'val' / row['scene'] / 'color.npy'
             and valid_sha(row['geometry']['coord']['sha256']), 'scene color/coordinate identity')
    return plan


def verify_cache(root, expected, plan):
    need(expected == CACHE_SHA, 'fixed source cache SHA')
    seal = checked_json(safe_path(root, 'cache_seal.json'), expected)
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed'
         and seal.get('cache_kind') == 'source_val_development' and seal.get('scene_count') == len(SCENES)
         and tuple(seal.get('scene_list', ())) == SCENES and seal.get('labels_read') is False
         and seal.get('query_gt_loaded') is False, 'source cache inventory')
    ident = seal['input_identity']
    expected_ident = dict(plan_sha256=PLAN_SHA, protocol_sha256=OLD_PROTOCOL_SHA,
                          extractor_sha256=EXTRACTOR_SHA, config_sha256=CONFIG_SHA,
                          checkpoint_sha256=CHECKPOINT_SHA, registration_sha256=REGISTRATION_SHA,
                          model_state_sha256=MODEL_SHA, source_seed=20261106, split='val')
    need(all(ident.get(k) == v for k, v in expected_ident.items())
         and seal.get('input_identity_sha256') == json_sha(ident)
         and seal.get('model_state_before') == seal.get('model_state_after') == MODEL_SHA, 'source cache identity')
    records, files = seal['scenes'], seal['files']
    need(tuple(r['scene'] for r in records) == SCENES, 'source cache scene order')
    expected_files = {'runtime.json'} | {'scenes/' + scene + '/' + name for scene in SCENES
                                         for name in ('query.npz', 'commit.json')}
    need(set(files) == expected_files and all(valid_sha(v) for v in files.values()), 'source cache file inventory')
    checked_json(safe_path(root, 'runtime.json'), files['runtime.json'])
    for row, record in zip(plan['scenes'], records):
        scene, n = row['scene'], record['points']
        prefix = 'scenes/' + scene + '/'
        need(type(n) is int and n > 0 and files[prefix + 'query.npz'] == record['query_sha256']
             and files[prefix + 'commit.json'] == record['commit_sha256'], 'source scene binding')
    return seal


def verify_commit(root, item, record):
    scene, n = item['scene'], record['points']
    name = 'scenes/' + scene + '/commit.json'
    commit = checked_json(safe_path(root, name), record['commit_sha256'])
    checks = commit['extractor_checks']
    need(commit.get('status') == 'committed' and commit.get('scene') == scene
         and commit.get('physical_room') == scene[:9] and commit.get('split') == 'val'
         and commit.get('query_sha256') == record['query_sha256'] and commit.get('points') == n
         and commit.get('source_seed') == 20261106
         and commit.get('seed') == int(json_sha([20261106, 'val', scene])[:8], 16)
         and commit.get('model_state_sha256') == MODEL_SHA and commit.get('labels_read') is False
         and commit.get('query_gt_loaded') is False and commit.get('coord_bitwise_equal') is True
         and checks.get('same_forward') is True and checks.get('query_gt_loaded') is False
         and checks.get('point_id_is_raw_row') is True and checks.get('amp') is False
         and checks.get('scene_seed') == commit['seed'] and checks.get('raw_points') == n
         and checks.get('min_point_visits', 0) >= 1, 'source commit identity')
    need(commit['geometry_sha256_before']['coord'] == commit['geometry_sha256_after']['coord']
         == item['geometry']['coord']['sha256'], 'source coordinate plan mismatch')


def verify_graph_seal(root, expected, plan, cache):
    need(expected == GRAPH_SHA, 'fixed graph prediction seal SHA')
    seal = checked_json(safe_path(root, 'prediction_seal.json'), expected)
    inputs = seal['inputs']
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed'
         and tuple(seal['branches']) == OLD_BRANCHES and seal.get('query_labels_read') is False
         and seal.get('query_targets_read') is False and seal.get('evaluation_performed') is False
         and inputs.get('scene_plan') == PLAN_SHA and inputs.get('cache') == CACHE_SHA
         and inputs.get('operators') == REFERENCE_SHA, 'graph prediction identity')
    rows, files = seal['scene_predictions'], seal['files']
    need(tuple(r['scene'] for r in rows) == SCENES and isinstance(files, dict)
         and all(valid_sha(v) for v in files.values()), 'graph prediction inventory')
    for row, item, record in zip(rows, plan['scenes'], cache['scenes']):
        scene = item['scene']
        name, graph = 'predictions_' + scene + '.npz', 'graph_' + scene + '.npz'
        need(row['path'] == name and row['n_points'] == record['points']
             and row['sha256'] == files.get(name) and valid_sha(files.get(graph)), 'graph scene binding')
    return seal


def check_query(query, n):
    ids, prob = query['point_id'], query['prob']
    need(ids.dtype == np.int64 and ids.shape == (n,) and np.array_equal(ids, np.arange(n, dtype=np.int64)),
         'source raw point order')
    need(prob.dtype == np.float32 and prob.shape == (n, CLASSES) and np.isfinite(prob).all()
         and (prob >= 0).all() and (prob <= 1).all()
         and np.allclose(prob.sum(1, dtype=np.float64), 1., atol=1e-5, rtol=0), 'source probability schema')


def check_baseline(old, scene, ids):
    n = len(ids)
    need(old['scene'].shape == () and old['scene'].dtype.kind == 'U' and str(old['scene']) == scene
         and old['point_id'].dtype == np.int64 and np.array_equal(old['point_id'], ids)
         and old['pred'].dtype == np.uint8 and old['pred'].shape == (len(OLD_BRANCHES), n)
         and (old['pred'] < CLASSES).all() and old['branches'].dtype.kind == 'U'
         and tuple(old['branches']) == OLD_BRANCHES, 'old prediction metadata')


def check_lift(value, q, isolated):
    need(value.shape == q.shape and np.isfinite(value).all() and (value >= 0).all()
         and (value <= 1).all() and (value[q == 0] == 0).all(), 'lift probability/zero support')
    need(np.allclose(value[~isolated].sum(1, dtype=np.float64), 1, atol=1e-12, rtol=0)
         and np.array_equal(value[isolated], q[isolated]), 'lift normalization/isolated anchor')


def predict_scene(scene, query, old, graph, color, op, reference):
    n = len(query['point_id'])
    check_query(query, n)
    check_baseline(old, scene, query['point_id'])
    inv, count = op.inverse_counts(graph['inverse'], graph['node_count'], n)
    original_isolated = graph['isolated_mask']
    times = {}
    tick = time.perf_counter()
    gated, node_rgb, stats = op.gated_graph(graph, color)
    times['gating_seconds'] = time.perf_counter() - tick
    q = query['prob'].astype(np.float64)
    source = q.argmax(1).astype(np.uint8)
    need(np.array_equal(source, old['pred'][0]), 'source prediction differs from sealed old index 0')
    tick = time.perf_counter()
    node = reference.pool_probability(q, inv, count)
    times['pool_seconds'] = time.perf_counter() - tick
    tick = time.perf_counter()
    ungated = reference.propagate(node, graph, 2., 10)
    times['ungated_propagate_seconds'] = time.perf_counter() - tick
    tick = time.perf_counter()
    ungated_prob = reference.lift_probability(q, inv, ungated['message'], 2., original_isolated)
    times['ungated_lift_seconds'] = time.perf_counter() - tick
    check_lift(ungated_prob, q, original_isolated[inv])
    pred_ungated = ungated_prob.argmax(1).astype(np.uint8)
    need(np.array_equal(pred_ungated, old['pred'][4]), 'ungated prediction differs from sealed old index 4')
    tick = time.perf_counter()
    gated_result = op.propagate(node, gated)
    times['gated_propagate_seconds'] = time.perf_counter() - tick
    tick = time.perf_counter()
    gated_prob = op.lift_probability(q, inv, gated_result['message'], gated['isolated_mask'])
    times['gated_lift_seconds'] = time.perf_counter() - tick
    check_lift(gated_prob, q, gated['isolated_mask'][inv])
    pred_gated = gated_prob.argmax(1).astype(np.uint8)
    sample = dict(point_id=query['point_id'][:16].copy(), source_prob=query['prob'][:16].copy(),
                  ungated_prob=ungated_prob[:16].copy(), gated_prob=gated_prob[:16].copy(),
                  ungated_message=ungated['message'][inv[:16]].copy(),
                  gated_message=gated_result['message'][inv[:16]].copy(), inverse=inv[:16].copy(),
                  ungated_isolated=original_isolated[inv[:16]].copy(),
                  gated_isolated=gated['isolated_mask'][inv[:16]].copy(), node_rgb=node_rgb[inv[:16]].copy())
    transitions = np.bincount(source.astype(np.int64) * CLASSES + pred_gated, minlength=CLASSES ** 2)
    checks = dict(graph=stats, source_matches_old_index_0=True, ungated_matches_old_index_4=True,
                  source_to_gated_prediction_matrix=transitions.reshape(CLASSES, CLASSES).tolist(),
                  query_labels_read=False, query_targets_read=False,
                  old_trace=ungated['trace'], gated_trace=gated_result['trace'])
    return np.stack((source, pred_ungated, pred_gated)), sample, checks, times


def scene_loop(out, plan, cache, graph_seal, cache_root, graph_root, op, reference, check):
    records, costs = [], []
    for index, (item, record, oldrow) in enumerate(zip(plan['scenes'], cache['scenes'], graph_seal['scene_predictions'])):
        check()
        scene = item['scene']
        tick = time.perf_counter()
        verify_commit(cache_root, item, record)
        query_name = 'scenes/' + scene + '/query.npz'
        query = checked_npz(safe_path(cache_root, query_name), record['query_sha256'], ('point_id', 'prob'))
        graph_name = 'graph_' + scene + '.npz'
        graph = checked_npz(safe_path(graph_root, graph_name), graph_seal['files'][graph_name],
                            ('inverse', 'node_count', 'csr_indptr', 'csr_indices', 'csr_weight', 'isolated_mask', 'sigma2'))
        old = checked_npz(safe_path(graph_root, oldrow['path']), oldrow['sha256'],
                          ('scene', 'point_id', 'pred', 'branches'), exact=True)
        color_info = item['geometry']['color']
        color_path = Path(color_info['path'])
        need(sha(color_path) == color_info['sha256'], 'color SHA before reading')
        color = np.load(color_path, allow_pickle=False)
        need(sha(color_path) == color_info['sha256'], 'color SHA after reading')
        need(color.shape == (record['points'], 3), 'color/raw point axis mismatch')
        read_seconds = time.perf_counter() - tick
        pred, sample, checks, timing = predict_scene(scene, query, old, graph, color, op, reference)
        need(sha(safe_path(cache_root, query_name)) == record['query_sha256']
             and sha(safe_path(graph_root, graph_name)) == graph_seal['files'][graph_name]
             and sha(safe_path(graph_root, oldrow['path'])) == oldrow['sha256']
             and sha(color_path) == color_info['sha256'], 'scene input changed during prediction')
        tick = time.perf_counter()
        name = 'predictions_' + scene + '.npz'
        write_npz(out / name, scene=np.asarray(scene), point_id=query['point_id'].copy(), pred=pred,
                  branches=np.asarray(BRANCHES))
        write_npz(out / ('sample_' + scene + '.npz'), **sample)
        write_json(out / ('checks_' + scene + '.json'), checks)
        timing.update(scene=scene, read_seconds=read_seconds, save_seconds=time.perf_counter() - tick)
        costs.append(timing)
        records.append(dict(scene=scene, n_points=record['points'], path=name, sha256=sha(out / name)))
        write_json(out / 'progress.json', dict(status='running', phase='scene_predictions', index=index + 1,
                                                scene_count=index + 1, total=len(SCENES)), replace=True)
        check()
    return records, costs


def verify_output(out):
    out = Path(out)
    with (out / 'prediction_seal.json').open(encoding='utf-8') as stream:
        seal = json.load(stream)
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed'
         and tuple(seal.get('branches', ())) == BRANCHES and seal.get('query_labels_read') is False,
         'output prediction seal metadata')
    files, rows = seal['files'], seal['scene_predictions']
    need(set(files).isdisjoint(MUTABLE) and tuple(r['scene'] for r in rows) == SCENES
         and {p.name for p in out.iterdir() if p.name not in MUTABLE} == set(files), 'output seal inventory')
    for name, digest in files.items():
        need(valid_sha(digest) and sha(safe_path(out, name)) == digest, 'output sealed file changed: ' + name)
    for row in rows:
        need(row['path'] == 'predictions_' + row['scene'] + '.npz'
             and type(row['n_points']) is int and row['n_points'] > 0
             and files[row['path']] == row['sha256'], 'output scene binding')
    return seal


@contextmanager
def cpu_four():
    from threadpoolctl import threadpool_limits
    original = {name: os.environ.get(name) for name in THREAD_ENV}
    try:
        for name in THREAD_ENV:
            os.environ[name] = '4'
        with threadpool_limits(limits=4):
            yield
    finally:
        for name, value in original.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value


def run(args, out, check):
    paths = dict(scene_plan=Path(args.scene_plan), operators=Path(args.operators),
                 reference_operators=Path(args.reference_operators), protocol=Path(args.protocol), worker=Path(__file__))
    inputs = dict(scene_plan=args.scene_plan_sha256, source_cache=args.source_cache_seal_sha256,
                  graph_predictions=args.graph_prediction_seal_sha256, operators=args.operators_sha256,
                  reference_operators=args.reference_operators_sha256, protocol=args.protocol_sha256,
                  worker=args.worker_sha256)
    need(all(valid_sha(v) for v in inputs.values()) and inputs['reference_operators'] == REFERENCE_SHA,
         'fixed/full input SHA')
    need(all(sha(path) == inputs[name] for name, path in paths.items()), 'code/plan/protocol SHA before reading')
    plan = validate_plan(paths['scene_plan'], inputs['scene_plan'])
    need(not Path(out).resolve().is_relative_to(Path(plan['data_root']).resolve()), 'output inside data root')
    cache = verify_cache(args.source_cache_dir, inputs['source_cache'], plan)
    graph_seal = verify_graph_seal(args.graph_prediction_dir, inputs['graph_predictions'], plan, cache)
    reference = load_module(paths['reference_operators'], REFERENCE_SHA, '_bilateral_reference')
    op = load_module(paths['operators'], inputs['operators'], '_bilateral_operator')
    need(op.SIGMA == .1 and op.LAMBDA == 2. and op.STEPS == 10, 'fixed RGB parameters')
    write_json(out / 'input_identity.json', dict(inputs=inputs, source_seed=20261106, fit_count=0,
               query_labels_read=False, query_targets_read=False, raw_color_read=True, source_forward_executed=False))
    check()
    rows, costs = scene_loop(out, plan, cache, graph_seal, args.source_cache_dir,
                             args.graph_prediction_dir, op, reference, check)
    need(len(rows) == len(SCENES), 'incomplete scenes')
    need(all(sha(path) == inputs[name] for name, path in paths.items()), 'code/plan/protocol changed')
    need(sha(safe_path(args.source_cache_dir, 'cache_seal.json')) == inputs['source_cache']
         and sha(safe_path(args.graph_prediction_dir, 'prediction_seal.json')) == inputs['graph_predictions'],
         'input seal changed')
    write_json(out / 'cost.json', dict(scenes=costs, cpu_threads=4, inner_seconds=INNER, outer_seconds=OUTER,
               fit_count=0, source_forward_executed=False, graph_rebuilt=False,
               prior_12_scene_graph_build_seconds=27.517354, prior_12_scene_source_extraction_seconds=146.363664,
               prior_costs_in_current_end_to_end=False,
               cost_scope='reused source cache and graph; no current cold-start end-to-end measurement'))
    names = sorted(p.name for p in out.iterdir() if p.name not in MUTABLE)
    check()
    seal = dict(schema_version=1, status='sealed', branches=list(BRANCHES), inputs=inputs,
                files={name: sha(out / name) for name in names}, scene_predictions=rows,
                query_labels_read=False, query_targets_read=False, evaluation_performed=False)
    write_json(out / 'prediction_seal.json', seal)
    verify_output(out)
    check()
    return dict(fit_count=0, scene_count=len(rows), prediction_seal_sha256=sha(out / 'prediction_seal.json'))


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('source-cache-dir', 'source-cache-seal-sha256', 'graph-prediction-dir',
                 'graph-prediction-seal-sha256', 'scene-plan', 'scene-plan-sha256', 'operators',
                 'operators-sha256', 'reference-operators', 'reference-operators-sha256', 'protocol',
                 'protocol-sha256', 'worker-sha256', 'out-dir'):
        ap.add_argument('--' + name, required=True)
    return ap


def main(argv=None):
    started = _ENTRY if argv is None else time.monotonic()
    args = parser().parse_args(argv)
    out = Path(args.out_dir).absolute()
    for root in (args.source_cache_dir, args.graph_prediction_dir):
        need(not out.resolve().is_relative_to(Path(root).resolve()), 'output inside input directory')
    need(not out.exists(), 'fresh output directory required')
    out.mkdir(parents=True, exist_ok=False)
    expired = threading.Event()
    def check():
        if expired.is_set() or time.monotonic() - started >= INNER:
            raise TimeoutError('fixed 600-second prediction budget exceeded')
    def expire():
        expired.set()
        import _thread
        _thread.interrupt_main()
    timer = threading.Timer(max(.001, INNER - (time.monotonic() - started)), expire)
    timer.daemon = True
    timer.start()
    result, error = {}, None
    try:
        check()
        with cpu_four():
            result = run(args, out, check)
        check()
    except BaseException as problem:
        error = TimeoutError('fixed 600-second prediction budget exceeded') if expired.is_set() else problem
        error.__traceback__ = problem.__traceback__
    finally:
        timer.cancel()
    summary = dict(result, status='completed' if error is None else 'timeout' if isinstance(error, TimeoutError) else 'failed',
                   completed=error is None, fit_count=result.get('fit_count', 0),
                   scene_count=result.get('scene_count', 0), query_labels_read=False, query_targets_read=False,
                   evaluation_performed=False, elapsed_seconds=time.monotonic() - started)
    if error is not None:
        summary['error'] = dict(type=type(error).__name__, message=str(error),
                                traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__)))
    write_json(out / 'summary.json', summary)
    return 0 if error is None else 2 if isinstance(error, TimeoutError) else 1


if __name__ == '__main__':
    raise SystemExit(main())
