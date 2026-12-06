#!/usr/bin/env python3
"""Fixed RGB gate on 24 historically exposed development rooms; no fitting or GT."""
import time
_ENTRY = time.monotonic()
import hashlib
import json
from pathlib import Path
import sys
import threading
import traceback
from types import ModuleType

sys.dont_write_bytecode = True
import numpy as np

RGB_RUN_PATH = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_bilateral_gate_20261107/code_v1/run_scene.py')
CONFIRM_RUN_PATH = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_sparse_confirmation_20261107/code_scene_v1/run_scene.py')
RGB_RUN_SHA = 'deef31a61bc8095a622464d06231f7350c3d8065feaba4e7352f4bc1b5800699'
CONFIRM_RUN_SHA = '7c16ba467534068f220f8a6519fafee78077a721fe8c03fd5ff36791e79a7d21'
RGB_OP_SHA = 'f22af85a3b77b53b8e884c2a07d561d82fe1fa475878d620b9643dff046d0dd8'
REFERENCE_SHA = '517789a44b4019cdb45c75d5eaf648ef2eab7d3abea6bea06b00acc815f9468e'
PLAN_SHA = '3a1abca0cca11ed98ccf27d9c9aeb61b4bd7423a5c4d356f9e3086c79fb451f3'
CACHE_SHA = 'd11e1005fdc1243b9a9bfaba1f5a0c0e626786601b1de6f7089c86efcb946683'
OLD_PRED_SHA = '1ddbf0847d6b6671199a04665b6d624e93008d105080535f020959186d585f1a'
OLD_PROTOCOL_SHA = '7098460e25032e0d18956e24083d0a0d51cf09e8d5c7c3d9c80acbb45a16b92e'
SCENES = ('scene0086_00', 'scene0088_00', 'scene0095_00', 'scene0100_00',
          'scene0131_00', 'scene0139_00', 'scene0144_00', 'scene0146_00',
          'scene0149_00', 'scene0153_00', 'scene0164_00', 'scene0169_00',
          'scene0187_00', 'scene0193_00', 'scene0196_00', 'scene0203_00',
          'scene0207_00', 'scene0208_00', 'scene0217_00', 'scene0221_00',
          'scene0222_00', 'scene0231_00', 'scene0246_00', 'scene0249_00')
BRANCHES = ('source', 'ungated_l2_t10', 'rgb_gate_l2_t10')
OLD_BRANCHES = ('source', 'source__l2_t1', 'source__l2_t10')
INNER, OUTER, CLASSES = 600, 630, 57
MUTABLE = {'summary.json', 'run.json', 'progress.json', 'prediction_seal.json'}


def need(condition, message):
    if not bool(condition):
        raise ValueError(message)


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def load_module(path, expected, name):
    raw = Path(path).read_bytes()
    need(hashlib.sha256(raw).hexdigest() == expected, 'reference SHA before load: ' + str(path))
    module = ModuleType(name)
    module.__file__ = str(path)
    exec(compile(raw, str(path), 'exec'), module.__dict__)
    need(sha(path) == expected, 'reference SHA after load: ' + str(path))
    return module


def validate_plan(path, expected, rgb, confirmation):
    need(expected == PLAN_SHA, 'fixed 24-scene plan SHA')
    plan = rgb.checked_json(path, expected)
    scenes = confirmation.validate_plan(plan)
    need(tuple(row['scene'] for row in scenes) == SCENES, 'fixed 24-scene inventory')
    need(sha(path) == expected, 'scene plan changed during validation')
    return plan


def verify_cache(root, expected, plan, confirmation, check):
    need(expected == CACHE_SHA, 'fixed 24-scene source cache SHA')
    return confirmation.verify_cache(root, expected, plan['scenes'], PLAN_SHA, OLD_PROTOCOL_SHA, check)


def verify_old_predictions(root, expected, plan, cache, rgb):
    need(expected == OLD_PRED_SHA, 'fixed 24-scene prediction seal SHA')
    seal = rgb.checked_json(rgb.safe_path(root, 'prediction_seal.json'), expected)
    inputs = seal['inputs']
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed'
         and tuple(seal.get('branches', ())) == OLD_BRANCHES
         and seal.get('query_labels_read') is False and seal.get('query_targets_read') is False
         and seal.get('query_gt_loaded') is False and seal.get('evaluation_performed') is False
         and seal.get('formal_eligible') is False and seal.get('fit_count') == 0
         and seal.get('source_seed') == 20261106 and inputs.get('scene_plan') == PLAN_SHA
         and inputs.get('cache') == CACHE_SHA and inputs.get('operators') == REFERENCE_SHA
         and inputs.get('protocol') == OLD_PROTOCOL_SHA and inputs.get('worker') == CONFIRM_RUN_SHA,
         'old 24-scene prediction identity')
    files, rows = seal['files'], seal['scene_predictions']
    need(isinstance(files, dict) and all(rgb.valid_sha(value) for value in files.values())
         and isinstance(rows, list) and tuple(row['scene'] for row in rows) == SCENES,
         'old 24-scene prediction inventory')
    for row, item, record in zip(rows, plan['scenes'], cache['scenes']):
        name = 'predictions_' + item['scene'] + '.npz'
        need(row['scene'] == record['scene'] and row['path'] == name
             and type(row['n_points']) is int and row['n_points'] == record['points']
             and rgb.valid_sha(row['sha256']) and files.get(name) == row['sha256'], 'old scene prediction binding')
    return seal


def check_old_prediction(old, scene, ids):
    n = len(ids)
    need(old['scene'].shape == () and old['scene'].dtype.kind == 'U' and str(old['scene']) == scene
         and old['point_id'].dtype == np.int64 and old['point_id'].shape == (n,)
         and np.array_equal(old['point_id'], ids) and old['pred'].dtype == np.uint8
         and old['pred'].shape == (len(OLD_BRANCHES), n) and (old['pred'] < CLASSES).all()
         and old['branches'].dtype.kind == 'U' and old['branches'].shape == (len(OLD_BRANCHES),)
         and tuple(old['branches']) == OLD_BRANCHES, 'old 24-scene prediction schema')


def predict_scene(scene, query, old, graph, color, op, reference, rgb):
    """Use the same v1 math but compare the real old three-branch schema."""
    n = len(query['point_id'])
    rgb.check_query(query, n)
    check_old_prediction(old, scene, query['point_id'])
    inv, count = op.inverse_counts(graph['inverse'], graph['node_count'], n)
    isolated = graph['isolated_mask']
    q = query['prob'].astype(np.float64)
    source = q.argmax(1).astype(np.uint8)
    need(np.array_equal(source, old['pred'][0]), 'source differs from sealed old index 0')
    timing = {}
    tick = time.perf_counter()
    gated, node_rgb, stats = op.gated_graph(graph, color)
    timing['gating_seconds'] = time.perf_counter() - tick
    tick = time.perf_counter()
    node = reference.pool_probability(q, inv, count)
    timing['pool_seconds'] = time.perf_counter() - tick
    tick = time.perf_counter()
    ungated = reference.propagate(node, graph, 2., 10)
    timing['ungated_propagate_seconds'] = time.perf_counter() - tick
    tick = time.perf_counter()
    ungated_prob = reference.lift_probability(q, inv, ungated['message'], 2., isolated)
    timing['ungated_lift_seconds'] = time.perf_counter() - tick
    rgb.check_lift(ungated_prob, q, isolated[inv])
    pred_ungated = ungated_prob.argmax(1).astype(np.uint8)
    need(np.array_equal(pred_ungated, old['pred'][2]), 'ungated differs from sealed old index 2')
    tick = time.perf_counter()
    gated_result = op.propagate(node, gated)
    timing['gated_propagate_seconds'] = time.perf_counter() - tick
    tick = time.perf_counter()
    gated_prob = op.lift_probability(q, inv, gated_result['message'], gated['isolated_mask'])
    timing['gated_lift_seconds'] = time.perf_counter() - tick
    rgb.check_lift(gated_prob, q, gated['isolated_mask'][inv])
    pred_gated = gated_prob.argmax(1).astype(np.uint8)
    sample = dict(point_id=query['point_id'][:16].copy(), source_prob=query['prob'][:16].copy(),
                  ungated_prob=ungated_prob[:16].copy(), gated_prob=gated_prob[:16].copy(),
                  ungated_message=ungated['message'][inv[:16]].copy(),
                  gated_message=gated_result['message'][inv[:16]].copy(), inverse=inv[:16].copy(),
                  ungated_isolated=isolated[inv[:16]].copy(), gated_isolated=gated['isolated_mask'][inv[:16]].copy(),
                  node_rgb=node_rgb[inv[:16]].copy())
    transitions = np.bincount(source.astype(np.int64) * CLASSES + pred_gated, minlength=CLASSES ** 2)
    checks = dict(graph=stats, source_matches_old_index_0=True, ungated_matches_old_index_2=True,
                  old_branch_schema=list(OLD_BRANCHES),
                  source_to_gated_prediction_matrix=transitions.reshape(CLASSES, CLASSES).tolist(),
                  query_labels_read=False, query_targets_read=False,
                  old_trace=ungated['trace'], gated_trace=gated_result['trace'])
    return np.stack((source, pred_ungated, pred_gated)), sample, checks, timing


def scene_loop(out, plan, cache, old_seal, args, rgb, confirmation, op, reference, check):
    records, costs = [], []
    for index, (item, record, oldrow) in enumerate(zip(plan['scenes'], cache['scenes'], old_seal['scene_predictions'])):
        check()
        scene, n = item['scene'], record['points']
        tick = time.perf_counter()
        confirmation.verify_commit(args.source_cache_dir, item, record, cache['files'])
        query_path = rgb.safe_path(args.source_cache_dir, 'scenes/' + scene + '/query.npz')
        need(sha(query_path) == record['query_sha256'], 'query SHA before loading')
        query = confirmation.load_query(query_path, n)
        need(sha(query_path) == record['query_sha256'], 'query SHA after loading')
        old_path = rgb.safe_path(args.graph_prediction_dir, oldrow['path'])
        old = rgb.checked_npz(old_path, oldrow['sha256'], ('scene', 'point_id', 'pred', 'branches'), exact=True)
        read_seconds = time.perf_counter() - tick
        tick = time.perf_counter()
        color_info = item['geometry']['color']
        color_path = Path(color_info['path'])
        need(sha(color_path) == color_info['sha256'], 'color SHA before loading')
        color = np.load(color_path, allow_pickle=False)
        need(sha(color_path) == color_info['sha256'] and color.shape == (n, 3), 'color SHA/point axis')
        color_read_seconds = time.perf_counter() - tick
        check()
        tick = time.perf_counter()
        pooled = reference.pool_geometry(query['coord'], query['feat'])
        geometry_pool_seconds = time.perf_counter() - tick
        tick = time.perf_counter()
        graph = reference.build_graph(pooled)
        graph_build_seconds = time.perf_counter() - tick
        graph_info = confirmation.graph_gate(graph, n)
        graph_fingerprint = confirmation.fingerprint(graph)
        check()
        pred, sample, checks, timing = predict_scene(scene, query, old, graph, color, op, reference, rgb)
        need(confirmation.fingerprint(graph) == graph_fingerprint, 'reconstructed graph mutated')
        need(sha(query_path) == record['query_sha256'] and sha(old_path) == oldrow['sha256']
             and sha(color_path) == color_info['sha256'], 'scene input changed during prediction')
        confirmation.verify_commit(args.source_cache_dir, item, record, cache['files'])
        checks.update(reconstructed_graph=graph_info, reconstructed_graph_fingerprint=graph_fingerprint,
                      graph_saved=False, raw_geometry_read=True, historical_validation_exposure=True)
        tick = time.perf_counter()
        name = 'predictions_' + scene + '.npz'
        rgb.write_npz(out / name, scene=np.asarray(scene), point_id=query['point_id'].copy(), pred=pred,
                      branches=np.asarray(BRANCHES))
        rgb.write_npz(out / ('sample_' + scene + '.npz'), **sample)
        rgb.write_json(out / ('checks_' + scene + '.json'), checks)
        timing.update(scene=scene, read_seconds=read_seconds, color_read_seconds=color_read_seconds,
                      geometry_pool_seconds=geometry_pool_seconds, graph_build_seconds=graph_build_seconds,
                      save_seconds=time.perf_counter() - tick)
        costs.append(timing)
        records.append(dict(scene=scene, n_points=n, path=name, sha256=sha(out / name)))
        rgb.write_json(out / 'progress.json', dict(status='running', phase='scene_predictions', index=index + 1,
                                                  scene_count=index + 1, total=len(SCENES)), replace=True)
        del query, old, color, pooled, graph, pred, sample
        check()
    return records, costs


def verify_output(out, rgb):
    out = Path(out)
    with (out / 'prediction_seal.json').open(encoding='utf-8') as stream:
        seal = json.load(stream)
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed'
         and tuple(seal.get('branches', ())) == BRANCHES and seal.get('query_labels_read') is False,
         'output seal metadata')
    files, rows = seal['files'], seal['scene_predictions']
    need(set(files).isdisjoint(MUTABLE) and tuple(row['scene'] for row in rows) == SCENES
         and {p.name for p in out.iterdir() if p.name not in MUTABLE} == set(files), 'output seal inventory')
    for name, digest in files.items():
        need(rgb.valid_sha(digest) and sha(rgb.safe_path(out, name)) == digest, 'output file changed: ' + name)
    for row in rows:
        need(row['path'] == 'predictions_' + row['scene'] + '.npz' and type(row['n_points']) is int
             and row['n_points'] > 0 and files[row['path']] == row['sha256'], 'output scene binding')
    return seal


def run(args, out, check, rgb, confirmation):
    inputs = dict(scene_plan=args.scene_plan_sha256, source_cache=args.source_cache_seal_sha256,
                  graph_predictions=args.graph_prediction_seal_sha256, operators=args.operators_sha256,
                  reference_operators=args.reference_operators_sha256, protocol=args.protocol_sha256,
                  worker=args.worker_sha256, rgb_reference_worker=RGB_RUN_SHA,
                  confirmation_reference_worker=CONFIRM_RUN_SHA)
    paths = dict(scene_plan=Path(args.scene_plan), operators=Path(args.operators),
                 reference_operators=Path(args.reference_operators), protocol=Path(args.protocol),
                 worker=Path(__file__), rgb_reference_worker=RGB_RUN_PATH,
                 confirmation_reference_worker=CONFIRM_RUN_PATH)
    need(all(rgb.valid_sha(v) for v in inputs.values()) and inputs['operators'] == RGB_OP_SHA
         and inputs['reference_operators'] == REFERENCE_SHA, 'fixed operator/input SHA')
    need(all(sha(path) == inputs[name] for name, path in paths.items()), 'code/plan/protocol SHA before reading')
    plan = validate_plan(paths['scene_plan'], inputs['scene_plan'], rgb, confirmation)
    need(not Path(out).resolve().is_relative_to(Path(plan['data_root']).resolve()), 'output inside data root')
    cache = verify_cache(args.source_cache_dir, inputs['source_cache'], plan, confirmation, check)
    old_seal = verify_old_predictions(args.graph_prediction_dir, inputs['graph_predictions'], plan, cache, rgb)
    op = rgb.load_module(paths['operators'], RGB_OP_SHA, '_rgb_expand_fixed_operator')
    reference = rgb.load_module(paths['reference_operators'], REFERENCE_SHA, '_rgb_expand_old_operator')
    need((op.SIGMA, op.LAMBDA, op.STEPS) == (.1, 2., 10)
         and (reference.VOXEL, reference.RADIUS, reference.K, reference.CLASSES) == (.05, .3, 6, CLASSES),
         'fixed graph/RGB parameters')
    rgb.write_json(out / 'input_identity.json', dict(inputs=inputs, stage='bilateral_rgb_gate_development_expand24',
                   historical_validation_exposure=True, blind_test=False, source_seed=20261106,
                   fit_count=0, query_labels_read=False, query_targets_read=False, source_forward_executed=False,
                   reference_worker_paths=dict(rgb=str(RGB_RUN_PATH), confirmation=str(CONFIRM_RUN_PATH))))
    records, costs = scene_loop(out, plan, cache, old_seal, args, rgb, confirmation, op, reference, check)
    need(len(records) == len(SCENES), 'incomplete scenes')
    need(all(sha(path) == inputs[name] for name, path in paths.items()), 'code/plan/protocol changed')
    need(sha(rgb.safe_path(args.source_cache_dir, 'cache_seal.json')) == inputs['source_cache']
         and sha(rgb.safe_path(args.graph_prediction_dir, 'prediction_seal.json')) == inputs['graph_predictions']
         and sha(confirmation.INDEX_PATH) == confirmation.INDEX_SHA, 'input seal/index changed')
    rgb.write_json(out / 'cost.json', dict(scenes=costs, cpu_threads=4, inner_seconds=INNER, outer_seconds=OUTER,
                   peak_rss_bytes=confirmation.peak_rss(), fit_count=0, source_forward_executed=False,
                   graph_rebuilt=True, prior_24_scene_source_extraction_seconds=329.798586,
                   prior_24_scene_source_cache_bytes=5567073000, prior_costs_in_current_end_to_end=False,
                   cost_scope='existing source cache plus graph reconstruction and RGB prediction; no source extraction'))
    check()
    names = sorted(p.name for p in out.iterdir() if p.name not in MUTABLE)
    seal = dict(schema_version=1, status='sealed', branches=list(BRANCHES), inputs=inputs,
                files={name: sha(out / name) for name in names}, scene_predictions=records,
                query_labels_read=False, query_targets_read=False, query_gt_loaded=False, evaluation_performed=False,
                historical_validation_exposure=True, blind_test=False, formal_eligible=False, fit_count=0,
                source_seed=20261106)
    rgb.write_json(out / 'prediction_seal.json', seal)
    verify_output(out, rgb)
    check()
    return dict(fit_count=0, scene_count=len(records), prediction_seal_sha256=sha(out / 'prediction_seal.json'))


def main(argv=None):
    started = _ENTRY if argv is None else time.monotonic()
    rgb = load_module(RGB_RUN_PATH, RGB_RUN_SHA, '_rgb_expand_reference_worker')
    confirmation = load_module(CONFIRM_RUN_PATH, CONFIRM_RUN_SHA, '_rgb_expand_confirmation_worker')
    args = rgb.parser().parse_args(argv)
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
        with rgb.cpu_four():
            result = run(args, out, check, rgb, confirmation)
        check()
    except BaseException as problem:
        error = TimeoutError('fixed 600-second prediction budget exceeded') if expired.is_set() else problem
        error.__traceback__ = problem.__traceback__
    finally:
        timer.cancel()
    summary = dict(result, status='completed' if error is None else 'timeout' if isinstance(error, TimeoutError) else 'failed',
                   completed=error is None, fit_count=result.get('fit_count', 0), scene_count=result.get('scene_count', 0),
                   query_labels_read=False, query_targets_read=False, query_gt_loaded=False, evaluation_performed=False,
                   historical_validation_exposure=True, blind_test=False, elapsed_seconds=time.monotonic() - started)
    if error is not None:
        summary['error'] = dict(type=type(error).__name__, message=str(error),
                                traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__)))
    rgb.write_json(out / 'summary.json', summary)
    return 0 if error is None else 2 if isinstance(error, TimeoutError) else 1


if __name__ == '__main__':
    raise SystemExit(main())
