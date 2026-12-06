#!/usr/bin/env python3
"""Score the five sealed nested10 predictions together, or run a CPU-only sample."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys


ENTRY = Path(__file__).resolve()
QUERY_SHA = '972e5b613d85dc2a4ef5c22b90586ac4d191f3b7ec38913bd9c82990514c94dd'
ENGINE_SHA = '56a5181852dce8851f41f5d3b0519701bb8839a5742b692e3f12b4f4c2a4d2d9'
SCHEMA = 'hcis_fedfold_nested10_sc200_r1_evaluation_v1'


def load_engine():
    path = ENTRY.with_name('evaluate_phase1_matrix.py')
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != ENGINE_SHA:
        raise ValueError('unexpected original evaluation engine')
    spec = importlib.util.spec_from_file_location('hcis_nested10_eval_engine', path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    exec(compile(data, str(path), 'exec'), mod.__dict__)
    return mod


def parse_case(engine, core, q, directory, seal_sha, fit, frozen):
    scope, planned, _, manifest_sha, _ = frozen
    ds = core.DATASETS['sc200']
    doc = core.decode_seal(engine.read_bound(core, directory / 'prediction_seal.json', seal_sha, core.SEAL_LIMIT))
    expected = dict(schema=q.SCHEMA, status='sealed', scope=q.SCOPE, dataset=ds.name, dataset_key='sc200',
                    model_family='dualteacher', shot=5, registration=1, seed=core.SEED, num_classes=ds.classes,
                    branches=list(q.BRANCHES), fit=fit, layout='uint8 C-order B x N', point_order='original raw NPY rows',
                    axes_sha256=ds.axes_sha256, total_points=ds.points, prediction_bytes=len(q.BRANCHES) * ds.points,
                    script_sha256=QUERY_SHA, backbone_path_worker_sha256=q.E6_SHA, backbone_only=True,
                    checkpoint_sha256=q.C.CHECKPOINT_SHA, model_state_sha256=q.C.STATE_SHA, config_sha256=q.C.CONFIG_SHA,
                    manifest_sha256=manifest_sha, geometry_inventory_sha256=q.M.DATASETS['sc200'][-1],
                    geometry_paths_verified=ds.scene_count * 3, inverse_rule='identity', score_rule=q.Q.PURE)
    core.need(all(doc.get(k) == v for k, v in expected.items()) and all(doc.get(k) is False for k in (
        'query_labels_read', 'evaluation_performed', 'features_or_scores_written')), 'nested10 query seal does not match the pinned fit or raw axis')
    core.check_taxonomy(doc, ds)
    ordered = core.checked_axes(ds, doc['rows'])
    core.need(ordered == [(r['scene'], r['points']) for r in planned], 'query/scorer frozen axes differ')
    runtime = doc['runtime']
    rid = str(runtime['reservation_id'])
    core.need(rid in q.BOOKS and (runtime['gpu_index'], runtime['gpu_uuid']) == q.BOOKS[rid]
              and runtime['network_isolated'] is True and runtime['launch_pool_sha256'] == q.POOL_SHA
              and core.is_sha(runtime['launch_receipt_sha256']), 'prediction lacks the approved launch_pool identity')
    rows = []
    for (scene, points), record in zip(ordered, doc['rows']):
        core.need(core.is_sha(record.get('sha256')) and type(record.get('fragments')) is int
                  and 0 < record['fragments'] == record['backbone_forwards'] and record['min_point_visits'] > 0
                  and record['representatives'] == points, f'{scene}: wrong shared-forward/coverage receipt')
        rows.append(core.Prediction(scene, points, scene + '.bin', record['sha256'], len(q.BRANCHES) * points))
    run = core.Run(directory, 'prediction_seal.json', seal_sha, q.SCHEMA, scope.name, ds, scope.family, 1,
                   q.C.CHECKPOINT_SHA, q.C.STATE_SHA, q.BRANCHES, tuple(rows))
    return engine.Case(run, dict(nested10_fit=fit, ordered_shots=list(q.SHOTS),
                                 comparison_scope='one authorized 10-shot table, not distinct original K-shot registrations'), {})


def stage_predictions(core, case, destination):
    core.snapshot_predictions(case.run, destination)


def evaluate(engine, core, q, args):
    directory, seal_sha = args.pred
    dirs, out, scratch, _ = engine.checked_locations(core, [directory], args.out, args.scratch_dir, core.DATASETS, None)
    weights, fit, _ = q.load_fit(q.Q.work_path(args.fit_dir), q.Q.work_path(args.support_dir), args.fit_seal_sha256)
    del weights
    case = parse_case(engine, core, q, dirs[0], seal_sha, fit, q.frozen_scope(args))
    return engine.run_adapted(core, [case], stage_predictions, out, scratch, SCHEMA,
              {ENTRY.name: core.sha(ENTRY.read_bytes()), 'query_nested10_sc200_r1.py': QUERY_SHA,
               'evaluate_phase1_matrix.py': ENGINE_SHA, 'evaluate_multihead_matrix.py': engine.CORE_SHA256})


def sample(core, q):
    np = core.np
    feat = np.zeros((3, q.C.D), dtype=np.float32)
    feat[0, 0], feat[1, 1] = 1., 1.
    target = np.array([0, 12, 0])
    ws = {}
    for name in q.BRANCHES:
        w = np.zeros((q.C.D, q.C.K), dtype=np.float64)
        w[0, 0], w[1, 12] = 1., 1.
        ws[name] = w
    labels = q.Q.pure_labels(feat, ws, q.BRANCHES, block=2)
    assert labels.shape == (5, 3) and np.all(labels == target)
    curve = []
    for shot, name, branch in zip(q.SHOTS, q.BRANCHES, labels):
        cm = np.bincount(q.C.K * target + branch, minlength=q.C.K ** 2).reshape(q.C.K, q.C.K)
        curve.append(dict(shot=shot, branch=name, hm=core.summarize(cm)['hm']))
    return dict(status='synthetic_example_only', real_query_accessed=False, real_gt_read=False, curve=curve)


def main(argv=None):
    if not (sys.flags.isolated and sys.dont_write_bytecode):
        raise SystemExit('Invoke with Python -I -B.')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    engine = load_engine()
    core = engine.load_core()
    q = engine.load_pinned(ENTRY.with_name('query_nested10_sc200_r1.py'), QUERY_SHA, 'hcis_bound_nested10_query')
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_subparsers(dest='mode', required=True)
    modes.add_parser('sample', help='in-memory fabricated-label example; reads no dataset')
    score = modes.add_parser('score', help='score one complete, externally pinned prediction set')
    q.input_args(score)
    score.add_argument('--pred', nargs=2, required=True, metavar=('DIR', 'SEAL_SHA256'))
    score.add_argument('--out', type=Path, required=True)
    score.add_argument('--scratch-dir', type=Path)
    args = parser.parse_args(argv)
    if args.mode == 'sample':
        print(json.dumps(sample(core, q)))
    else:
        print(json.dumps(dict(output=str(args.out), evaluation_seal_sha256=evaluate(engine, core, q, args))))


if __name__ == '__main__':
    main()
