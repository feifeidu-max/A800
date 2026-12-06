#!/usr/bin/env python3
"""Score both independently sealed E6 encoders after full pair and file verification."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys


QUERY_SHA = 'd78c7f6545a1e7cf0cd0edccd9f8eafe6262dc6962ae75fa350a256c314ba5ef'
ENGINE_SHA = '56a5181852dce8851f41f5d3b0519701bb8839a5742b692e3f12b4f4c2a4d2d9'
SCHEMA = 'hcis_fedfold_e6_paired_pure_evaluation_v1'
ENTRY = Path(__file__).resolve()


def load_engine():
    path = ENTRY.with_name('evaluate_phase1_matrix.py')
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != ENGINE_SHA:
        raise ValueError('unexpected original evaluation engine')
    spec = importlib.util.spec_from_file_location('hcis_e6_eval_engine', path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    exec(compile(data, str(path), 'exec'), mod.__dict__)
    return mod


def parse_case(engine, core, q, args, prepared, directory, seal_sha):
    doc, _, _, cases, scene_rows, _, manifest_sha = prepared
    raw = engine.read_bound(core, directory / 'prediction_seal.json', seal_sha, core.SEAL_LIMIT)
    seal = core.decode_seal(raw)
    role = seal.get('encoder_role')
    core.need(role in q.ROLES, 'unexpected E6 encoder role')
    scope, routes = cases[role]
    ds = core.DATASETS[scope.ds]
    branches = tuple(routes)
    wanted = dict(q.pairing_meta(doc, role, routes), schema=q.SCHEMA, status='sealed', scope=scope.name,
                  dataset_key=scope.ds, dataset=ds.name, model_family=scope.family, registration=scope.registration,
                  seed=core.SEED, shot=5, num_classes=ds.classes, total_points=ds.points,
                  prediction_bytes=len(branches) * ds.points, axes_sha256=ds.axes_sha256,
                  e6_summary_sha256=args.e6_summary_sha256, script_sha256=QUERY_SHA, frozen_matrix_sha256=q.MATRIX_SHA,
                  layout='uint8 C-order B x N', point_order='original raw NPY rows', backbone_only=True,
                  checkpoint_sha256=scope.checkpoint_sha, model_state_sha256=scope.state_sha, config_sha256=scope.config_sha,
                  registration_sha256=scope.support_sha, manifest_sha256=manifest_sha, geometry_paths_verified=ds.scene_count * 3,
                  geometry_inventory_sha256=q.M.DATASETS[scope.ds][-1], branches=list(branches),
                  inverse_rule='identity' if scope.ds == 'sc200' else 'official inverse on labels only')
    core.need(all(seal.get(k) == v for k, v in wanted.items()) and all(seal.get(k) is False for k in (
        'query_labels_read', 'evaluation_performed', 'features_or_scores_written')),
        'E6 prediction seal differs from its actual paired support, checkpoint, branches or axes')
    core.check_taxonomy(seal, ds)
    axis = core.checked_axes(ds, seal['rows'])
    core.need(axis == [(r['scene'], r['points']) for r in scene_rows], 'worker/scorer frozen axes differ')
    predictions = []
    for (scene, n), row, planned in zip(axis, seal['rows'], scene_rows):
        group = q.group_for(scene, scope.ds) if len(routes) > 1 else None
        chosen = [v.get(group, v['global']) for v in routes.values()]
        core.need(row.get('simulated_group') == group and row.get('selected_heads') == chosen
                  and core.is_sha(row.get('sha256')) and type(row.get('fragments')) is int
                  and 0 < row['fragments'] == row['backbone_forwards'] and row['min_point_visits'] > 0
                  and row['representatives'] == planned.get('representatives', n)
                  and (scope.ds == 'sc200' or core.is_sha(row.get('inverse_sha256_le_int64'))),
                  f'{scene}: prediction is not on the fixed E6 routing or raw axis')
        predictions.append(core.Prediction(scene, n, scene + '.bin', row['sha256'], len(branches) * n))
    run = core.Run(directory, 'prediction_seal.json', seal_sha, q.SCHEMA, scope.name, ds, scope.family, scope.registration,
                   scope.checkpoint_sha, scope.state_sha, branches, tuple(predictions))
    provenance = dict(q.pairing_meta(doc, role, routes), e6_summary_sha256=args.e6_summary_sha256,
                      comparison_scope='paired pure query, not causal attribution')
    return role, engine.Case(run, provenance, {})


def stage_predictions(core, case, folder):
    core.snapshot_predictions(case.run, folder)


def evaluate(engine, core, q, args):
    inputs = list(args.pred)
    digests = [v[1] for v in inputs]
    core.need(len(inputs) == len(set(digests)) == 2 and all(core.is_sha(d) for d in digests),
              'provide two separate prediction directories with independent seal SHA-256 digests')
    dirs, out, scratch, _ = engine.checked_locations(core, [v[0] for v in inputs], args.out, args.scratch_dir,
                                                      core.DATASETS, None)
    prepared = q.prepare(args)
    pairs = [parse_case(engine, core, q, args, prepared, path, digest) for path, digest in zip(dirs, digests)]
    cases = dict(pairs)
    core.need(set(cases) == set(q.ROLES), 'a complete dual-teacher and HOP3D pair is required')
    return engine.run_adapted(core, [cases[role] for role in q.ROLES], stage_predictions, out, scratch, SCHEMA,
                              {ENTRY.name: core.sha(ENTRY.read_bytes()), 'query_e6_paired_pure.py': QUERY_SHA,
                               'evaluate_phase1_matrix.py': ENGINE_SHA, 'evaluate_multihead_matrix.py': engine.CORE_SHA256})


def main(argv=None):
    if not (sys.flags.isolated and sys.dont_write_bytecode):
        raise SystemExit('Invoke with Python -I -B.')
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    engine = load_engine()
    core = engine.load_core()
    q = engine.load_pinned(ENTRY.with_name('query_e6_paired_pure.py'), QUERY_SHA, 'hcis_bound_e6_query')
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    q.args_inputs(parser)
    parser.add_argument('--pred', nargs=2, action='append', required=True, metavar=('DIR', 'SEAL_SHA256'))
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--scratch-dir', type=Path)
    args = parser.parse_args(argv)
    digest = evaluate(engine, core, q, args)
    print(json.dumps({'output': str(args.out), 'evaluation_seal_sha256': digest}))


if __name__ == '__main__':
    main()
