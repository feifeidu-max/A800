#!/usr/bin/env python3
"""Evaluate the two full ScanNet++ regis1 streaming arms with the locked CPU scorer."""

import sys

if __name__ == '__main__' and not (sys.flags.isolated and sys.dont_write_bytecode):
    raise SystemExit('Invoke with Python -I -B.')

import argparse
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import re
import stat
import tempfile
import zipfile
import zlib


ENTRY = Path(__file__).resolve()
CORE_NAME = 'evaluate_multihead_matrix.py'
CORE_SHA256 = '6d7e05d213819395c835bbcde90008a23ddf0381a28c94bfe044483bd9546096'
WORKER_SHA256 = '122aa6811efba4a35e6a7973078fa76f0c7cb3c8c9cbb7adaa110a8f346ba35c'
POOL_SHA256 = '557b5fbf1f313d5c9618dc6a56f71ab1ee1bd69f08d0de6278c11c88d154ba58'
LEGACY_CORE_SHA256 = '214cdfc8901fb2b663157457df252cca62ba59eb0d5b41ff42630654892aae75'
READOUT_SHA256 = 'c40c7138030a9299a718496b3702a9011db860f5cc57bc8772769cee4bb32648'
EXPERIMENT = 'e1_scpp_stream_k5_r1_20261106'
RUN_SCHEMA = EXPERIMENT + '_independent_arm_v1'
RUN_FILE = 'stream_run_seal.json'
EVALUATION = 'hcis_fedfold_scpp_stream_pair_evaluation'
ARMS = ('native_sgca', 'folded_stream')
STAGES = ('source', 'b0', 'a075')
WARM_SCENE = 'f9f95681fd'
GEOMETRY = ('coord', 'color', 'normal')
THRESHOLDS = dict(probability_max_abs=5e-4, flip_fraction=1e-4, flips_outside_2x_row_abs_bound=0)
CALIBRATION = dict(temperature=0.08377729126522108, alpha=0.4, beta=0.75)
LAYOUT = 'uint8 class indices in original NPY row order'
TIMING_BOUNDARY = ('scene preparation through original-axis labels; file hash, model setup, '
                   'warmup and artifact writing separate; host process RSS is cumulative')
D2H_BOUNDARY = 'selected query tensors; frozen state SHA transfer in setup/final check excluded'
GPU_UUIDS = {35: 'GPU-a9259000-9518-f407-b46e-d1331b8d7018',
             57: 'GPU-08c18383-d265-e4b2-8b59-0a3b4b7e836e',
             36: 'GPU-dba07b47-cd1f-ee6a-5831-9da05744791f'}
STREAM_ZERO = ('unvisited_rows', 'invalid_source_rows', 'nonfinite_score_rows', 'exact_zero_score_rows',
               'nonzero_score_within_cancellation_bound_rows', 'fp32_sum_overflow_risk_rows', 'invalid_mix_rows')
SCENE_RECIPE = ('scene', 'raw_points', 'representatives', 'fragments', 'backbone_forwards', 'fragment_visits',
                'largest_fragment', 'scene_seed', 'inverse_sha256', 'reconstruction_applied_points')


def isolated():
    if not (sys.flags.isolated and sys.dont_write_bytecode):
        raise ValueError('Invoke with Python -I -B.')


def load_core(path=None):
    isolated()
    path = ENTRY.with_name(CORE_NAME) if path is None else Path(path).absolute()
    if path.name != CORE_NAME or path.resolve(strict=True) != path:
        raise ValueError(f'Expected the canonical locked scorer file: {path}')
    st = path.lstat()
    if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1 or not 0 < st.st_size <= 256 * 1024:
        raise ValueError(f'Invalid locked scorer file: {path}')
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != CORE_SHA256:
        raise ValueError(f'Locked scorer SHA-256 mismatch: {path}')
    spec = importlib.util.spec_from_file_location('_hcis_locked_scpp_cpu_scorer', path)
    core = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = core
    exec(compile(payload, str(path), 'exec'), core.__dict__)
    return core


def matches(got, expected):
    return isinstance(got, dict) and all(k in got and type(got[k]) is type(v) and got[k] == v
                                         for k, v in expected.items())


def seal_identity(core, arm):
    return dict(schema=RUN_SCHEMA, experiment=EXPERIMENT, phase='full', arm=arm, status='sealed', key='scpp_k5_r1',
                seed=core.SEED, query_gt_read=False, timings_are_independent=True, worker_sha256=WORKER_SHA256,
                pool_sha256=POOL_SHA256, legacy_core_sha256=LEGACY_CORE_SHA256, gate_thresholds=THRESHOLDS,
                checkpoint_sha256=core.SCPP_FOLD_CHECKPOINT, model_state_sha256=core.SCPP_FOLD_STATE,
                readout_sha256=READOUT_SHA256, geometry_sha256=core.SCPP_GEOMETRY, layout=LAYOUT,
                calibration=CALIBRATION, timing_boundary=TIMING_BOUNDARY, d2h_boundary=D2H_BOUNDARY,
                warmup_scene_order=[WARM_SCENE])


def scene_seed(core, scene):
    return int(core.axes_sha([core.SEED, 'val', scene])[:8], 16)


def check_runtime(core, run):
    runtime = run.get('runtime')
    fixed = dict(torch='2.1.0+cu118', cuda='11.8', numpy='1.24.3', scipy='1.10.1',
                 cpu_threads=4, amp=False, tf32=False, isolated_network_namespace=True)
    core.need(matches(runtime, fixed), 'independent arm violates the frozen runtime recipe')
    rid, py, device = (runtime.get(k) for k in ('reservation_id', 'python', 'device'))
    core.need(type(rid) is int and rid in GPU_UUIDS and runtime.get('uuid') == GPU_UUIDS[rid]
              and isinstance(py, str) and re.fullmatch(r'3\.8\.\d+', py)
              and isinstance(device, str) and device.strip(), 'independent arm uses unapproved hardware or Python')


def check_scene(core, row, arm, scene, points, classes):
    ints = ('representatives', 'fragments', 'backbone_forwards', 'fragment_visits', 'largest_fragment',
            'reconstruction_applied_points')
    core.need(matches(row, dict(scene=scene, arm=arm, raw_points=points, scene_seed=scene_seed(core, scene), numeric=None))
              and core.is_sha(row.get('inverse_sha256')) and all(type(row.get(k)) is int for k in ints),
              f'{scene}: invalid independent point-axis or recipe receipt')
    reps, nfrag, forwards, visits, largest, applied = (row[k] for k in ints)
    core.need(0 < reps <= points and 0 < nfrag == forwards and 0 < largest <= min(reps, 102400)
              and max(reps, nfrag, largest) <= visits <= nfrag * largest and 0 <= applied <= points,
              f'{scene}: invalid fragment or reconstruction counts')
    wire = dict(native_fragment_256d_features=0, native_fragment_probabilities=0, stream_representative_source=0,
                stream_representative_mix=0, stream_scalar_diagnostics=0)
    diag, fallback = row.get('stream_diagnostics'), row.get('native_fallback_representatives')
    if arm == 'native_sgca':
        wire.update(native_fragment_256d_features=visits * 256 * 4, native_fragment_probabilities=visits * classes * 4)
        core.need(diag is None and type(fallback) is int and 0 <= fallback <= reps,
                  f'{scene}: native arm lacks its readout receipt')
    else:
        wire.update(stream_representative_source=reps, stream_representative_mix=reps * classes * 8,
                    stream_scalar_diagnostics=8 * (len(STREAM_ZERO) + 4))
        core.need(fallback is None and matches(diag, dict.fromkeys(STREAM_ZERO, 0))
                  and matches(diag, dict(total_visits=visits, accumulator_bytes=reps * (classes * 12 + 4),
                                         policy='abort; no fallback is inferred from projected scores'))
                  and all(type(diag.get(k)) is int for k in ('min_visits', 'max_visits'))
                  and 0 < diag['min_visits'] <= diag['max_visits'] <= nfrag,
                  f'{scene}: folded stream diagnostics are not a resolved independent run')
    core.need(isinstance(row.get('d2h_bytes'), dict) and set(row['d2h_bytes']) == set(wire)
              and matches(row['d2h_bytes'], wire)
              and matches(row, dict(query_feature_256d_d2h_bytes=wire['native_fragment_256d_features'],
                                    total_selected_d2h_bytes=sum(wire.values()))), f'{scene}: arm D2H ledger differs')


def read_run(core, directory, expected_sha, arm, dataset):
    raw = core.read_regular(directory / RUN_FILE, core.SEAL_LIMIT)
    core.need(core.sha(raw) == expected_sha, f'{arm}: CLI run seal SHA-256 mismatch')
    doc = core.decode_seal(raw)
    core.need(matches(doc, seal_identity(core, arm)), f'{arm}: not the frozen full independent arm schema or recipe')
    core.need(core.is_sha(doc.get('parent_stream_gate_sha256')) and isinstance(doc.get('run_nonce'), str)
              and re.fullmatch(r'[0-9a-f]{32}', doc['run_nonce']), f'{arm}: invalid parent gate or run identity')
    core.check_taxonomy(doc, dataset)
    check_runtime(core, doc)
    rooms = doc.get('rooms')
    core.need(isinstance(rooms, list) and all(isinstance(r, dict) for r in rooms), f'{arm}: invalid measured rooms')
    axes = core.checked_axes(dataset, [dict(scene=r.get('scene'), points=r.get('raw_points')) for r in rooms])
    scene_order = [s for s, _ in axes]
    core.need(doc.get('scene_order') == scene_order and WARM_SCENE in scene_order, f'{arm}: wrong ordered 50-scene scope')
    accesses = doc.get('geometry_open_counts')
    expected = {f'{s}/{k}.npy' for s in scene_order for k in GEOMETRY}
    core.need(isinstance(accesses, dict) and set(accesses) == expected
              and all(type(v) is int and v > 0 for v in accesses.values()), f'{arm}: geometry audit inventory differs')
    plans = []
    for (scene, points), row in zip(axes, rooms):
        check_scene(core, row, arm, scene, points, dataset.classes)
        name = scene + '.npz'
        size, file_sha, labels = (row.get(k) for k in ('prediction_bytes', 'prediction_sha256', 'labels_sha256'))
        core.need(row.get('prediction_file') == 'predictions/' + name and type(size) is int
                  and 0 < size <= len(STAGES) * (points + points // 100 + 16384) and core.is_sha(file_sha)
                  and isinstance(labels, dict) and set(labels) == set(STAGES) and all(core.is_sha(v) for v in labels.values()),
                  f'{scene}: invalid NPZ path, bytes, file digest or three-member digest inventory')
        plans.append(core.Prediction(scene, points, name, file_sha, size, tuple(labels[k] for k in STAGES)))
    ordered_index = ''.join(f'{r.scene}:{r.digest}\n' for r in sorted(plans, key=lambda r: r.scene))
    core.need(doc.get('prediction_index_sha256') == core.sha(ordered_index.encode('ascii')),
              f'{arm}: prediction index digest differs')
    warm = doc.get('warmup')
    core.need(isinstance(warm, list) and len(warm) == 1 and isinstance(warm[0], dict), f'{arm}: wrong full warmup')
    measured_warm = rooms[scene_order.index(WARM_SCENE)]
    check_scene(core, warm[0], arm, WARM_SCENE, measured_warm['raw_points'], dataset.classes)
    core.need(all(warm[0][k] == measured_warm[k] for k in SCENE_RECIPE), f'{arm}: warmup recipe differs')
    core.need(matches(doc.get('budget'), dict(raw_points=dataset.points,
                                             query_feature_256d_d2h_bytes=sum(r['query_feature_256d_d2h_bytes'] for r in rooms),
                                             selected_d2h_bytes=sum(r['total_selected_d2h_bytes'] for r in rooms))),
              f'{arm}: measured arm budget differs from receipts')
    return (core.Run(directory, RUN_FILE, expected_sha, RUN_SCHEMA, arm, dataset, 'dualteacher', 1,
                     doc['checkpoint_sha256'], doc['model_state_sha256'], STAGES, tuple(plans)), doc)


def check_pair(core, native, stream, gate_sha):
    core.need(native['run_nonce'] != stream['run_nonce'], 'full arms are not independent runs')
    core.need(native['runtime'] == stream['runtime'], 'independent arms must use the same physical GPU and runtime')
    core.need(native['parent_stream_gate_sha256'] == stream['parent_stream_gate_sha256']
              and (gate_sha is None or native['parent_stream_gate_sha256'] == gate_sha), 'parent stream gate SHA differs')
    core.need(native['scene_order'] == stream['scene_order'], 'independent arms disagree on the ordered raw scene axis')
    for a, b in zip(native['rooms'], stream['rooms']):
        core.need(all(a[k] == b[k] for k in SCENE_RECIPE), f'{a["scene"]}: independent inverse axis or fragment recipe differs')


def checked_paths(core, roots, out, scratch, datasets):
    roots = tuple(core.absolute(p) for p in roots)
    out = None if out is None else core.absolute(out)
    if scratch is None:
        scratch = Path(tempfile.gettempdir()).resolve() if out is None else out.parent
    scratch = core.absolute(scratch)
    data_roots = {core.absolute(ds.root) for ds in datasets.values()} | {ds.root.resolve() for ds in datasets.values()}
    core.need(not core.overlap(*roots), 'the two arm directories must be distinct and not nested')
    for root in (*roots, scratch):
        core.regular_directory(root)
    core.need(not any(core.overlap(root, ds) for root in roots for ds in data_roots)
              and not any(core.inside(scratch, r) for r in (*data_roots, *roots)), 'arm or scratch overlaps a protected root')
    if out is not None:
        core.regular_directory(out.parent)
        core.need(not out.exists() and not out.is_symlink() and not any(core.overlap(out, r) for r in (*data_roots, *roots)),
                  'output must be new and outside all inputs and datasets')
    return roots, out, scratch


def publish(core, out, runs, coverage, matrices, native, stream):
    inputs, readings, confusion = [], [], {}
    for i, (run, cm, source) in enumerate(zip(runs, matrices, (native, stream)), 1):
        name = f'run_{i:03d}'
        ident = dict(id=name, arm=run.scope, dataset=run.dataset.key, registration=run.registration,
                     branches=list(run.branches), axes_sha256=run.dataset.axes_sha256, prediction_schema=run.schema,
                     prediction_seal_sha256=run.seal_sha256, prediction_index_sha256=source['prediction_index_sha256'],
                     checkpoint_sha256=run.checkpoint_sha256, model_state_sha256=run.state_sha256,
                     run_nonce=source['run_nonce'])
        inputs.append(ident)
        readings.append(dict(ident, confusion_npz_key=name, scores={k: core.summarize(cm[j]) for j, k in enumerate(STAGES)}))
        confusion[name] = cm
    diffs = {k: {m: readings[1]['scores'][k][m] - readings[0]['scores'][k][m]
                 for m in ('base_iou', 'novel_iou', 'hm', 'miou', 'accuracy')} for k in STAGES}
    receipt = dict(experiment=EXPERIMENT, phase='full', device='cpu', seed=core.SEED, worker_sha256=WORKER_SHA256,
                   core_scorer_sha256=CORE_SHA256, evaluator_sha256=core.sha(ENTRY.read_bytes()),
                   parent_stream_gate_sha256=native['parent_stream_gate_sha256'], hardware=native['runtime'],
                   readout_sha256=READOUT_SHA256, geometry_sha256=core.SCPP_GEOMETRY, calibration=CALIBRATION,
                   gt_files_opened=coverage['scpp']['scene_count'], query_labels_read=True, evaluation_performed=True,
                   all_predictions_verified_before_first_gt_read=True, labels_used_only_for_evaluation=True)
    report = dict(schema=EVALUATION + '_v1', status='completed', runs=readings, datasets=coverage,
                  folded_minus_native_pp=diffs, protocol=dict(point_order='original raw NPY rows',
                  metrics='pooled scene confusion, percent', zero_union_policy='zero_iou_in_all_class_macro',
                  confusion_axes=['branch', 'mapped_gt_class', 'predicted_class']), **receipt)
    cm = io.BytesIO()
    core.np.savez_compressed(cm, **confusion)
    files = {'eval.json': core.json_bytes(report), 'confusion.npz': cm.getvalue()}
    seal = dict(schema=EVALUATION + '_seal_v1', status='sealed', inputs=inputs,
                files={name: core.sha(raw) for name, raw in files.items()}, **receipt)
    out.mkdir(mode=0o700)
    for name, raw in files.items():
        core.write_exclusive(out / name, raw)
    final = core.json_bytes(seal)
    pending = out / '.evaluation_seal.pending'
    core.write_exclusive(pending, final)
    pending.rename(out / 'evaluation_seal.json')
    return dict(output=str(out), evaluation_seal_sha256=core.sha(final))


def evaluate(core, native, stream, out=None, scratch=None, *, gate_sha=None, preflight_only=False, datasets=None):
    isolated()
    datasets = core.DATASETS if datasets is None else datasets
    core.need((out is None) == preflight_only, 'choose --out or --preflight-only')
    core.need(all(core.is_sha(d) for d in (native[1], stream[1])) and native[1] != stream[1]
              and (gate_sha is None or core.is_sha(gate_sha)), 'supply distinct seal SHA-256 values and a valid optional gate SHA')
    roots, out, scratch = checked_paths(core, (native[0], stream[0]), out, scratch, datasets)
    ds = datasets['scpp']
    n, ndoc = read_run(core, roots[0], native[1], ARMS[0], ds)
    s, sdoc = read_run(core, roots[1], stream[1], ARMS[1], ds)
    check_pair(core, ndoc, sdoc, gate_sha)
    with tempfile.TemporaryDirectory(prefix='.scpp_stream_pair_', dir=scratch) as private:
        runs = (n, s)
        copies = tuple(Path(private) / r.scope for r in runs)
        for run, target in zip(runs, copies):
            core.snapshot_predictions(run, target)
        if preflight_only:
            return dict(status='verified', phase='full', scenes=ds.scene_count, points=ds.points,
                        axes_sha256=ds.axes_sha256, branches=list(STAGES),
                        prediction_seals={r.scope: r.seal_sha256 for r in runs},
                        parent_stream_gate_sha256=ndoc['parent_stream_gate_sha256'],
                        physical_gpu_uuid=ndoc['runtime']['uuid'], query_gt_read=False, gt_files_opened=0)
        coverage, matrices = core.score_verified(runs, copies)
    return publish(core, out, runs, coverage, matrices, ndoc, sdoc)


def main(argv=None):
    isolated()
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--native', nargs=2, required=True, metavar=('DIR', 'SEAL_SHA256'))
    parser.add_argument('--stream', nargs=2, required=True, metavar=('DIR', 'SEAL_SHA256'))
    parser.add_argument('--core', type=Path, help='locked evaluate_multihead_matrix.py; defaults to the sibling file')
    parser.add_argument('--gate-sha256', help='optional independent SHA pin for the common parent gate')
    parser.add_argument('--scratch-dir', type=Path, help='parent for private verified prediction snapshots')
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument('--out', type=Path, help='new scoring result directory')
    mode.add_argument('--preflight-only', action='store_true', help='verify both complete arms without opening any GT')
    args = parser.parse_args(argv)
    try:
        result = evaluate(load_core(args.core), args.native, args.stream, args.out, args.scratch_dir,
                          gate_sha=args.gate_sha256, preflight_only=args.preflight_only)
    except (OSError, ValueError, RuntimeError, TypeError, EOFError, OverflowError, zipfile.BadZipFile, zlib.error) as exc:
        print(f'SCPP stream pair evaluation failed: {exc}', file=sys.stderr)
        return 1
    print(json.dumps(result))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
