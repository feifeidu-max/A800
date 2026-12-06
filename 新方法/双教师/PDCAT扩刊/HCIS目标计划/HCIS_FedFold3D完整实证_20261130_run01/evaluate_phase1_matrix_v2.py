#!/usr/bin/env python3
"""CPU evaluation of the exact Phase1 query seals; no inference worker is imported."""

import sys

if __name__ == '__main__' and not (sys.flags.isolated and sys.dont_write_bytecode):
    raise SystemExit('Invoke with Python -I -B.')

import argparse
from dataclasses import dataclass
import hashlib
import importlib.util
import io
import json
import math
from pathlib import Path
import tempfile
import zipfile
import zlib


ENTRY = Path(__file__).resolve()
CORE_SHA256 = '6d7e05d213819395c835bbcde90008a23ddf0381a28c94bfe044483bd9546096'
EVALUATION = 'hcis_fedfold_phase1_matrix_evaluation_v1'
NATIVE_QUERY = 'phase1_native_query_seal_v1'
FIVE_QUERY = 'hcis_fedfold_phase1_fivehead_query_seal_v1'
FIVE_PROFILE = 'hcis_fedfold_phase1_fivehead_profile_v1'
FIVE_LAYOUT = 'C-order [5,N], branch by original point'
GEOMETRY = ['coord', 'color', 'normal']


@dataclass(frozen=True)
class Pin:
    config: str
    checkpoint: str
    state: str
    worker: str
    source_hash: str
    readout_rule: str


PINS = {
    'sc200': Pin('d8ce104eb36b6b7f0400ccf0fdca9163508fe1c4507ef1400ed37f18bb018549',
                 '4cea217dd2059556dbd60c7caa840734544250a0c3e91cb9ecb9daf29e30ec2d',
                 '34da9fc3fc3a039ed328415870af3f497cf929411b1f590d8143c84df68fe679',
                 '1edf397acec7fc9800be3951dfa31f808fcff41140cbb2c63b11422d50ef87f7',
                 '554598056de5e04c1e5105ed0e7d603c4b67ae3a74f0d8aa7a31d87e0d0729ec', 'raw feature mean @ W'),
    'scpp': Pin('1a8bea5b21e8b532fd7027aba828b05fa4f4305f2c7f405ffc7da9e475fb74e3',
                'b52d9c3230b46e5b30ab0699f667624d8d508f6c5b577b9249d72e04699c7331',
                '65359e694f01dc9b01eac154a823f6280d06ee8167485f8f5f54cb35e479712f',
                '2c7355ff03ba570e30412638e2dc4ada8ed99df97e16f95928f5d95517654340',
                '80345852c00055395bcfec15ee3be960afc182e2dd4f4dbf12b30cb6cf6bc097',
                'raw FP32 fragment-mean feature @ FP64 W'),
}
# Native worker registration-text and paired support-row pins, respectively.
REGISTRATIONS = {
    'sc200_k5_r1': ('b5aee2c665bac6247f84bf2964a461523a92ce99fb73c5577bd309cbfa903945',
                    'd26d5f099b043328745249f546bad6fb19de3d358a5ec31747adac7ab2d6d39a'),
    'scpp_k5_r1': ('943d325783f4f789b825b8cdf997996949f8ecca31b39bfe9fe815675eb23986',
                   '1a1e4339964427c5bed4e85cf2956a5a85d9fc0ef2c8c33b767a19274dc655a8'),
    'scpp_k5_r2': ('e81722c7404d0df2e4747929649051f68e8aa159a7629042b3e842baef06af6b',
                   '3687ea26a46abcf7d6a998480b7c4b5e0a031c7b370fbd60daed57f8eec62a4a'),
    'scpp_k5_r3': ('4f8719c28b6de044ffbc15df4844561231c3fe39f2585f8f610644ec6177d997',
                   '2585cfdb845299b39a1763477409d1b668fe8443ea5e62c6d6acba7075b53029'),
    'scpp_k5_r4': ('76eeb8346cbe330e86a63d0c8bcd38cafce223b4d5702d2fd252d8003d96e14b',
                   '0bdc3e07b9fc5f271741286b814fb6abe8d2bee84c8fa7c05bc4ac975725dac5'),
    'scpp_k5_r5': ('efff02801473ceda65e89d5ea21c22c5e5f0412c611377fa96c6e56fa01341aa',
                   'a95d1779b22d49b61253eafb4ab38082321a83a2fce893e12e03533a3e03ac93'),
}


@dataclass(frozen=True)
class Case:
    run: object
    provenance: dict
    files: dict


def isolated():
    if not (sys.flags.isolated and sys.dont_write_bytecode):
        raise ValueError('Invoke with Python -I -B.')


def load_pinned(path, digest, name):
    isolated()
    if path.resolve(strict=True) != path or not path.is_file():
        raise ValueError(f'Redirected locked source: {path}')
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != digest:
        raise ValueError(f'Locked source SHA-256 mismatch: {path}')
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    exec(compile(payload, str(path), 'exec'), module.__dict__)
    return module


def load_core():
    return load_pinned(ENTRY.with_name('evaluate_multihead_matrix.py'), CORE_SHA256, '_hcis_locked_cpu_scorer')


def canonical_sha(core, value):
    return core.sha(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode('ascii'))


def read_bound(core, path, digest, limit, size=None):
    core.need(core.is_sha(digest), f'invalid SHA-256 for {path.name}')
    data = core.read_regular(path, limit, size)
    core.need(core.sha(data) == digest, f'SHA-256 mismatch: {path}')
    return data


def checked_locations(core, roots, out, scratch, datasets, profile):
    dirs = [core.absolute(r) for r in roots]
    out = core.absolute(out)
    scratch = core.absolute(scratch) if scratch is not None else out.parent
    protected = {core.absolute(ds.root) for ds in datasets.values()} | {ds.root.resolve() for ds in datasets.values()}
    core.need(dirs and len(set(dirs)) == len(dirs), 'provide distinct prediction directories')
    core.need(not out.exists() and not out.is_symlink(), 'output directory must be new')
    for path in (out.parent, scratch, *dirs):
        core.regular_directory(path)
    core.need(not any(core.overlap(out, ds) or core.inside(scratch, ds) for ds in protected),
              'output or scratch overlaps a dataset')
    for path in dirs:
        core.need(not any(core.overlap(path, ds) for ds in protected) and not core.overlap(path, out)
                  and not core.inside(scratch, path), f'prediction, dataset, scratch or output overlap: {path}')
    if profile is not None:
        path, digest = profile
        path = core.absolute(path)
        core.need(not any(core.inside(path, r) for r in (*protected, *dirs)), 'profile is not an independent file')
        profile = path, digest
    return dirs, out, scratch, profile


def checked_branches(core, branches):
    return (isinstance(branches, list) and all(isinstance(b, str) and core.BRANCH_NAME.fullmatch(b) for b in branches)
            and len(branches) == len(set(branches)))


def load_five_profile(core, path, digest):
    doc = core.decode_seal(read_bound(core, path, digest, core.SEAL_LIMIT))
    scopes = doc.get('scopes')
    core.need(set(doc) == {'schema', 'scopes'} and doc['schema'] == FIVE_PROFILE and isinstance(scopes, dict) and scopes,
              'invalid Phase1 five-head profile')
    for key, entry in scopes.items():
        core.need(key in REGISTRATIONS and isinstance(entry, dict) and set(entry) == {'branches', 'wrapper_sha256'},
                  f'unknown Phase1 five-head profile scope: {key}')
        branches = entry['branches']
        core.need(core.is_sha(entry['wrapper_sha256']) and checked_branches(core, branches)
                  and len(branches) == 5 and branches[0] == 'raw_sgca', f'{key}: invalid five-head profile branch axis')
    return scopes


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


def check_readout(core, extra, pin):
    stats = extra.get('raw_sgca')
    core.need(isinstance(stats, dict) and stats.get('ridge_relative') == 0.01
              and stats.get('intercept') is False and stats.get('fusion') is False and stats.get('score') == pin.readout_rule,
              'unexpected Phase1 raw SGCA rule')
    lam, residual = stats.get('lambda_absolute'), stats.get('relative_solve_residual')
    core.need(finite_number(lam) and lam > 0 and finite_number(residual) and 0 <= residual < 1e-8,
              'invalid Phase1 raw SGCA solve receipt')


def parse_query(core, directory, query_sha, support_sha, datasets, profiles):
    doc = core.decode_seal(read_bound(core, directory / 'seal.json', query_sha, core.SEAL_LIMIT))
    key = doc.get('key')
    core.need(isinstance(key, str) and key in REGISTRATIONS and type(doc.get('schema_version')) is int
              and doc['schema_version'] == 1 and doc.get('stage') == 'query' and doc.get('status') == 'complete'
              and type(doc.get('seed')) is int and doc['seed'] == core.SEED, 'not a completed Phase1 query seal')
    ds_key, reg = key.split('_')[0], int(key[-1])
    dataset, pin = datasets[ds_key], PINS[ds_key]
    tags, extra, files = (doc.get(k) for k in ('inputs', 'extra', 'files'))
    core.need(all(isinstance(v, dict) for v in (tags, extra, files)), 'invalid Phase1 seal objects')
    if 'paired_key_sha256' not in tags and core.is_sha(tags.get('selected_key_sha256')):
        tags = dict(tags, paired_key_sha256=tags['selected_key_sha256'])
    regist_sha, paired_sha = REGISTRATIONS[key]
    expected = dict(dataset=ds_key, key=key, shot=5, regis=reg, config_sha256=pin.config,
                    checkpoint_sha256=pin.checkpoint, support_sha256=regist_sha, paired_key_sha256=paired_sha,
                    support_seal_sha256=support_sha, teacher_control='frozen_exact_phase1_backbone_only')
    if ds_key == 'sc200':
        expected['query_manifest_sha256'] = core.SC200_MANIFEST
    else:
        expected.update(query_inventory_sha256=core.SCPP_GEOMETRY, source_ledger_sha256=core.MATRIX_LEDGER)
    source = tags.get('source_sha256')
    core.need(core.is_sha(support_sha) and all(tags.get(k) == v for k, v in expected.items())
              and all(type(tags.get(k)) is int for k in ('shot', 'regis')) and isinstance(source, dict)
              and all(core.is_sha(v) for v in source.values()) and canonical_sha(core, source) == pin.source_hash,
              'Phase1 config, checkpoint, source, inventory or support seal binding differs')
    core.need(extra.get('model_state_sha256') == pin.state and extra.get('class_order') == 'base_first'
              and extra.get('label_dtype') == 'uint8' and extra.get('full_query_inventory') is True
              and all(extra.get(k) is False for k in ('source_head_used', 'train_segment_loaded', 'query_gt_loaded')),
              'Phase1 backbone, class order, scope or label-free boundary differs')
    if ds_key == 'scpp':
        core.check_taxonomy(extra, dataset)
        core.need(extra.get('reconstruction') == 'native 1 cm inverse only', 'SCPP raw inverse protocol differs')
    check_readout(core, extra, pin)

    wrapper = None
    if 'schema' not in doc:
        schema, branches = NATIVE_QUERY, ('raw_sgca',)
        core.need('branches' not in extra and 'wrapper_sha256' not in extra, 'unversioned multihead metadata')
        if ds_key == 'sc200':
            core.need(extra.get('label_shape') == 'one local index per original point', 'SC200 native label shape differs')
    else:
        schema = doc.get('schema')
        profile = profiles.get(key)
        core.need(schema == FIVE_QUERY and profile is not None, 'five-head seal requires an independent profile')
        wrapper = profile['wrapper_sha256']
        branches = tuple(profile['branches'])
        core.need(extra.get('branches') == list(branches) and extra.get('wrapper_sha256') == wrapper
                  and extra.get('label_shape') == FIVE_LAYOUT, 'five-head seal branch order, layout or wrapper identity differs')

    scenes = extra.get('scenes')
    axes = core.checked_axes(dataset, scenes)
    inventory = {f'predictions/{s}.npy' for s, _ in axes} | {'runtime.json', 'raw_sgca.npz'}
    core.need(set(files) == inventory and all(core.is_sha(h) for h in files.values()), 'Phase1 seal file inventory differs')
    rows = []
    for (scene, points), row in zip(axes, scenes):
        axis = 'identity' if ds_key == 'sc200' else 'inverse'
        seed = int(canonical_sha(core, [core.SEED, 'val', scene])[:8], 16)
        core.need(core.is_sha(row.get('argmax_sha256')) and row.get('original_mapping') == axis
                  and row.get('scene_seed') == seed and type(row.get('scene_seed')) is int
                  and all(type(row.get(k)) is int and row[k] > 0 for k in ('fragments', 'min_point_visits', 'max_point_visits'))
                  and row['min_point_visits'] <= row['max_point_visits'], f'{scene}: invalid raw point-axis receipt')
        if ds_key == 'sc200':
            core.need(row.get('sha256') == files[f'predictions/{scene}.npy'], f'{scene}: SC200 file hashes disagree')
        else:
            core.need(type(row.get('raw_points')) is int and row['raw_points'] == points
                      and type(row.get('representatives')) is int and 0 < row['representatives'] <= points
                      and core.is_sha(row.get('inverse_sha256')), f'{scene}: invalid SCPP inverse axis receipt')
        # Canonical uint8 bytes are already committed to by argmax_sha256.
        rows.append(core.Prediction(scene, points, scene + '.bin', row['argmax_sha256'], len(branches) * points))
    run = core.Run(directory, 'seal.json', query_sha, schema, f'phase1_{key}', dataset, 'phase1', reg,
                   pin.checkpoint, pin.state, branches, tuple(rows))
    provenance = dict(config_sha256=pin.config, support_seal_sha256=support_sha, registration_sha256=regist_sha,
                      paired_key_sha256=paired_sha, worker_sha256=pin.worker)
    if wrapper is not None:
        provenance['wrapper_sha256'] = wrapper
    return Case(run, provenance, dict(files))


def check_sidecars(core, case):
    run = case.run
    side = core.decode_seal(read_bound(core, run.directory / 'runtime.json', case.files['runtime.json'], core.SEAL_LIMIT))
    core.need(side.get('worker_sha256') == case.provenance['worker_sha256'] and side.get('amp') is False
              and side.get('tf32') is False, 'Phase1 runtime worker or precision differs')
    if run.dataset.key == 'sc200':
        core.need(side.get('backbone_state_sha256') == run.state_sha256 and side.get('only_geometry_files') == GEOMETRY
                  and side.get('source_head_executed') is False and side.get('query_gt_loaded') is False
                  and side.get('train_segment_loaded') is False and side.get('voxel_size_m') == 0.02
                  and 'phase1_test_crop' in side and side['phase1_test_crop'] is None
                  and side.get('source_classes') == core.BASE and side.get('readout_task_classes') == run.dataset.classes,
                  'SC200 runtime point/label protocol differs')
    else:
        core.need(side.get('source_head_used') is False and side.get('geometry_files') == GEOMETRY
                  and side.get('inverse_grid_m') == 0.01 and side.get('test_grid_m') == 0.02
                  and side.get('max_fragment_points') == 102400 and side.get('source_classes') == core.BASE
                  and side.get('target_classes') == run.dataset.classes, 'SCPP runtime point/label protocol differs')
    np = core.np
    shape = (256, run.dataset.classes)
    bytes_w = math.prod(shape) * 8
    limit = bytes_w + core.HEADER_LIMIT + 4096
    blob = read_bound(core, run.directory / 'raw_sgca.npz', case.files['raw_sgca.npz'], limit)
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        entries = z.infolist()
        core.need(len(entries) == 1 and entries[0].filename == 'W.npy'
                  and bytes_w < entries[0].file_size <= bytes_w + core.HEADER_LIMIT + 16, 'invalid Phase1 weight member')
        with z.open(entries[0]) as f:
            stored_shape, _, dtype = core.npy_header(f)
            core.need(stored_shape == shape and dtype == np.dtype('<f8') and f.tell() + bytes_w == entries[0].file_size,
                      'invalid Phase1 FP64 weight shape or dtype')
    with np.load(io.BytesIO(blob), allow_pickle=False, max_header_size=core.HEADER_LIMIT) as z:
        core.need(np.isfinite(z['W']).all(), 'non-finite Phase1 weights')


def stage_query(core, case, dest):
    run = case.run
    pdir = core.regular_directory(run.directory / 'predictions')
    names = {r.scene + '.npy' for r in run.rows}
    core.need({p.name for p in pdir.iterdir()} == names, 'Phase1 prediction directory inventory differs')
    check_sidecars(core, case)
    dest.mkdir(mode=0o700)
    np = core.np
    for row in run.rows:
        name = row.scene + '.npy'
        blob = read_bound(core, pdir / name, case.files['predictions/' + name], row.size + core.HEADER_LIMIT + 16)
        stream = io.BytesIO(blob)
        shape, fortran, dtype = core.npy_header(stream)
        want = (5, row.points) if run.schema == FIVE_QUERY else (row.points,)
        core.need(shape == want and not fortran and dtype == np.dtype('uint8') and stream.tell() + row.size == len(blob),
                  f'{row.scene}: invalid prediction NPY shape, dtype, order or byte length')
        stream.seek(0)
        data = np.load(stream, allow_pickle=False, max_header_size=core.HEADER_LIMIT)
        core.need(int(data.max()) < run.dataset.classes, f'{row.scene}: out-of-range Phase1 prediction')
        raw = memoryview(data).cast('B')
        core.need(core.sha(raw) == row.digest, f'{row.scene}: argmax payload SHA-256 mismatch')
        core.write_exclusive(dest / row.filename, raw)
    core.need({p.name for p in pdir.iterdir()} == names, 'Phase1 prediction inventory changed in preflight')


def publish(core, out, cases, coverage, matrices, schema, source_shas, profile_sha):
    inputs, results, cm_file = [], [], io.BytesIO()
    matrices_by_key = {}
    for i, (case, matrix) in enumerate(zip(cases, matrices), 1):
        run = case.run
        key = f'run_{i:03d}'
        identity = dict(id=key, dataset=run.dataset.key, scope=run.scope, model_family=run.model,
                        registration=run.registration, axes_sha256=run.dataset.axes_sha256,
                        prediction_schema=run.schema, prediction_seal_sha256=run.seal_sha256,
                        checkpoint_sha256=run.checkpoint_sha256, model_state_sha256=run.state_sha256,
                        branches=list(run.branches), **case.provenance)
        inputs.append(identity)
        matrices_by_key[key] = matrix
        results.append(dict(identity, confusion_npz_key=key,
                            scores={b: core.summarize(matrix[j]) for j, b in enumerate(run.branches)}))
    common = dict(device='cpu', seed=core.SEED, query_labels_read=True, evaluation_performed=True,
                  gt_files_opened=sum(v['scene_count'] for v in coverage.values()),
                  all_predictions_verified_before_first_gt_read=True, labels_used_only_for_evaluation=True,
                  profile_sha256=profile_sha, evaluator_sources_sha256=source_shas)
    result = dict(schema=schema, status='completed', datasets=coverage, runs=results,
                  protocol=dict(point_order='original raw NPY rows', base_classes=core.BASE,
                                confusion_axes=['branch', 'mapped_gt_class', 'predicted_class'],
                                metrics='pooled scene confusion, percent', zero_union_policy='zero_iou_in_all_class_macro'),
                  **common)
    core.np.savez_compressed(cm_file, **matrices_by_key)
    payloads = {'eval.json': core.json_bytes(result), 'confusion.npz': cm_file.getvalue()}
    seal = dict(schema=schema[:-3] + '_seal_v1', status='sealed', inputs=inputs,
                files={name: core.sha(b) for name, b in payloads.items()}, **common)
    out.mkdir(mode=0o700)
    for name, value in payloads.items():
        core.write_exclusive(out / name, value)
    encoded = core.json_bytes(seal)
    temp = out / '.evaluation_seal.pending'
    core.write_exclusive(temp, encoded)
    temp.rename(out / 'evaluation_seal.json')
    return core.sha(encoded)


def run_adapted(core, cases, stage, out, scratch, schema, source_shas, profile_sha=None):
    runs = [c.run for c in cases]
    axis_by_dataset = {}
    for run in runs:
        axes = tuple((r.scene, r.points) for r in run.rows)
        core.need(axis_by_dataset.setdefault(run.dataset.key, axes) == axes, 'inconsistent frozen raw point axes')
    with tempfile.TemporaryDirectory(prefix='.adapted_predictions_', dir=scratch) as private:
        snapshots = [Path(private) / f'run_{i}' for i in range(len(cases))]
        for case, folder in zip(cases, snapshots):
            stage(core, case, folder)
        # Neither the scorer nor any GT entry is reached until all inputs are staged and verified.
        coverage, matrices = core.score_verified(runs, snapshots)
    return publish(core, out, cases, coverage, matrices, schema, source_shas, profile_sha)


def evaluate(core, inputs, out, scratch=None, *, profile=None, datasets=None):
    isolated()
    datasets = core.DATASETS if datasets is None else datasets
    items = list(inputs)
    dirs, out, scratch, profile = checked_locations(core, [p for p, _, _ in items], out, scratch, datasets, profile)
    digests = [q for _, q, _ in items]
    core.need(len(set(digests)) == len(digests) and all(core.is_sha(q) and core.is_sha(s) for _, q, s in items),
              'provide distinct query seal SHA-256 and independently pinned support seal SHA-256')
    profiles = {} if profile is None else load_five_profile(core, *profile)
    cases = [parse_query(core, p, q, s, datasets, profiles) for p, (_, q, s) in zip(dirs, items)]
    return run_adapted(core, cases, stage_query, out, scratch, EVALUATION,
                       {ENTRY.name: core.sha(ENTRY.read_bytes()), 'evaluate_multihead_matrix.py': CORE_SHA256},
                       None if profile is None else profile[1])


def main(argv=None):
    isolated()
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument('--pred', nargs=3, action='append', required=True,
                        metavar=('DIR', 'QUERY_SEAL_SHA256', 'SUPPORT_SEAL_SHA256'),
                        help='repeat for one full preflight barrier across runs')
    parser.add_argument('--out', required=True, type=Path, help='new result directory')
    parser.add_argument('--scratch-dir', type=Path, help='private snapshot parent; default is output parent')
    parser.add_argument('--five-head-profile', nargs=2, metavar=('FILE', 'SHA256'))
    args = parser.parse_args(argv)
    try:
        digest = evaluate(load_core(), args.pred, args.out, args.scratch_dir, profile=args.five_head_profile)
    except (ValueError, OSError, RuntimeError, TypeError, EOFError, OverflowError, zipfile.BadZipFile, zlib.error) as exc:
        print(f'Phase1 matrix evaluation failed: {exc}', file=sys.stderr)
        return 1
    print(json.dumps(dict(output=str(args.out), evaluation_seal_sha256=digest)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
