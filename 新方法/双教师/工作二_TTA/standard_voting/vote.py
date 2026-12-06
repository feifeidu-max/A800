#!/usr/bin/env python3
"""CPU-only fixed two-view probability voting; no source forward, fitting or labels."""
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

sys.dont_write_bytecode = True
import numpy as np

BRANCHES = ('source', 'repeat0', 'rotate90', 'two0_vote', 'rotate_vote')
OLD_BRANCHES = ('source', 'CE42_half', 'CE42_full', 'CE43_half', 'CE43_full')
VIEWS = ('repeat0', 'rotate90')
SCENES = ('scene0011_00', 'scene0015_00', 'scene0019_00', 'scene0025_00',
          'scene0030_00', 'scene0046_00', 'scene0050_00', 'scene0063_00',
          'scene0064_00', 'scene0077_00', 'scene0081_00', 'scene0084_00')
PLAN_SHA = 'fd0b80e0294b3fc569cdf8030a0ef3669137d16b78c4f66c17497a66c204966a'
PROTOCOL_SHA = 'd603f22395a5025fffd949802b32d9546966b79603cdaf4f811c5eef548ce95f'
OLD_PROTOCOL_SHA = '18fbe01cea5c8f1d0facb524e91279720fa5efb61304c9dfcc577b54d47f70a8'
SOURCE_CACHE_SHA = '2df10a8368aae48b4d4774b2501e2178b02a5cd0401a156bd13e800f506a3038'
BASELINE_SHA = '9b44c400a64587ab2cdf4f9e2e43ceb8abc892677b10ae3ae4f4a0920687c685'
EXTRACTOR_SHA = '1a110bc86badf0215f2a67a4874a8c0d4a4abeec1ef1051853653dd1091bd360'
CONFIG_SHA = '4d644aa87034d1fa0163ee25e82f821d9b127aab913ea1b06526ddd94b9933b2'
CHECKPOINT_SHA = '9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65'
MODEL_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
REGISTRATION_SHA = 'b5aee2c665bac6247f84bf2964a461523a92ce99fb73c5577bd309cbfa903945'
HELPER_SHA = '59a23039291654b3b1987eea60c7282b5986bd816cbe3404a68b394f0b7bec21'
BANK_MANIFEST_SHA = 'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42'
OLD_DEV_SHA = '2ff8f8b61bb62e458929e001183f9c31cfbd592b3ddd0f6593af89dcc2f7d1cd'
OLD_OPS_SHA = '193211d75dbbd45574873a5aabdd0ae736188d97e864e69862eb303e9d7da2a3'
SOURCE_CODE_SHA = {
    'pointcept/datasets/scannet.py': '22e0866f25174b5c9fea75fcb62c97911ced16a4369c70d8956f1c5165387934',
    'pointcept/datasets/defaults.py': '8fa1174d41d00960496f7087718557e73f77acb28719ce257a2b581fb51a76f3',
    'pointcept/datasets/transform.py': '96102149811374dd7420c2d588d25aa5f4da9269605d627f1cb3f9bbbfb362f7',
    'pointcept/datasets/utils.py': '5b28af152dd072088162583902ba7594611c6e4ca8fe277728787e76379cae6e',
    'pointcept/models/default.py': '1e3b44e4ffc9404e02cccd5999584ebac2997bd7e8a3574a48488d64fb90128b',
    'pointcept/engines/test.py': '7fd9f152a3e272a04bbc8052bcddeda13bd6655802148ae8028538e7c8a71084',
    'pointcept/datasets/preprocessing/scannet/meta_data/scannet200_constants.py': '868ee0946d7aa382526d858fe89377a567da2761518bfffa9194d0253187f362',
}
CLASSES, INNER, OUTER, CHUNK = 57, 600, 630, 8192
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
    data = json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(',', ':'), allow_nan=False)
    return hashlib.sha256(data.encode('utf-8')).hexdigest()


def read_json(path):
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream)


def write_json(path, value):
    with Path(path).open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def safe_path(root, name):
    need(isinstance(name, str) and name and '\\' not in name and ':' not in name, 'unsafe sealed path')
    parts = PurePosixPath(name)
    need(not parts.is_absolute() and '..' not in parts.parts and str(parts) == name, 'unsafe sealed path')
    path = Path(root)
    for part in parts.parts:
        path = path / part
        need(not path.is_symlink(), 'sealed path contains symlink')
    need(path.is_file(), 'missing sealed file: ' + name)
    return path


def checked_json(root, name, digest):
    path = safe_path(root, name)
    need(valid_sha(digest) and sha(path) == digest, 'sealed JSON SHA before reading: ' + name)
    result = read_json(path)
    need(sha(path) == digest, 'sealed JSON SHA after reading: ' + name)
    return result


def load_seal(root, name, expected):
    seal = checked_json(root, name, expected)
    need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed', 'input not sealed')
    return seal


def verify_files(root, files):
    need(isinstance(files, dict) and files, 'empty sealed file inventory')
    for name, digest in files.items():
        need(valid_sha(digest) and sha(safe_path(root, name)) == digest, 'sealed file changed: ' + name)


def validate_plan(path, expected):
    need(expected == PLAN_SHA and sha(path) == PLAN_SHA, 'fixed scene plan SHA mismatch')
    plan = read_json(path)
    need(plan.get('schema_version') == 1 and plan.get('partition') == 'validation_development'
         and plan.get('split') == 'val' and plan.get('source_seed') == 20261106
         and plan.get('num_classes') == CLASSES and plan.get('num_base') == 12
         and plan.get('bank_manifest_sha256') == BANK_MANIFEST_SHA
         and plan.get('excluded_support_room_count') == 191, 'fixed scene plan identity')
    need(plan.get('labels_read') is False and plan.get('selection_used_labels') is False
         and plan.get('selection_used_predictions') is False, 'label-free scene plan')
    rows = plan.get('scenes')
    need(isinstance(rows, list) and tuple(row.get('scene') for row in rows) == SCENES,
         'fixed twelve-scene inventory')
    need(all(row.get('physical_room') == row['scene'][:9] and row['scene'][:9] not in plan['excluded_locked_rooms']
             for row in rows), 'scene/room identity')
    need(sha(path) == expected, 'scene plan changed while reading')
    return plan


def verify_source_cache(root, expected, plan):
    need(expected == SOURCE_CACHE_SHA, 'fixed source cache seal SHA')
    seal = load_seal(root, 'cache_seal.json', expected)
    ident = seal['input_identity']
    need(seal.get('cache_kind') == 'source_val_development' and seal.get('scene_count') == len(SCENES)
         and tuple(seal.get('scene_list', ())) == SCENES and seal.get('labels_read') is False
         and seal.get('query_gt_loaded') is False, 'source cache inventory')
    need(ident.get('plan_sha256') == PLAN_SHA and ident.get('protocol_sha256') == OLD_PROTOCOL_SHA
         and ident.get('extractor_sha256') == EXTRACTOR_SHA and ident.get('config_sha256') == CONFIG_SHA
         and ident.get('checkpoint_sha256') == CHECKPOINT_SHA and ident.get('registration_sha256') == REGISTRATION_SHA
         and ident.get('n7_helper_sha256') == HELPER_SHA and ident.get('source_sha256') == SOURCE_CODE_SHA
         and ident.get('model_state_sha256') == MODEL_SHA and ident.get('source_seed') == 20261106
         and ident.get('split') == 'val' and seal.get('input_identity_sha256') == json_sha(ident)
         and seal.get('model_state_before') == seal.get('model_state_after') == MODEL_SHA,
         'fixed source cache identity')
    records, files = seal['scenes'], seal['files']
    need(tuple(item['scene'] for item in records) == SCENES, 'source cache scene order')
    required = {'runtime.json'} | {'scenes/' + scene + '/' + name for scene in SCENES for name in ('query.npz', 'commit.json')}
    need(set(files) == required, 'source cache file inventory')
    verify_files(root, files)
    for item, record in zip(plan['scenes'], records):
        scene, n = item['scene'], record['points']
        prefix = 'scenes/' + scene + '/'
        need(type(n) is int and n > 0 and files[prefix + 'query.npz'] == record['query_sha256']
             and files[prefix + 'commit.json'] == record['commit_sha256'], 'source record binding')
        commit = checked_json(root, prefix + 'commit.json', record['commit_sha256'])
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
    need(sha(Path(root) / 'cache_seal.json') == expected, 'source cache seal changed')
    return seal


def verify_baseline(root, expected):
    need(expected == BASELINE_SHA, 'fixed baseline seal SHA')
    seal = load_seal(root, 'prediction_seal.json', expected)
    inputs = seal['inputs']
    need(tuple(seal['branches']) == OLD_BRANCHES and seal.get('query_labels_read') is False
         and seal.get('query_targets_read') is False and seal.get('evaluation_performed') is False
         and inputs.get('scene_plan') == PLAN_SHA and inputs.get('cache') == SOURCE_CACHE_SHA
         and inputs.get('dev_predictions') == OLD_DEV_SHA and inputs.get('reference_operators') == OLD_OPS_SHA,
         'baseline identity')
    rows, files = seal['scene_predictions'], seal['files']
    need(tuple(row['scene'] for row in rows) == SCENES, 'baseline scene order')
    verify_files(root, files)
    for row in rows:
        name = 'predictions_' + row['scene'] + '.npz'
        need(type(row['n_points']) is int and row['n_points'] > 0 and row['path'] == name
             and row['sha256'] == files[name], 'baseline scene binding')
    need(sha(Path(root) / 'prediction_seal.json') == expected, 'baseline seal changed')
    return seal


def verify_view_cache(root, expected, plan):
    need(valid_sha(expected), 'view cache seal SHA format')
    seal = load_seal(root, 'cache_seal.json', expected)
    ident = seal['input_identity']
    need(seal.get('cache_kind') == 'standard_two_view_source' and tuple(seal.get('views', ())) == VIEWS
         and seal.get('scene_count') == len(SCENES) and seal.get('labels_read') is False
         and seal.get('query_gt_loaded') is False and seal.get('formal_eligible') is False
         and seal.get('fit_count') == 0 and seal.get('model_state_before') == seal.get('model_state_after') == MODEL_SHA
         and seal.get('rng_backend_before') == seal.get('rng_backend_after'),
         'view cache identity')
    need(ident.get('scene_plan_sha256') == PLAN_SHA and ident.get('protocol_sha256') == PROTOCOL_SHA
         and ident.get('source_seed') == 20261107 and ident.get('scene_plan_source_seed') == 20261106
         and tuple(ident.get('views', ())) == VIEWS and ident.get('angles_pi') == [0, .5]
         and ident.get('normalization') == 'independent_per_view_original_point'
         and ident.get('extractor_sha256') == EXTRACTOR_SHA and ident.get('config_sha256') == CONFIG_SHA
         and ident.get('checkpoint_sha256') == CHECKPOINT_SHA and ident.get('helper_sha256') == HELPER_SHA
         and ident.get('registration_sha256') == REGISTRATION_SHA and ident.get('source_code_sha256') == SOURCE_CODE_SHA
         and ident.get('model_state_sha256') == MODEL_SHA and valid_sha(ident.get('worker_sha256'))
         and seal.get('input_identity_sha256') == json_sha(ident), 'view cache source recipe')
    records, files = seal['scene_records'], seal['files']
    need(tuple(item['scene'] for item in records) == SCENES, 'view cache scene order')
    required = {'runtime.json'} | {'views_' + s + '.npz' for s in SCENES} | {'commits/' + s + '.json' for s in SCENES}
    need(set(files) == required, 'view cache file inventory')
    verify_files(root, files)
    commits = {}
    for item, record in zip(plan['scenes'], records):
        scene, n = item['scene'], record['n_points']
        need(type(n) is int and n > 0 and record['path'] == 'views_' + scene + '.npz'
             and record['commit_path'] == 'commits/' + scene + '.json'
             and files[record['path']] == record['sha256'] and files[record['commit_path']] == record['commit_sha256'],
             'view cache scene binding')
        commit = checked_json(root, record['commit_path'], record['commit_sha256'])
        need(commit['scene'] == scene and commit['sha256'] == record['sha256'] and commit['n_points'] == n
             and commit.get('status') == 'committed' and commit.get('physical_room') == scene[:9]
             and commit.get('split') == 'val' and commit.get('labels_read') is False
             and commit.get('query_gt_loaded') is False and commit.get('fit_count') == 0
             and commit.get('coord_sha256') == item['geometry']['coord']['sha256']
             and valid_sha(commit.get('coord_float32_sha256')), 'view commit identity')
        for key in ('coord', 'color', 'normal'):
            need(commit['geometry_sha256_before'][key] == commit['geometry_sha256_after'][key]
                 == item['geometry'][key]['sha256'], 'view geometry identity: ' + key)
        need(set(commit['views']) == set(VIEWS), 'view commit inventory')
        for view, angle in zip(VIEWS, (0, .5)):
            details = commit['views'][view]
            timing, checks = details['extractor_timings'], details['extractor_checks']
            need(details['source_seed'] == 20261107 and details['angle_pi'] == angle
                 and details['scene_seed'] == int(json_sha([20261107, 'val', scene])[:8], 16)
                 and details['model_state_before'] == details['model_state_after'] == MODEL_SHA
                 and details['rng_backend_before'] == details['rng_backend_after']
                 and checks['same_forward'] is True and checks['query_gt_loaded'] is False
                 and checks['point_id_is_raw_row'] is True and checks['amp'] is False
                 and checks['original_mapping'] in ('inverse', 'identity') and details['coord_bitwise_equal'] is True
                 and checks['scene_seed'] == details['scene_seed'] and checks['raw_points'] == n
                 and checks['min_point_visits'] >= 1 and checks['max_point_visits'] >= checks['min_point_visits']
                 and type(details['peak_allocated_bytes']) is int and details['peak_allocated_bytes'] >= 0
                 and type(details['peak_reserved_bytes']) is int and details['peak_reserved_bytes'] >= details['peak_allocated_bytes']
                 and type(timing['fragments']) is int and timing['fragments'] > 0
                 and np.isfinite(timing['total_s']) and timing['total_s'] >= 0
                 and np.isfinite(details['wall_seconds']) and details['wall_seconds'] >= 0,
                 'view extraction checks: ' + view)
        commits[scene] = commit
    need(sha(Path(root) / 'cache_seal.json') == expected, 'view cache seal changed')
    return seal, commits


def load_npz_fields(root, name, digest, fields, selected=None):
    path = safe_path(root, name)
    need(sha(path) == digest, 'NPZ SHA before reading: ' + name)
    with np.load(path, allow_pickle=False) as data:
        need(set(data.files) == set(fields), 'NPZ field mismatch: ' + name)
        result = {key: data[key] for key in (selected or fields)}
    need(sha(path) == digest, 'NPZ SHA after reading: ' + name)
    for value in result.values():
        value.setflags(write=False)
    return result


def probability_gate(prob, n, shape):
    need(prob.dtype == np.float32 and prob.shape == shape and np.isfinite(prob).all()
         and np.all((prob >= 0) & (prob <= 1)), 'invalid view probability')
    need(np.allclose(prob.sum(axis=-1, dtype=np.float64), 1., rtol=0, atol=1e-5),
         'each view must be independently normalized')


def make_predictions(scene, ids, source, view, baseline):
    n = len(ids)
    need(n > 0 and ids.dtype == np.int64 and np.array_equal(ids, np.arange(n, dtype=np.int64)), 'original point IDs')
    probability_gate(source, n, (n, CLASSES))
    need(view['scene'].shape == () and view['scene'].dtype.kind == 'U' and str(view['scene']) == scene
         and view['point_id'].dtype == np.int64 and np.array_equal(view['point_id'], ids)
         and view['views'].dtype.kind == 'U' and view['views'].shape == (2,)
         and tuple(view['views']) == VIEWS, 'view point axis/scene/order mismatch')
    probability_gate(view['prob'], n, (2, n, CLASSES))
    need(baseline['scene'].shape == () and baseline['scene'].dtype.kind == 'U'
         and str(baseline['scene']) == scene and baseline['point_id'].dtype == np.int64
         and np.array_equal(baseline['point_id'], ids) and baseline['pred'].dtype == np.uint8
         and baseline['pred'].shape == (5, n) and np.all(baseline['pred'] < CLASSES)
         and baseline['branches'].dtype.kind == 'U' and baseline['branches'].shape == (5,)
         and tuple(baseline['branches']) == OLD_BRANCHES, 'baseline prediction schema')
    pred = np.empty((5, n), dtype=np.uint8)
    pred[0] = np.argmax(source, axis=1)
    need(np.array_equal(pred[0], baseline['pred'][0]), 'source argmax differs from sealed baseline')
    pred[1] = np.argmax(view['prob'][0], axis=1)
    pred[2] = np.argmax(view['prob'][1], axis=1)
    vote_seconds = {}
    for offset, branch in ((0, 'two0_vote'), (1, 'rotate_vote')):
        tick = time.perf_counter()
        for start in range(0, n, CHUNK):
            end = min(n, start + CHUNK)
            avg = 0.5 * (source[start:end].astype(np.float64) + view['prob'][offset, start:end].astype(np.float64))
            pred[3 + offset, start:end] = np.argmax(avg, axis=1)
        vote_seconds[branch] = time.perf_counter() - tick
    size = min(16, n)
    first = source[:size].astype(np.float64)
    sample_prob = np.stack((first, view['prob'][0, :size].astype(np.float64),
                            view['prob'][1, :size].astype(np.float64),
                            0.5 * (first + view['prob'][0, :size].astype(np.float64)),
                            0.5 * (first + view['prob'][1, :size].astype(np.float64))))
    need(np.array_equal(sample_prob.argmax(axis=2).astype(np.uint8), pred[:, :size]), 'sample vote mismatch')
    sample = dict(scene=np.asarray(scene), point_id=ids[:size].copy(), source0=source[:size].copy(),
                  new0=view['prob'][0, :size].copy(), new90=view['prob'][1, :size].copy(),
                  prob=sample_prob, branches=np.asarray(BRANCHES))
    return pred, sample, vote_seconds


def save_npz(path, **arrays):
    with Path(path).open('xb') as stream:
        np.savez(stream, **arrays)


def verify_inputs(args, source, views, baseline):
    need(sha(args.scene_plan) == PLAN_SHA and sha(args.protocol) == PROTOCOL_SHA
         and sha(__file__) == args.worker_sha256, 'fixed plan/protocol/worker changed')
    for root, name, digest, seal in ((args.source_cache_dir, 'cache_seal.json', SOURCE_CACHE_SHA, source),
                                      (args.view_cache_dir, 'cache_seal.json', args.view_cache_seal_sha256, views),
                                      (args.baseline_prediction_dir, 'prediction_seal.json', BASELINE_SHA, baseline)):
        need(sha(safe_path(root, name)) == digest, 'input seal changed')
        verify_files(root, seal['files'])
        need(sha(safe_path(root, name)) == digest, 'input seal changed')


def execute(args, out, started):
    need(args.protocol_sha256 == PROTOCOL_SHA and sha(args.protocol) == PROTOCOL_SHA, 'fixed protocol SHA mismatch')
    need(valid_sha(args.worker_sha256) and sha(__file__) == args.worker_sha256, 'worker SHA mismatch')
    plan = validate_plan(args.scene_plan, args.scene_plan_sha256)
    source = verify_source_cache(args.source_cache_dir, args.source_cache_seal_sha256, plan)
    views, commits = verify_view_cache(args.view_cache_dir, args.view_cache_seal_sha256, plan)
    baseline = verify_baseline(args.baseline_prediction_dir, args.baseline_seal_sha256)
    identity = dict(source_cache=SOURCE_CACHE_SHA, view_cache=args.view_cache_seal_sha256,
                    baseline_predictions=BASELINE_SHA, scene_plan=PLAN_SHA,
                    protocol=PROTOCOL_SHA, worker=args.worker_sha256)
    write_json(out / 'input_identity.json', dict(inputs=identity, source_seed=20261106, secondview_seed=20261107,
               fit_count=0, query_labels_read=False, raw_geometry_read=False))
    rows, costs = [], []
    for old, new, base in zip(source['scenes'], views['scene_records'], baseline['scene_predictions']):
        tick = time.perf_counter()
        scene, n = old['scene'], old['points']
        need(new['scene'] == base['scene'] == scene and new['n_points'] == base['n_points'] == n, 'point count identity')
        source_data = load_npz_fields(args.source_cache_dir, 'scenes/' + scene + '/query.npz', old['query_sha256'],
                                     ('point_id', 'coord', 'feat', 'prob'), ('point_id', 'prob'))
        view = load_npz_fields(args.view_cache_dir, new['path'], new['sha256'], ('scene', 'point_id', 'prob', 'views'))
        prior = load_npz_fields(args.baseline_prediction_dir, base['path'], base['sha256'],
                                ('scene', 'point_id', 'pred', 'branches'))
        read_seconds = time.perf_counter() - tick
        tick = time.perf_counter()
        pred, sample, vote_seconds = make_predictions(scene, source_data['point_id'], source_data['prob'], view, prior)
        compute_seconds = time.perf_counter() - tick
        tick = time.perf_counter()
        name = 'predictions_' + scene + '.npz'
        save_npz(out / name, scene=np.asarray(scene), point_id=source_data['point_id'].copy(),
                 pred=pred, branches=np.asarray(BRANCHES))
        save_npz(out / ('sample_' + scene + '.npz'), **sample)
        write_json(out / ('checks_' + scene + '.json'), dict(scene=scene, n_points=n,
                   source_matches_baseline=True, original_point_axis=True, independently_normalized_views=True,
                   equal_weight_float64=True, query_labels_read=False, fit_count=0))
        save_seconds = time.perf_counter() - tick
        rows.append(dict(scene=scene, n_points=n, path=name, sha256=sha(out / name)))
        details = commits[scene]['views']
        costs.append(dict(scene=scene, read_seconds=read_seconds, compute_seconds=compute_seconds,
                          vote_seconds=vote_seconds, save_seconds=save_seconds,
                          source_existing_timing=old['timing'], source_existing_wall_seconds=old['wall_seconds'],
                          repeat0=dict(extractor_timings=details['repeat0']['extractor_timings'],
                                       wall_seconds=details['repeat0']['wall_seconds'],
                                       peak_allocated_bytes=details['repeat0']['peak_allocated_bytes'],
                                       peak_reserved_bytes=details['repeat0']['peak_reserved_bytes']),
                          rotate90=dict(extractor_timings=details['rotate90']['extractor_timings'],
                                        wall_seconds=details['rotate90']['wall_seconds'],
                                        peak_allocated_bytes=details['rotate90']['peak_allocated_bytes'],
                                        peak_reserved_bytes=details['rotate90']['peak_reserved_bytes'])))
    need(len(rows) == len(SCENES), 'all predictions required before sealing')
    verify_inputs(args, source, views, baseline)
    cost = dict(scenes=costs, source_extraction_executed=False, fit_count=0,
                source_existing_extraction_seconds=146.363664, source_existing_cache_bytes=2576259648,
                full_ablation_source_passes=3, two_view_deployment_source_passes=2,
                cost_scope='measured cached input extraction costs plus current CPU read/vote/save; cold deployment unmeasured',
                cpu_threads=4, device='cpu', elapsed_before_seal_seconds=time.monotonic() - started)
    write_json(out / 'cost.json', cost)
    files = {p.name: sha(p) for p in sorted(out.iterdir()) if p.is_file()}
    need(time.monotonic() - started < INNER, 'vote budget exceeded before sealing')
    seal = dict(schema_version=1, status='sealed', stage='standard_two_view_voting_dev12',
                branches=list(BRANCHES), inputs=identity, files=files, scene_predictions=rows,
                query_labels_read=False, query_targets_read=False, evaluation_performed=False,
                formal_eligible=False, source_seed=20261106, secondview_seed=20261107)
    write_json(out / 'prediction_seal.json', seal)
    verify_files(out, files)
    need(all(files[row['path']] == row['sha256'] for row in rows), 'output scene binding')
    return dict(scene_count=len(rows), fit_count=0, prediction_seal_sha256=sha(out / 'prediction_seal.json'))


@contextmanager
def cpu_four():
    from threadpoolctl import threadpool_limits
    old = {key: os.environ.get(key) for key in THREAD_ENV}
    try:
        for key in THREAD_ENV:
            os.environ[key] = '4'
        with threadpool_limits(limits=4):
            yield
    finally:
        for key, value in old.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value


def parser():
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ('source-cache-dir', 'source-cache-seal-sha256', 'view-cache-dir', 'view-cache-seal-sha256',
                 'baseline-prediction-dir', 'baseline-seal-sha256', 'scene-plan', 'scene-plan-sha256',
                 'protocol', 'protocol-sha256', 'worker-sha256', 'out-dir'):
        ap.add_argument('--' + name, required=True)
    return ap


def main(argv=None):
    started = _ENTRY if argv is None else time.monotonic()
    args = parser().parse_args(argv)
    out = Path(args.out_dir).resolve()
    for value in (args.source_cache_dir, args.view_cache_dir, args.baseline_prediction_dir):
        root = Path(value).resolve()
        need(out != root and root not in out.parents and out not in root.parents, 'output must be separate from input directories')
    need(not out.exists(), 'fresh output directory required')
    out.mkdir(parents=True, exist_ok=False)
    expired = threading.Event()
    def expire():
        expired.set()
        import _thread
        _thread.interrupt_main()
    timer = threading.Timer(max(.001, INNER - (time.monotonic() - started)), expire)
    timer.daemon = True
    timer.start()
    error, result = None, {}
    try:
        with cpu_four():
            result = execute(args, out, started)
        if expired.is_set() or time.monotonic() - started >= INNER:
            raise TimeoutError('fixed 600-second vote budget exceeded')
    except BaseException as problem:
        error = TimeoutError('fixed 600-second vote budget exceeded') if expired.is_set() else problem
        error.__traceback__ = problem.__traceback__
    finally:
        timer.cancel()
    summary = dict(result, status='completed' if error is None else 'timeout' if isinstance(error, TimeoutError) else 'failed',
                   completed=error is None, decision='predictions_sealed' if error is None else 'stop',
                   elapsed_seconds=time.monotonic() - started, query_labels_read=False,
                   evaluation_performed=False, formal_eligible=False, method_success=False)
    if error is not None:
        summary['error'] = dict(type=type(error).__name__, message=str(error),
                                traceback=''.join(traceback.format_exception(type(error), error, error.__traceback__)))
    write_json(out / 'summary.json', summary)
    return 0 if error is None else 2 if isinstance(error, TimeoutError) else 1


if __name__ == '__main__':
    raise SystemExit(main())
