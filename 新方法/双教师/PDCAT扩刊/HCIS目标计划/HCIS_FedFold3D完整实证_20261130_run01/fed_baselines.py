"""CPU E2. Read hash-bound support only; fit/evaluate without a query or checkpoint.

CLI: python -I -B fed_baselines.py --history <sealed-work2-history> --out <prefix>
     python -I -B fed_baselines.py --bank <support.npz> --bank-sha256 <sha256>
       --dataset <name> --shot <int> --registration <int> --encoder-sha256 <sha256> --out <prefix>
     python -I -B fed_baselines.py --hop3d-root <sealed-run-root> --hop3d-key <sc200_k5_r1|all> --out <prefix>
The portable bank has features, labels, rooms, row_ids; optional source_prob.
An explicit --bank-sha256 attests the room IDs are physical and rows are authorized
support only. Labels are contiguous indices in the frozen model's output order.
"""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import struct
import sys
from time import perf_counter
import zipfile

if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for var in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[var] = '2'

import numpy as np


TOPOLOGIES = {'iid': None, 'dirichlet_b01': .1, 'dirichlet_b05': .5, 'one_room': None}
TOPO_SEED = 20261130
TEST_SEED, DEV_SEED = 20001130, 20001131
ROUND_GRID = (8, 24, 48)
PROX_GRID = (.01, .1)
LOCAL_STEPS = 8
RIDGE_REL = .01
LOCAL_RIDGE_GRID = (.001, .01, .1)
ALPHA = .4
HOP_ALPHA_GRID = (0., .1, .2, .4, .6, .8, 1.)
HOP_REPORT = 'reports/support_banks_all20_verified_a1.json'
HOP_REPORT_SHA = '9ab2bd0e0776ca3d4c6942eba38386b8cb2395d3a1890e8804cab858091d0d67'
HOP_DATASETS = {'sc200': ('ScanNet200', 'ScanNet200', 57), 'scpp': ('ScanNet++', 'ScanNetpp', 30)}
HOP_SOURCE = 'HOP3D_same_protocol_reproduction'
HOP_KEYS = tuple(f'{ds}_k5_r{r}' for r in range(1, 6) for ds in HOP_DATASETS)
MAX_BYTES, MAX_ROWS = 128 * 1024**2, 30000
SUPPORT = '20261107_native_semantics_n7/source_cache_attempt1/'
MEMORY = '20261106_selective_d1/bank_snapshot/'
SELECT = '20261108_score_calibration/select_attempt1/'
ARCHIVE = {
    'cache': 'b3de2cce3dc5998c33d0533ec2efc82a3713d3d369aae4c2a3c97533a7ca3018',
    'select': '0c8cc2006b69e4aebb93a47236bf81a2c794219b553453c5df811d4fc630a5da',
    'checkpoint': '9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65',
    'state': 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b',
    'readout': '66baa475ed1ad7cb6599438306dbb97b0485f4f4b9fac5ab463ca1b37f7c2044',
}
DUAL_SOURCE = 'DualTeacher_frozen_student'
DUAL_ARCHIVES = {
    2: ('20261108_regis2_validation/support_full_attempt1_fetch1/artifacts', 7177,
        '923faa4176cae35d4dd54b3696897873333b0445af26b095f097a367f6151ac5'),
    3: ('20261108_regis345_validation/regis3_support_full_attempt1_fetch1/artifacts', 7200,
        '674d96014ecd2dd0eef43272827a2bba3b99ff23de97ba0baad33f673f1e9e8d'),
    4: ('20261108_regis345_validation/regis4_support_full_attempt1_fetch1/artifacts', 7109,
        'f60c9785cc8fb87dcfa9cece5075d7f3cf1b78c54248100c919ff58805e68570'),
    5: ('20261108_regis345_validation/regis5_support_full_attempt1_fetch1/artifacts', 7155,
        'a496532bcad0ad73c8dff8ec472e4c0eb7eb062f41ae0ccbd7c28f323c6b4bf9'),
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def stream_sha(stream):
    h = hashlib.sha256()
    for chunk in iter(lambda: stream.read(1024**2), b''):
        h.update(chunk)
    return h.hexdigest()


def file_sha(path):
    with path.open('rb') as stream:
        return stream_sha(stream)


def array_sha(array, dtype):
    return hashlib.sha256(np.ascontiguousarray(array, dtype=dtype)).hexdigest()


def bound_json(root, relative, digest):
    path = member(root, relative)
    raw = path.read_bytes()
    require(hashlib.sha256(raw).hexdigest() == digest, f'unbound JSON: {path.name}')
    return json.loads(raw)


def member(root, relative):
    path = root / relative
    require(path.resolve(strict=True) == path and path.is_relative_to(root), f'unsafe input: {path}')
    return path


def support_arrays(path, digest, known_members, selected=None, optional=()):
    """Reject unexpected members before loading; never deserialize pickle."""
    require(isinstance(digest, str) and re.fullmatch('[0-9a-f]{64}', digest), 'expected support SHA-256')
    require(path.is_file() and path.suffix == '.npz' and path.stat().st_size <= MAX_BYTES, 'invalid support NPZ')
    with path.open('rb') as stream:
        with zipfile.ZipFile(stream) as z:
            infos = z.infolist()
            names = set(z.namelist())
            mandatory = {k + '.npy' for k in known_members}
            allowed = mandatory | {k + '.npy' for k in optional}
            require(len(infos) == len(names) and mandatory <= names <= allowed, 'not the authorized support schema')
            require(sum(item.file_size for item in infos) <= MAX_BYTES, 'oversized support archive')
            take = tuple(selected) if selected is not None else tuple(sorted(n[:-4] for n in names))
            for k in take:
                item = z.getinfo(k + '.npy')
                with z.open(item) as f:
                    version = np.lib.format.read_magic(f)
                    read = {(1, 0): np.lib.format.read_array_header_1_0,
                            (2, 0): np.lib.format.read_array_header_2_0}.get(version)
                    require(read is not None, 'unsupported NPY version')
                    shape, _, dtype = read(f, max_header_size=4096)
                    require(dtype.kind in 'fiuUS' and not dtype.hasobject and dtype.itemsize > 0
                            and f.tell() + math.prod(shape) * dtype.itemsize == item.file_size,
                            'invalid support array header')
        stream.seek(0)
        require(stream_sha(stream) == digest, 'input SHA-256 mismatch')
        stream.seek(0)
        with np.load(stream, allow_pickle=False, max_header_size=4096) as z:
            data = {k: z[k] for k in take}
        stream.seek(0)
        require(stream_sha(stream) == digest, 'input changed during read')
    return data, {'file': str(path), 'sha256': digest, 'arrays_read': list(take)}


def sealed_snapshot(root):
    cache = bound_json(root, SUPPORT + 'cache_seal.json', ARCHIVE['cache'])
    seal = bound_json(root, SELECT + 'selection_seal.json', ARCHIVE['select'])
    require(cache['status'] == 'sealed' and cache['complete_source_support'] is True
            and seal['status'] == 'sealed' and seal['stage'] == 'select'
            and seal['query_labels_read'] is False
            and cache['files']['source_support.npz'] == seal['inputs']['source_support'], 'incompatible support seals')
    state = bound_json(root, SUPPORT + 'model_state.json', cache['files']['model_state.json'])
    ident = bound_json(root, SUPPORT + 'input_identity.json', cache['files']['input_identity.json'])
    require(state['before'] == state['after'] == ARCHIVE['state'] and state['parameters_and_buffers_unchanged'] is True
            and [v for k, v in ident['input_sha256'].items() if k.endswith('/regis1_model_last.pth')]
            == [ARCHIVE['checkpoint']], 'frozen encoder binding failed')
    ref_config = bound_json(root, SELECT + 'selection.json', seal['files']['selection.json'])['variants']['linear']
    arms = ('linear', 'random_linear', 'random_relu')
    roles = {
        'source': (SUPPORT + 'source_support.npz', seal['inputs']['source_support'],
                   ('row_index', 'scene', 'point_id', 'coord', 'prob', 'feat'),
                   ('row_index', 'scene', 'point_id', 'prob', 'feat')),
        'memory': (MEMORY + 'control_memory.npz', seal['inputs']['bank'],
                   ('feat', 'coord', 'label', 'patch', 'scene', 'point_id'), ('feat', 'label', 'scene', 'point_id')),
        'oof': (SELECT + 'support_oof.npz', seal['files']['support_oof.npz'],
                ('row_index', 'scene', 'point_id', 'room', 'label', 'weight', 'source_prob') +
                tuple(f'{a}_{k}' for a in arms for k in ('score_l0p01', 'score_l0p1', 'score_l1', 'prob')),
                ('row_index', 'scene', 'point_id', 'room', 'label', 'weight', 'source_prob')),
        'reference': (SELECT + 'models.npz', seal['files']['models.npz'],
                      ('W', 'zero_B', 'zero_lambda_abs', 'zero_residual') +
                      tuple(f'{a}_{k}' for a in arms for k in ('B', 'fitted', 'lambda_abs', 'residual')), ('linear_B',)),
    }
    acc, records = {}, {}
    for role, (path, digest, names, selected) in roles.items():
        acc[role], records[role] = support_arrays(member(root, path), digest, names, selected)
    s, b, o = (acc[k] for k in ('source', 'memory', 'oof'))
    scenes = s['scene'].tolist()
    y, rooms, x = b['label'], o['room'], s['feat']
    manifest = bound_json(root, MEMORY + 'manifest.json', seal['inputs']['bank_manifest'])
    whitelist = manifest['allowed_labels_by_scene']
    require(x.shape == (7135, 256) and np.array_equal(s['row_index'], np.arange(7135))
            and len(set(zip(scenes, s['point_id'].tolist()))) == 7135 and (s['point_id'] >= 0).all()
            and all(np.array_equal(s[k], b[k]) for k in ('feat', 'scene', 'point_id'))
            and all(np.array_equal(s[k], o[k]) for k in ('row_index', 'scene', 'point_id'))
            and np.array_equal(s['prob'], o['source_prob']) and np.array_equal(y, o['label'])
            and len(set(scenes)) == 237 and len(np.unique(rooms)) == 191
            and np.array_equal(rooms, [name[:9] for name in scenes])
            and all(int(c) in whitelist[scene] for c, scene in zip(y, scenes)), 'support row/room/whitelist check failed')
    w = acc['reference']['linear_B']
    require(w.shape == (256, 57) and w.dtype == np.float64 and array_sha(w, '<f8') == ARCHIVE['readout']
            and float(ref_config['lambda_rel']) == RIDGE_REL, 'wrong sealed readout')
    identity = {'dataset': 'ScanNet200', 'shot': 5, 'registration': 1, 'kind': 'real_authorized_sealed_support',
                'input_feature_bytes': x.nbytes, 'archive_sha256': ARCHIVE,
                'whitelist_sha256': seal['inputs']['bank_manifest'], 'files': records,
                'encoder_sha256': ARCHIVE['checkpoint'], 'room_definition': 'first 9 chars of sealed ScanNet scene ID',
                'scans': 237, 'row_alignment_and_whitelist_verified': True}
    bank = dict(features=x, labels=y, rooms=rooms, row_ids=s['row_index'], source_prob=s['prob'])
    return bank, identity, (w, o['weight'], float(ref_config['temperature']), float(ref_config['alpha']))


def hop3d_report(root):
    report = bound_json(root, HOP_REPORT, HOP_REPORT_SHA)
    require(report['status'] == 'complete' and report['keys'] == len(report['rows']) == 20
            and report['query_gt_read'] is False and report['temperature_alpha_must_be_reselected'] is True,
            'unexpected HOP3D verification report')
    by_key = {row['key']: row for row in report['rows']}
    require(len(by_key) == 20 and set(HOP_KEYS) <= set(by_key), 'missing or duplicate k5 verification record')
    return by_key


def hop3d_snapshot(root, key, row):
    ds, _, rs = key.split('_')
    dataset, dataset_in_seal, k = HOP_DATASETS[ds]
    registration = int(rs[1:])
    require(key in HOP_KEYS and row['key'] == key and row['query_gt_read'] is False
            and row['finite_features'] is True and row['class_coverage'] == k
            and row['duplicate_scene_point'] == row['duplicate_scene_point_label'] == 0, 'unverified HOP3D bank')
    bank_root = member(root, f'runs/{key}_support_s20261106_a1')
    seal = bound_json(bank_root, 'seal.json', row['seal_sha256'])
    files, inputs, source = (seal[t] for t in ('files', 'inputs', 'extra'))
    require(seal['status'] == 'complete' and seal['stage'] == 'support' and seal['key'] == inputs['key'] == key
            and seal['seed'] == 20261106 and inputs['dataset'] == ds and inputs['shot'] == 5
            and inputs['regis'] == registration and files['bank.npz'] == row['bank_sha256']
            and source['source_model'] == HOP_SOURCE and source['dual_teacher_checkpoint_reuse'] is False
            and source['checkpoint_sha256'] == inputs['checkpoint_sha256'], 'HOP3D seal identity mismatch')
    ident = bound_json(bank_root, 'identity.json', files['identity.json'])
    require(ident['inputs'] == inputs and ident['seed'] == seal['seed']
            and ident['model_state_sha256'] == source['model_state_sha256'], 'HOP3D frozen identity mismatch')
    manifest = bound_json(bank_root, 'support_manifest.json', files['support_manifest.json'])
    plan = bound_json(bank_root, 'plan.json', files['plan.json'])
    require(plan['split'] == 'train' and plan['shot'] == 5 and plan['regis'] == registration
            and plan['num_classes'] == k and plan['num_base'] == 12 and plan['seed'] == seal['seed']
            and manifest['mode'] == 'full' and manifest['same_pass_checked'] is True
            and manifest['plan_sha256'] == plan['plan_sha256'], 'not a full authorized training support plan')
    records = {v['scene']: v for v in manifest['scenes']}
    allowed, parent = plan['allowed_by_scene'], plan['scene_parents']
    require(len(records) == len(manifest['scenes']) and set(records) <= set(plan['scenes']), 'bad scene manifest')
    checked = {}
    for scene, record in records.items():
        checks = record['checks']
        require(checks['dataset'] == dataset_in_seal and checks['class_order'] == 'base_first'
                and checks['query_gt_loaded'] is False and checks['support_train_exposure'] is True
                and checks['point_id_is_raw_row'] is True and checks['same_forward'] is True
                and checks['feature_dim'] == 256 and record['same_pass_checked'] is True
                and set(record['allowed_classes']) == set(allowed[scene]) and record['room'] == parent[scene],
                'unauthorized scene, label order or physical room')
        checked[scene] = (record['room'], record['raw_points'], set(record['allowed_classes']))
    arrays, artifact = support_arrays(member(bank_root, 'bank.npz'), row['bank_sha256'],
                                      ('scene', 'point_id', 'coord', 'feat', 'label', 'room', 'p0'),
                                      ('scene', 'point_id', 'feat', 'label', 'room', 'p0'))
    n = row['n']
    x, y = arrays['feat'], arrays['label']
    require(x.shape == (n, 256) and arrays['p0'].shape == (n, k)
            and all(arrays[t].shape == (n,) for t in ('label', 'point_id', 'scene', 'room'))
            and y.dtype.kind in 'iu' and arrays['point_id'].dtype.kind in 'iu'
            and arrays['scene'].dtype.kind in 'US' and arrays['room'].dtype.kind in 'US'
            and np.array_equal(np.unique(y), np.arange(k)), 'HOP3D bank dimensions or class order mismatch')
    scenes, rooms = (arrays[t].astype(str) for t in ('scene', 'room'))
    points = arrays['point_id'].tolist()
    require(len(set(zip(scenes.tolist(), points))) == n and len(np.unique(rooms)) == row['physical_groups']
            and np.array_equal(np.bincount(y.astype(np.int64), minlength=k), row['per_class_points'])
            and (row['expected_geometry_only_n'] is None or n == row['expected_geometry_only_n']),
            'HOP3D support verification counts do not match')
    query_parents = set(plan['query_parents'])
    counts = {}
    for scene, room, point, c in zip(scenes.tolist(), rooms.tolist(), points, y.tolist()):
        physical_room, npoints, whitelist = checked[scene]
        require(room == physical_room and room not in query_parents and 0 <= point < npoints and c in whitelist,
                'support row fails training whitelist or physical-room check')
        counts[(scene, c)] = counts.get((scene, c), 0) + 1
    expected = {(scene, int(c)): v['unique_points'] for scene, record in records.items()
                for c, v in record['coverage'].items() if v['unique_points'] > 0}
    require(counts == expected, 'HOP3D support scene/class counts differ from seal')
    identity = {'kind': 'real_authorized_sealed_hop3d_support', 'dataset': dataset, 'dataset_key': ds,
                'shot': 5, 'registration': registration, 'source_model': HOP_SOURCE,
                'encoder_sha256': inputs['checkpoint_sha256'], 'model_state_sha256': ident['model_state_sha256'],
                'native_base_classes': plan['num_base'], 'class_order': 'base_first_native_local_indices',
                'row_alignment_and_whitelist_verified': True, 'role': 'train_support',
                'room_definition': 'sealed physical parent, not individual scan', 'scans': len(np.unique(scenes)),
                'input_feature_bytes': x.nbytes, 'support_npz': artifact, 'seal_sha256': row['seal_sha256'],
                'verified_report_sha256': HOP_REPORT_SHA, 'identity_sha256': files['identity.json'],
                'support_manifest_sha256': files['support_manifest.json'], 'plan_sha256': files['plan.json']}
    return dict(features=x, labels=y, rooms=rooms, row_ids=np.arange(n), source_prob=arrays['p0']), identity, None


def same_bytes(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and a.tobytes(order='C') == b.tobytes(order='C')


def dual_teacher_snapshot(history, registration):
    relative, n, seal_sha = DUAL_ARCHIVES[registration]
    root = member(history, relative)
    seal = bound_json(root, 'support_seal.json', seal_sha)
    require(seal['status'] == 'sealed' and seal['stage'] == 'full' and seal['query_labels_read'] is False
            and seal['same_pass'] is True, 'dual-teacher archive is not a full split-safe support run')
    inputs, files = seal['inputs'], seal['files']
    ident = bound_json(root, 'input_identity.json', files['input_identity.json'])
    state = ident['model_state_sha256']
    require(ident['inputs'] == inputs and ident['regis'] == registration and ident['shot'] == 5
            and ident['seed'] == 20261106 and ident['support_labels_authorized'] is True
            and ident['query_labels_read'] is False and ident['same_pass'] is True
            and ident['source_model_update_count'] == 0, 'dual-teacher support identity mismatch')
    manifest = bound_json(root, 'manifest.json', files['manifest.json'])
    require(manifest['status'] == 'completed' and manifest['stage'] == 'full' and manifest['dataset'] == 'ScanNet200'
            and manifest['regis'] == registration and manifest['shot'] == 5 and manifest['seed'] == ident['seed']
            and manifest['num_classes'] == 57 and manifest['num_base'] == 12 and manifest['control_nodes'] == n
            and manifest['source_checkpoint_sha256'] == inputs['checkpoint']
            and manifest['registration_sha256'] == inputs['registration']
            and manifest['source_model_state_sha256'] == state and manifest['same_pass'] is True
            and manifest['query_gt_used'] is False and manifest['full_class_room_check_passed'] is True
            and not manifest['support_validation_physical_room_overlap']
            and not manifest['train_validation_physical_room_overlap'], 'dual-teacher support manifest identity mismatch')
    whitelists = manifest['allowed_labels_by_scene']
    checked = {}
    for record in manifest['scene_records']:
        scene, room, ch = record['scene'], record['physical_room'], record['checks']
        require(scene not in checked and room == scene[:9] and scene in whitelists
                and ch['query_gt_loaded'] is False and ch['support_train_exposure'] is True
                and ch['same_forward'] is True and ch['point_id_is_raw_row'] is True
                and ch['class_order'] == 'base_first' and ch['feature_dim'] == 256
                and record['model_sha_before'] == record['model_sha_after'] == state,
                'dual-teacher scene record mismatch')
        checked[scene] = (room, ch['raw_points'], set(whitelists[scene]))
    require(set(checked) == set(whitelists), 'dual-teacher scene whitelist is incomplete')
    source_path, memory_path = 'source_support.npz', 'control_memory.npz'
    shared = ('scene', 'point_id', 'coord', 'feat')
    s, sr = support_arrays(member(root, source_path), files[source_path], ('row_index', 'prob') + shared)
    b, br = support_arrays(member(root, memory_path), files[memory_path], ('label', 'patch') + shared, ('label',) + shared)
    x, y = s['feat'], b['label']
    require(x.shape == (n, 256) and y.shape == (n,) and y.dtype == np.int32 and s['prob'].shape == (n, 57)
            and s['row_index'].dtype.kind in 'iu' and np.array_equal(s['row_index'], np.arange(n))
            and all(same_bytes(s[k], b[k]) for k in shared), 'dual-teacher label and frozen rows are not byte-aligned')
    scenes, points = s['scene'].tolist(), s['point_id'].tolist()
    require(len(set(zip(scenes, points))) == n and np.array_equal(np.unique(y), np.arange(57)), 'duplicate row or missing class')
    rooms = []
    for scene, point, c in zip(scenes, points, y.tolist()):
        room, raw_count, allowed = checked[scene]
        require(0 <= point < raw_count and c in allowed, 'unauthorized dual-teacher support row')
        rooms.append(room)
    rooms = np.asarray(rooms)
    _, cnt = counts_by_room(y, rooms, 57)
    require(all(cnt[:, c].sum() == manifest['per_class_counts'][str(c)] and
                np.count_nonzero(cnt[:, c]) == manifest['physical_room_counts_by_class'][str(c)] for c in range(57)),
            'dual-teacher class/room counts differ from sealed manifest')
    identity = {'kind': 'real_authorized_sealed_dualteacher_support', 'dataset': 'ScanNet200', 'shot': 5,
                'registration': registration, 'source_model': DUAL_SOURCE, 'encoder_sha256': inputs['checkpoint'],
                'model_state_sha256': state, 'native_base_classes': 12, 'class_order': 'base_first_native_local_indices',
                'row_alignment_and_whitelist_verified': True, 'role': 'train_support', 'scans': len(set(scenes)),
                'room_definition': 'sealed physical_room, not individual scan', 'input_feature_bytes': x.nbytes,
                'files': {'source': sr, 'labeled_memory': br}, 'seal_sha256': seal_sha,
                'whitelist_sha256': files['manifest.json'], 'identity_sha256': files['input_identity.json']}
    return dict(features=x, labels=y, rooms=rooms, row_ids=s['row_index'], source_prob=s['prob']), identity, None


def load_input(args):
    if args.history:
        require(not any(x is not None for x in (args.dataset, args.shot, args.registration,
                                               args.bank_sha256, args.encoder_sha256)), 'sealed identity is fixed')
        return sealed_snapshot(args.history.resolve(strict=True))
    require(args.dataset and args.shot and args.shot > 0 and args.registration and args.registration > 0
            and args.encoder_sha256 and re.fullmatch('[0-9a-f]{64}', args.encoder_sha256),
            'general banks require dataset, shot, registration, and encoder SHA-256')
    bank, record = support_arrays(args.bank.resolve(strict=True), args.bank_sha256,
                                  ('features', 'labels', 'rooms', 'row_ids'), optional=('source_prob',))
    return bank, {'kind': 'caller_attested_physical_rooms_authorized_support_only', 'dataset': args.dataset,
                  'shot': args.shot, 'registration': args.registration, 'encoder_sha256': args.encoder_sha256,
                  'input_feature_bytes': bank['features'].nbytes, 'support_npz': record}, None


def validate(bank):
    x, y, rooms, ids = (bank[k] for k in ('features', 'labels', 'rooms', 'row_ids'))
    require(x.ndim == 2 and 0 < len(x) <= MAX_ROWS and 0 < x.shape[1] <= 512 and x.dtype.kind == 'f',
            'invalid frozen feature matrix')
    n = len(x)
    require(y.shape == (n,) and y.dtype.kind in 'iu', 'bad class labels')
    classes = np.unique(y)
    require(1 < len(classes) <= 512 and np.array_equal(classes, np.arange(len(classes))), 'class IDs must be 0..K-1')
    for a in (rooms, ids):
        require(a.shape == (n,) and a.dtype.kind in 'iuUS', 'unaligned or invalid room/row ID')
        require(np.all(a >= 0) if a.dtype.kind in 'iu' else
                np.all(np.char.str_len(np.char.strip(a)) > 0), 'empty room or row ID')
    require(len(np.unique(ids)) == n, 'support row IDs must be unique')
    x, y = np.ascontiguousarray(x, dtype=np.float64), y.astype(np.int64)
    row_norm = np.linalg.norm(x, axis=1)
    require(np.isfinite(row_norm).all() and (row_norm > 0).all(), 'invalid frozen features')
    p0 = bank.get('source_prob')
    if p0 is not None:
        require(p0.dtype.kind == 'f' and p0.shape == (n, len(classes)), 'source class order/shape mismatch')
        p0 = normalized_prob(p0)
    return x, y, rooms, p0, len(classes)


def normalized_prob(p):
    p = np.asarray(p, dtype=np.float64)
    mass = p.sum(axis=1, keepdims=True)
    require(np.isfinite(p).all() and (p >= 0).all() and np.allclose(mass, 1, rtol=0, atol=1e-4),
            'source probabilities must be normalized and valid')
    return p / mass


def counts_by_room(y, rooms, k):
    r, ix = np.unique(rooms, return_inverse=True)
    counts = np.zeros((len(r), k), dtype=np.int64)
    np.add.at(counts, (ix, y), 1)
    return ix, counts


def split_rooms(y, rooms, k, seed, cap_min):
    """Greedy seeded whole-room hold-out; never fall back to row leakage."""
    ix, counts = counts_by_room(y, rooms, k)
    rc = np.count_nonzero(counts, axis=0)
    floor = np.minimum(rc, cap_min)
    train_room = np.ones(len(counts), dtype=bool)
    total = 0
    for r in np.random.default_rng(seed).permutation(len(counts)):
        update = rc - (counts[r] > 0)
        if np.all(update >= floor):
            train_room[r], rc = False, update
            total += counts[r].sum()
            if total >= math.ceil(.2 * len(y)):
                break
    fit = train_room[ix]
    require(fit.any() and not fit.all(), 'no room-disjoint support dev/evaluation split available')
    return fit


def partition(y, rooms, k, topology, sites):
    ix, counts = counts_by_room(y, rooms, k)
    n = len(counts)
    beta = TOPOLOGIES[topology]
    rng = np.random.default_rng(TOPO_SEED)
    actual = n if topology == 'one_room' else min(sites, n)
    require(actual >= 2, 'at least two fit rooms/sites required')
    retries = 0
    if topology == 'one_room':
        assignment = np.arange(n)
    elif topology == 'iid':
        assignment = np.empty(n, dtype=np.int64)
        assignment[rng.permutation(n)] = np.arange(n) % actual
    else:
        dom = counts.argmax(axis=1)
        for retries in range(2048):
            probs = rng.dirichlet(np.full(actual, beta), size=k)
            assignment = np.array([rng.choice(actual, p=probs[c]) for c in dom], dtype=np.int64)
            if len(np.unique(assignment)) == actual:
                break
        else:
            raise ValueError('conditioned Dirichlet draw failed; use fewer --sites')
    site_count = np.zeros((actual, k), dtype=np.int64)
    np.add.at(site_count, assignment, counts)
    nsite = site_count.sum(axis=1)
    dist = site_count / nsite[:, None]
    global_p = site_count.sum(axis=0) / len(y)
    tv = np.abs(dist - global_p).sum(axis=1) / 2
    info = {'simulated_sites': actual, 'dirichlet_beta': beta, 'empty_draws_rejected': retries,
            'room_splits': 0, 'room_to_site_sha256_sorted_physical_room_order': array_sha(assignment, '<i8'),
            'rooms_min_median_max': spread(np.bincount(assignment)), 'rows_min_median_max': spread(nsite),
            'classes_min_median_max': spread(np.count_nonzero(site_count, axis=1)),
            'mean_client_total_variation_from_global': float(tv.mean()),
            'point_weighted_client_total_variation_from_global': float(tv @ nsite / len(y)),
            'client_counts': [{'site_index': j, 'rows': int(nsite[j]),
                               'rooms': int(np.count_nonzero(assignment == j)),
                               'classes': int(np.count_nonzero(site_count[j]))} for j in range(actual)]}
    by_row = assignment[ix]
    return [np.flatnonzero(by_row == s) for s in range(actual)], info


def spread(x):
    return [int(np.min(x)), float(np.median(x)), int(np.max(x))]


def gram(x, target, weight):
    xw = x * weight[:, None]
    return x.T @ xw, xw.T @ target


def ridge_solve(g, h, rel):
    ridge = float(rel * np.trace(g) / g.shape[0])
    require(ridge > 0 and np.isfinite(ridge), 'invalid ridge')
    a = g + np.eye(len(g)) * ridge
    w = np.linalg.solve(a, h)
    err = float(np.linalg.norm(a @ w - h) / max(np.linalg.norm(h), 1e-30))
    require(np.isfinite(w).all() and err <= 1e-8, 'ridge solve residual failed')
    return w, {'lambda_actual': ridge, 'solver_rel_residual': err}


def oracle(x, y, rooms, k):
    ix, cnt = counts_by_room(y, rooms, k)
    rc = np.count_nonzero(cnt, axis=0)
    require((rc > 0).all(), 'fit split dropped a class')
    weight = 1. / (k * rc[y] * cnt[ix, y])
    require(abs(float(weight.sum()) - 1.) < 1e-12, 'invalid SGCA weighting mass')
    g, h = gram(x, np.eye(k)[y], weight)
    w, fit = ridge_solve(g, h, RIDGE_REL)
    return (g, h, w), weight, rc, fit


def delta(a, b):
    e = a - b
    return {'max_abs': float(np.max(np.abs(e))), 'fro_relative': float(np.linalg.norm(e) /
                                                                     max(np.linalg.norm(a), 1e-30))}


class Traffic:
    """Actual economic application payload, counted after serialization, no network I/O."""

    def __init__(self, sites, enabled=True):
        self.sites, self.enabled, self.entries = sites, enabled, {}

    def record(self, phase, direction, payload, recipients=1):
        if self.enabled:
            key = (phase, direction)
            if key not in self.entries:
                self.entries[key] = [0, 0, 0, len(payload), len(payload), hashlib.sha256()]
            e = self.entries[key]
            n = len(payload)
            e[0] += 1
            e[1] += n
            e[2] += n * recipients
            e[3], e[4] = min(e[3], n), max(e[4], n)
            e[5].update(struct.pack('<Q', n))
            e[5].update(payload)
        return payload

    def summary(self, rounds):
        parts = {phase: {} for phase, _ in self.entries}
        for (phase, direction), (n, logical, unicast, lo, hi, digest) in self.entries.items():
            parts[phase][direction] = dict(messages=n, bytes_logical=logical, bytes_if_unicast=unicast,
                                           min_message_bytes=lo, max_message_bytes=hi,
                                           sha256_of_length_framed_messages=digest.hexdigest())
        fit = [v for (f, _), v in self.entries.items() if f != 'final_readout_delivery']
        up = sum(v[1] for (f, d), v in self.entries.items() if f != 'final_readout_delivery' and d == 'uplink')
        down = [sum(v[i] for (f, d), v in self.entries.items()
                    if f != 'final_readout_delivery' and d == 'downlink') for i in (1, 2)]
        delivery = self.entries.get(('final_readout_delivery', 'downlink'), [0, 0, 0])
        require(sum(v[1] for v in fit) == up + down[0], 'traffic accounting mismatch')
        return {'fit_rounds': rounds, 'stages': parts, 'fit_uplink_bytes': up,
                'fit_downlink_logical_bytes': down[0], 'fit_downlink_unicast_bytes': down[1],
                'fit_total_logical_bytes': up + down[0], 'fit_total_unicast_bytes': up + down[1],
                'optional_final_delivery_downlink_logical_bytes': delivery[1],
                'optional_final_delivery_downlink_unicast_bytes': delivery[2]}


def le(a, dtype):
    return np.asarray(a, dtype=dtype, order='C').tobytes()


def floats(msg, tag, dtype, n):
    dt = np.dtype(dtype)
    require(msg[:4] == tag and len(msg) == 4 + n * dt.itemsize, 'malformed floating payload')
    return np.frombuffer(msg, dtype=dt, offset=4)


def sgca_fed(x, y, rooms, rc, site, reference, traffic):
    k, d = len(rc), x.shape[1]
    tri = np.triu_indices(d)
    counts = [counts_by_room(y[s], rooms[s], k) for s in site]
    single = all(len(c) == 1 for _, c in counts)
    public = np.zeros(k, dtype=np.int64)
    for _, c in counts:
        presence = np.count_nonzero(c, axis=0)
        if single:
            msg = traffic.record('room_count_preflight', 'uplink', b'MSK1' +
                                 np.packbits(presence, bitorder='little').tobytes())
            require(msg[:4] == b'MSK1' and len(msg) == 4 + (k + 7) // 8, 'malformed mask')
            public += np.unpackbits(np.frombuffer(msg[4:], dtype='u1'), bitorder='little')[:k]
        else:
            msg = traffic.record('room_count_preflight', 'uplink', b'CNT1' + le(presence, '<u4'))
            require(msg[:4] == b'CNT1' and len(msg) == 4 + 4 * k, 'malformed counts')
            public += np.frombuffer(msg, dtype='<u4', offset=4)
    msg = traffic.record('room_count_preflight', 'downlink', b'NRC1' + le(public, '<u4'), len(site))
    require(msg[:4] == b'NRC1' and len(msg) == 4 + 4 * k, 'malformed global counts')
    public = np.frombuffer(msg, dtype='<u4', offset=4).astype(np.int64)
    require(np.array_equal(public, rc), 'topology changed class-physical-room counts')
    g, h = np.zeros((d, d)), np.zeros((d, k))
    weight = np.empty(len(y))
    eye = np.eye(k)
    for rows, (ix, c) in zip(site, counts):
        t = y[rows]
        weight[rows] = 1. / (k * public[t] * c[ix, t])
        gs, hs = gram(x[rows], eye[t], weight[rows])
        msg = traffic.record('compact_sufficient_statistics', 'uplink', b'CMP1' + le(gs[tri], '<f8') + le(hs, '<f8'))
        a = floats(msg, b'CMP1', '<f8', len(tri[0]) + d * k)
        g[tri] += a[:len(tri[0])]
        h += a[len(tri[0]):].reshape(d, k)
    g[(tri[1], tri[0])] = g[tri]
    w, fit = ridge_solve(g, h, RIDGE_REL)
    diff = {m: delta(a, b) for m, a, b in zip(('G', 'H', 'W'), reference, (g, h, w))}
    require(all(v['fro_relative'] < 1e-10 for v in diff.values()), 'topology changed SGCA objective or solution')
    return w, weight, {'central_delta': diff, 'count_format': 'bitmask' if single else 'dense_uint32', **fit}


def training_clients(x, y, k, site):
    """Cache exact eigenspaces to replay E full-batch GD steps without E GEMMs."""
    dst = []
    eye = np.eye(k)
    for s in site:
        v = x[s]
        u, singular, vt = np.linalg.svd(v, full_matrices=False)
        eig = singular**2 / len(s)
        rhs = (u.T @ eye[y[s]]) * (singular / len(s))[:, None]
        dst.append((len(s), eig, vt, rhs))
    return dst


def affine_local_step(clients, ridge, prox, lr):
    decay = (1. - lr * (ridge + prox)) ** LOCAL_STEPS
    step0 = 1. - ridge / (ridge + prox) * (1. - decay)
    dst = []
    for n, eig, vt, b in clients:
        a = eig + ridge + prox
        r = (1. - lr * a) ** LOCAL_STEPS
        gain = (1. - r) / a
        coeff = 1. - (eig + ridge) * gain - step0
        base = vt.T @ (b * gain[:, None])
        dst.append((n, vt.T * coeff, vt, base))
    return step0, dst


def model_setup(clients, prox_rel, traffic):
    n, mass, vmax = 0, 0., 0.
    d = clients[0][2].shape[1]
    for ns, e, _, _ in clients:
        p = traffic.record('optimizer_setup', 'uplink', struct.pack('<4sQdd', b'OPT1', ns, float(e.sum()), float(e[0])))
        mark, ni, trace_i, max_i = struct.unpack('<4sQdd', p)
        require(mark == b'OPT1' and ni > 0 and trace_i > 0 and max_i > 0, 'malformed optimizer setup')
        n, mass, vmax = n + ni, mass + ni * trace_i, max(vmax, max_i)
    ridge, prox = RIDGE_REL * mass / (n * d), prox_rel * vmax
    lr = 1.5 / (vmax + ridge + prox)
    p = traffic.record('optimizer_setup', 'downlink', struct.pack('<4sddd', b'OPD1', ridge, prox, lr), len(clients))
    return struct.unpack('<4sddd', p)[1:]


def iterative_fit(clients, prox_rel, rounds, traffic):
    ridge, prox, lr = model_setup(clients, prox_rel, traffic)
    step0, updates = affine_local_step(clients, ridge, prox, lr)
    shape = updates[0][-1].shape
    n, acc = sum(t[0] for t in updates), np.zeros(shape)
    snapshots = {}
    for r in range(1, max(rounds) + 1):
        # Same FP32 wire numerics in dev and final. Count payload only for final fit.
        if traffic.enabled:
            p = traffic.record('optimization', 'downlink', b'DWN1' + le(acc, '<f4'), len(clients))
            broadcast = floats(p, b'DWN1', '<f4', acc.size).reshape(shape).astype(np.float64)
        else:
            broadcast = acc.astype('<f4').astype(np.float64)
        candidate = broadcast * step0
        acc.fill(0.)
        for ns, coeff, vt, offset in updates:
            local = candidate + coeff @ (vt @ broadcast) + offset
            if traffic.enabled:
                p = traffic.record('optimization', 'uplink', struct.pack('<4sQ', b'UPW1', ns) + le(local, '<f4'))
                tag, received_n = struct.unpack_from('<4sQ', p)
                require(tag == b'UPW1' and len(p) == 12 + 4 * acc.size, 'bad model update')
                decoded = np.frombuffer(p, dtype='<f4', offset=12).reshape(shape)
            else:
                received_n, decoded = ns, local.astype('<f4')
            acc += decoded.astype(np.float64) * (received_n / n)
        if r in rounds:
            snapshots[r] = acc.copy()
    return snapshots, {'lambda_actual': ridge, 'mu_actual': prox, 'learning_rate': lr}


def fedproto(x, y, k, site, traffic):
    d = x.shape[1]
    total, ctotal = np.zeros((k, d)), np.zeros(k, dtype=np.int64)
    for s in site:
        counts = np.bincount(y[s], minlength=k)
        sums = np.zeros((k, d))
        np.add.at(sums, y[s], x[s])
        present = np.flatnonzero(counts)
        p = traffic.record('class_prototype_statistics', 'uplink', struct.pack('<4sH', b'PRU1', len(present)) +
                           b''.join(struct.pack('<HI', c, counts[c]) + le(sums[c], '<f4') for c in present))
        tag, items = struct.unpack_from('<4sH', p)
        stride = 6 + 4 * d
        require(tag == b'PRU1' and len(p) == 6 + items * stride, 'bad prototype payload')
        seen = -1
        for pos in range(6, len(p), stride):
            c, nc = struct.unpack_from('<HI', p, pos)
            require(seen < c < k and nc > 0, 'bad prototype record')
            total[c] += np.frombuffer(p, dtype='<f4', count=d, offset=pos + 6)
            ctotal[c] += nc
            seen = c
    require((ctotal > 0).all() and ctotal.sum() == len(y), 'prototype class coverage failed')
    proto = total / ctotal[:, None]
    exact = np.zeros((k, d))
    np.add.at(exact, y, x)
    error = delta(exact / ctotal[:, None], proto)
    require(error['fro_relative'] <= 1e-6, 'proto wire error is too large')
    # -||x-p||^2 = x @ (2p) - ||p||^2 + a common term -||x||^2.
    return (2. * proto.T, -np.einsum('ij,ij->i', proto, proto), np.ones(k, dtype=bool)), error


def linear(w, valid=None):
    k = w.shape[1]
    return w, np.zeros(k), np.ones(k, dtype=bool) if valid is None else valid


def local_fit(x, y, k, site, rel):
    selected = int(np.argmax([len(s) for s in site]))
    s = site[selected]
    g, h = gram(x[s], np.eye(k)[y[s]], np.full(len(s), 1. / len(s)))
    w, fit = ridge_solve(g, h, rel)
    return linear(w, np.bincount(y[s], minlength=k) > 0), {'site_index': selected, 'site_rows': len(s), **fit}


def affine_scores(raw_features, w, bias, class_valid):
    """Raw frozen original-point features, [N,D]; output affine scores [N,K]."""
    z = np.asarray(raw_features, dtype=np.float64) @ w + bias
    z[:, ~class_valid] = -np.inf
    return z


def softmax(z, temperature):
    exp = np.exp((z - z.max(axis=1, keepdims=True)) / temperature)
    return exp / exp.sum(axis=1, keepdims=True)


def mix_valid_scores(z, temperature, alpha, p0=None):
    q = softmax(z, temperature)
    return q if p0 is None else (1. - alpha) * p0 + alpha * q


def metric(pred, y):
    classes = np.unique(y)
    correct = pred == y
    return {'row_top1': float(correct.mean()), 'class_macro_top1': float(np.mean([correct[y == c].mean()
                                                                                for c in classes]))}


def temp_fit(z, y, p0, alpha=ALPHA):
    """Learn only on disjoint authorized support-dev, for a single alpha."""
    present = np.isfinite(z[0])
    span = float(np.median(np.ptp(z[:, present], axis=1)))
    c, inv = np.unique(y, return_inverse=True)
    wt = 1. / (len(c) * np.bincount(inv)[inv])
    usable = present[y] if p0 is None else np.ones(len(y), dtype=bool)
    if not usable.any():
        return 1., {'dev_temperature_nll': None, 'dev_temperature_candidates': [1.], 'observed_dev_true_labels_seen': 0}
    alpha = alpha if p0 is not None else 1.
    tu = np.maximum(span, 1e-8) * np.array([1/64, 1/32, 1/16, 1/8, 1/4, 1/2, 1., 2., 4.])
    losses = []
    for t in tu:
        q = mix_valid_scores(z, float(t), alpha, p0)
        losses.append(float((-np.log(np.maximum(q[np.arange(len(y)), y][usable], 1e-15))) @
                            wt[usable] / wt[usable].sum()))
    winner = int(np.argmin(losses))
    return float(tu[winner]), {'dev_temperature_nll': losses[winner], 'dev_temperature_candidates': tu.tolist(),
                               'dev_temperature_grid_macro_nll': losses,
                               'observed_dev_true_labels_seen': int(present[y].sum())}


def calibrate(z, y, p0, alphas):
    scored = [(a, *temp_fit(z, y, p0, a)) for a in alphas]
    a, t, ev = min(scored, key=lambda v: float('inf') if v[2]['dev_temperature_nll'] is None
                   else v[2]['dev_temperature_nll'])
    if len(scored) > 1:
        ev['dev_alpha_grid_best_macro_nll'] = [{'alpha': a0, 'temperature': t0,
                                              'macro_nll': e0['dev_temperature_nll']} for a0, t0, e0 in scored]
    return t, a, ev


def head_spec(model, t, a):
    return (*model, t, a)


def model_delivery(traffic, spec, dtype):
    w, b, valid, t, a = spec
    p = (struct.pack('<4sHHdd', b'HD64' if dtype == '<f8' else b'HD32', *w.shape, t, a) +
         np.packbits(valid, bitorder='little').tobytes() + le(w, dtype) + le(b, dtype))
    p = traffic.record('final_readout_delivery', 'downlink', p, traffic.sites)
    tag, d, k, temp, alpha = struct.unpack_from('<4sHHdd', p)
    header, mask_len = struct.calcsize('<4sHHdd'), (k + 7) // 8
    require(tag in (b'HD64', b'HD32') and d == w.shape[0] and k == w.shape[1]
            and len(p) == header + mask_len + (d * k + k) * np.dtype(dtype).itemsize, 'bad final head')
    actual = np.frombuffer(p, dtype=dtype, offset=header + mask_len).astype(np.float64)
    valid = np.unpackbits(np.frombuffer(p, 'u1', count=mask_len, offset=header), bitorder='little')[:k].astype(bool)
    return actual[:d * k].reshape(d, k), actual[d * k:], valid, temp, alpha


def summarize_head(spec, x, y, p0):
    w, b, valid, t, a = spec
    z = affine_scores(x, w, b, valid)
    result = {'pure_head': metric(z.argmax(axis=1), y), 'supported_classes': int(valid.sum()),
              'heldout_rows_with_supported_class': int(valid[y].sum()), 'temperature': t, 'alpha': a}
    if p0 is not None:
        result['source_mixed'] = metric(mix_valid_scores(z, t, a, p0).argmax(axis=1), y)
    return result


def load_readouts(path):
    """Load an E2 candidate pack; local class indices match the bound encoder."""
    with np.load(path, allow_pickle=False, max_header_size=4096) as f:
        require(f['schema'].item() == 'e2_readouts_v1', 'unsupported E2 readout schema')
        names = f['name'].tolist()
        w, b, valid, temp, alpha = (f[k] for k in ('W', 'bias', 'class_valid', 'temperature', 'alpha'))
        meta = json.loads(f['metadata'].item())
    require(w.ndim == 3 and w.shape[0] == len(names) == len(set(names)) and b.shape == valid.shape == w.shape[::2]
            and temp.shape == alpha.shape == (len(names),) and (temp > 0).all()
            and valid.dtype.kind == 'b' and valid.any(axis=1).all() and np.isfinite(w).all()
            and np.isfinite(b).all() and np.isfinite(temp).all() and ((alpha >= 0) & (alpha <= 1)).all(), 'invalid pack')
    heads = {name: head_spec((w[j], b[j], valid[j]), float(temp[j]), float(alpha[j])) for j, name in enumerate(names)}
    return heads, meta


def predict_from_shared(raw_features, head, source_prob=None):
    """Score one head using shared original-point mean raw features and optional P0.

    With P0, finite nonzero rows use the recorded mix and invalid rows fall back
    to P0. Without P0, return pure head probabilities and reject invalid rows.
    """
    w, b, valid_class, t, a = head
    x = np.asarray(raw_features, dtype=np.float64)
    require(x.ndim == 2 and x.shape[1] == w.shape[0], 'invalid shared feature shape')
    good = np.isfinite(x).all(axis=1) & np.any(x != 0., axis=1)
    if source_prob is None:
        require(good.all(), 'invalid features require source-probability fallback')
        return softmax(affine_scores(x, w, b, valid_class), t)
    p0 = normalized_prob(source_prob)
    require(p0.shape == (len(x), w.shape[1]), 'source probability shape mismatch')
    out = p0.copy()
    out[good] = mix_valid_scores(affine_scores(x[good], w, b, valid_class), t, a, p0[good])
    return out


def dev_config(method, fit, dev, fit_prob, dev_prob, clients, site, k):
    x, y = fit
    xd, yd = dev
    scored = []
    if method == 'local_only':
        candidates = [({'ridge_rel': rel}, local_fit(x, y, k, site, rel)[0]) for rel in LOCAL_RIDGE_GRID]
    else:
        configs = (0.,) if method == 'fedavg' else PROX_GRID
        candidates = []
        for prox in configs:
            ws, _ = iterative_fit(clients, prox, ROUND_GRID, Traffic(len(site), False))
            for rounds in ROUND_GRID:
                candidates.append(({'rounds': rounds, 'mu_rel_to_local_max_eigenvalue': prox}, linear(ws[rounds])))
    for cfg, model in candidates:
        performance = metric(affine_scores(xd, *model).argmax(axis=1), yd)
        scored.append((cfg, model, performance))
    cfg, model, _ = max(scored, key=lambda item: (item[2]['class_macro_top1'], -item[0].get('rounds', 0)))
    return cfg, model, [{'config': c, **m} for c, _, m in scored]


def split_info(y, rooms, ids):
    return {'rows': len(y), 'observed_classes': len(np.unique(y)), 'physical_rooms': len(np.unique(rooms)),
            'row_positions_sha256': array_sha(ids, '<i8')}


def run(x, y, rooms, p0, k, identity, reference, nsites):
    started = perf_counter()
    outer = split_rooms(y, rooms, k, TEST_SEED, 2)
    sub = np.flatnonzero(outer)
    devmask = split_rooms(y[sub], rooms[sub], k, DEV_SEED, 1)
    devtrain, devtest, test = sub[devmask], sub[~devmask], np.flatnonzero(~outer)
    require(not any(len(np.intersect1d(rooms[a], rooms[b]))
                    for a, b in ((devtrain, devtest), (devtrain, test), (devtest, test))), 'room leakage')
    take = {'selection_fit': devtrain, 'outer_fit': sub, 'full_fit': np.arange(len(y))}
    subsets = {role: (x[i], y[i], rooms[i]) for role, i in take.items()}
    oracles = {role: oracle(*triple, k) for role, triple in subsets.items()}
    devp, testp = (None, None) if p0 is None else (p0[devtest], p0[test])
    alphas = (1.,) if p0 is None else (HOP_ALPHA_GRID if identity.get('source_model') == HOP_SOURCE else (ALPHA,))
    cal, alpha, cal_ev = calibrate(x[devtest] @ oracles['selection_fit'][0][2], y[devtest], devp, alphas)
    held = head_spec(linear(oracles['outer_fit'][0][2]), cal, alpha)
    heads = {'sgca_central': head_spec(linear(oracles['full_fit'][0][2]), cal, alpha)}
    evidence = {'schema': 'e2_room_topology_v1', 'input': identity,
                'software': {'python': platform.python_version(), 'numpy': np.__version__, 'blas_threads_requested': 2,
                             'script_sha256': file_sha(Path(__file__))},
                'boundaries': {'query_or_query_labels_read': False, 'formal_query_HM': None,
                               'checkpoint_read': False, 'cpu_only': True, 'transport_network_exercised': False,
                               'private_or_secure_aggregation_claim': False,
                               'only_aggregates_and_candidate_heads_persisted': True},
                'shape': {'rows': len(x), 'features': x.shape[1], 'classes': k},
                'partitions': {'name': 'simulated site layouts made from intact physical rooms; not real clients',
                               'iid': 'uniform randomized room assignment, balanced room count; not point-IID',
                               'dirichlet': 'per-dominant-class Dirichlet over sites; each room one draw; modes tie by class index; reject empty client draws',
                               'one_room': 'one complete physical room per simulated site',
                               'seed': TOPO_SEED, 'requested_cluster_sites': nsites,
                               'separate_train_only_draw_for_each_fit_role': True},
                'support_scoring': {'role': 'diagnostic authorized-support held-out top1, NOT query HM or mIoU',
                                    'seed_outer': TEST_SEED, 'seed_dev': DEV_SEED, 'room_overlap': 0,
                                    'held_out_not_used_for_selection': True, 'full_refit_after_selection': True,
                                    'selection': 'max dev class-macro pure head top1; tie fewer rounds then grid order',
                                    'temperature': 'dev only, min class-macro NLL',
                                    'source_mix_alpha_grid': list(alphas),
                                    'support_encoder_training_exposure_not_controlled': True,
                                    'dev_grid': {'rounds': list(ROUND_GRID), 'prox_relative': list(PROX_GRID),
                                                 'local_ridge_relative': list(LOCAL_RIDGE_GRID)},
                                    'selection_fit': split_info(y[devtrain], rooms[devtrain], devtrain),
                                    'selection_dev': split_info(y[devtest], rooms[devtest], devtest),
                                    'outer_fit': split_info(y[sub], rooms[sub], sub),
                                    'outer_evaluation': split_info(y[test], rooms[test], test),
                                    'source_only_outer': None if p0 is None else metric(p0[test].argmax(axis=1), y[test])},
                'method_contracts': {
                    'sgca': 'raw features, no intercept, 1/(K * distinct physical rooms for class * class count in physical room), trace-relative ridge .01; topology does not redefine weights',
                    'local_only': 'fixed greatest-row client (ties by site index), sample-uniform ridge; absent classes masked; no collection or ensemble; this single client scores outside rooms',
                    'fedavg': 'sample-weighted average of client FP32 serialized models; zero init; 8 full-batch local GD steps on raw features and squared one-hot ridge loss; not full-network FedAvg',
                    'fedprox': 'same as FedAvg plus mu/2 times squared Frobenius distance to round-start W; no backbone update',
                    'fedproto': 'one count-weighted class-sum exchange (FP32 sums); frozen nearest centroid (- squared L2); no representation/prototype regularization training',
                    'central_uniform_ridge': 'same sample-uniform squared loss and trace-relative ridge as iterative baselines, centralized diagnostic'},
                'wire_scope': {'measure': 'len(serialized little-endian application messages); serialize and decode in process',
                               'fit_only': 'full refit; dev selection/search, query feature traffic and topology placement excluded',
                               'optimizer_rounds_include_setup': True, 'final_readout_delivery_in_fit_totals': False,
                               'logical_broadcast': 'one payload; unicast alternative replicates to all clients',
                               'excluded': ['protocol/TLS/IP headers', 'out-of-band site/round identity', 'checkpoint/initial setup deployment',
                                            'support-dev score gathering/calibration', 'retries', 'transport measurements'],
                               'caution': 'SGCA compact Gram uses FP64; iterative updates and prototype sums use FP32. Byte rankings depend on precision, rounds, occupancy and encoding. Payloads are not private; small support groups can expose information.'},
                'central_sgca': {'full_fit': oracles['full_fit'][3], 'outer_support': summarize_head(held, x[test], y[test], testp),
                                 'temperature_selection': cal_ev}, 'topologies': {}}
    if reference is not None:
        refw, refweights, ref_temp, ref_alpha = reference
        match = delta(refw, oracles['full_fit'][0][2])
        require(match['fro_relative'] < 1e-10 and np.allclose(refweights, oracles['full_fit'][1], rtol=1e-12, atol=0)
                and abs(oracles['full_fit'][3]['lambda_actual'] - .04595928281573329) < 1e-12, 'sealed oracle mismatch')
        evidence['central_sgca']['sealed_archive_crosscheck'] = {'W': match, 'row_weights_match': True,
                                                               'temperature': ref_temp, 'alpha': ref_alpha}
        heads['sgca_archived_mix'] = head_spec(linear(refw), ref_temp, ref_alpha)
    for role, v in subsets.items():
        if role == 'selection_fit':
            a, b, _ = v
            dev_w, _ = ridge_solve(*gram(a, np.eye(k)[b], np.full(len(a), 1. / len(a))), RIDGE_REL)
        elif role == 'outer_fit':
            a, b, _ = v
            outer_w, _ = ridge_solve(*gram(a, np.eye(k)[b], np.full(len(a), 1. / len(a))), RIDGE_REL)
        else:
            a, b, _ = v
            full_w, uniform_fit = ridge_solve(*gram(a, np.eye(k)[b], np.full(len(a), 1. / len(a))), RIDGE_REL)
    ut, ua, ue = calibrate(x[devtest] @ dev_w, y[devtest], devp, alphas)
    heads['central_uniform_ridge'] = head_spec(linear(full_w), ut, ua)
    evidence['central_uniform_ridge'] = {'full_fit': uniform_fit, 'temperature_selection': ue,
                                         'outer_support': summarize_head(head_spec(linear(outer_w), ut, ua), x[test], y[test], testp)}
    for topo in TOPOLOGIES:
        tic = perf_counter()
        site, info = {}, {}
        for role, v in subsets.items():
            site[role], info[role] = partition(v[1], v[2], k, topo, nsites)
        def tape(role):
            return Traffic(len(site[role]), role == 'full_fit')
        matrix = {'assignments': info, 'methods': {}}
        workers = matrix['methods']
        parity = {}
        for role in ('outer_fit', 'full_fit'):
            tt = tape(role)
            st, weights, rc, _ = oracles[role]
            w, ww, parity[role] = sgca_fed(*subsets[role], rc, site[role], st, tt)
            require(np.array_equal(ww, weights), 'per-row SGCA weighting changes under topology')
            parity[role]['same_class_physical_room_weights'] = True
            if role == 'outer_fit':
                z, zz = x[test] @ st[2], x[test] @ w
                parity[role]['heldout_pure_head_argmax_disagreement'] = int((z.argmax(1) != zz.argmax(1)).sum())
                parity[role]['heldout_score_delta'] = delta(z, zz)
                sg_test = summarize_head(head_spec(linear(w), cal, alpha), x[test], y[test], testp)
            else:
                heads[topo + '__sgca'] = model_delivery(tt, head_spec(linear(w), cal, alpha), '<f8')
                workers['sgca'] = {'wire': tt.summary(2), 'outer_support': sg_test, 'parity': parity}
        devx, devy, _ = subsets['selection_fit']
        client = {role: training_clients(v[0], v[1], k, site[role]) for role, v in subsets.items()}
        for method in ('local_only', 'fedavg', 'fedprox', 'fedproto'):
            if method == 'fedproto':
                cfg, grid = {}, []
                dev_model, _ = fedproto(devx, devy, k, site['selection_fit'], tape('selection_fit'))
            else:
                cfg, dev_model, grid = dev_config(method, (devx, devy), (x[devtest], y[devtest]), None, devp,
                                                  client['selection_fit'], site['selection_fit'], k)
            t, a_select, tev = calibrate(affine_scores(x[devtest], *dev_model), y[devtest], devp, alphas)
            live = {'selected': cfg, 'dev_grid': grid, 'temperature_selection': tev}
            for role in ('outer_fit', 'full_fit'):
                tt = tape(role)
                a, b, _ = subsets[role]
                if method == 'fedproto':
                    model, proto_error = fedproto(a, b, k, site[role], tt)
                    fit, rounds, dtype = {'fp32_sum_vs_central_centroids': proto_error}, 1, '<f4'
                elif method == 'local_only':
                    model, fit = local_fit(a, b, k, site[role], cfg['ridge_rel'])
                    rounds, dtype = 0, None
                else:
                    updates, fit = iterative_fit(client[role], cfg['mu_rel_to_local_max_eigenvalue'], (cfg['rounds'],), tt)
                    model, rounds, dtype = linear(updates[cfg['rounds']]), cfg['rounds'] + 1, '<f4'
                spec = head_spec(model, t, a_select)
                if dtype is not None:
                    # Score exactly the delivered wire precision, even for the support test.
                    spec = model_delivery(tt, spec, dtype)
                live[role] = fit
                if role == 'outer_fit':
                    live['outer_support'] = summarize_head(spec, x[test], y[test], testp)
                else:
                    heads[topo + '__' + method] = spec
                    live['wire'] = tt.summary(rounds)
            workers[method] = live
        evidence['topologies'][topo] = matrix
        matrix['wall_seconds'] = perf_counter() - tic
        print(f'{topo}: {info["full_fit"]["simulated_sites"]} sites, completed ({matrix["wall_seconds"]:.2f}s)', flush=True)
    evidence['wall_fit_seconds'] = perf_counter() - started
    return evidence, heads


def run_registration(base, loaded, sites):
    record, pack = base.with_suffix('.json'), base.with_name(base.name + '_readouts.npz')
    require(not record.exists() and not pack.exists(), 'do not overwrite experiment evidence')
    bank, identity, ref = loaded
    x, y, rooms, p0, k = validate(bank)
    report, all_heads = run(x, y, rooms, p0, k, identity, ref, sites)
    keys, specs = list(all_heads), list(all_heads.values())
    fields = ('W', 'bias', 'class_valid', 'temperature', 'alpha')
    meta = {key: identity[key] for key in ('dataset', 'shot', 'registration', 'encoder_sha256')}
    meta.update({'class_order': 'frozen checkpoint native local indices [0,K)',
                 'raw_features': 'mean by original point over test fragment visits; no extra normalization',
                 'scores': 'raw @ W + bias, mask invalid class (Local-Only) before softmax',
                 'mix': 'alpha * softmax(scores / temperature) + (1 - alpha) * source_prob; invalid raw falls back to source',
                 'local_only': 'single fixed largest support client; see evidence for actual site',
                 'archived_mix': 'archived calibration; not used in E2 support holdout comparison'})
    if 'source_model' in identity:
        meta['source_model'] = identity['source_model']
    if 'native_base_classes' in identity:
        meta['native_base_classes'] = identity['native_base_classes']
    with pack.open('xb') as f:
        np.savez_compressed(f, schema=np.array('e2_readouts_v1'), name=np.array(keys),
                            metadata=np.array(json.dumps(meta)), **{k: np.stack(v) for k, v in zip(fields, zip(*specs))})
    decoded, decoded_meta = load_readouts(pack)
    require(keys == list(decoded) and meta == decoded_meta, 'head pack round trip failed')
    for key, spec in decoded.items():
        require(all(np.array_equal(a, b) for a, b in zip(spec, all_heads[key])), 'head pack value mismatch')
        shared = predict_from_shared(x[:4], spec, None if p0 is None else p0[:4])
        require(shared.shape == (4, k) and np.allclose(shared.sum(axis=1), 1.), 'shared score smoke failed')
    report['readouts'] = {'file': pack.name, 'sha256': file_sha(pack), 'bytes_on_disk_not_wire': pack.stat().st_size,
                          'heads': keys, 'contract': meta}
    write_evidence(record, report)
    print(f'{base.name}: {len(x)} authorized support rows, {len(np.unique(rooms))} rooms, {len(keys)} candidate heads', flush=True)
    return report, {'file': record.name, 'sha256': file_sha(record)}


def write_evidence(path, value):
    with path.open('x', encoding='utf-8', newline='\n') as f:
        json.dump(value, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')


def registration_summary(key, report, evidence):
    separated = {}
    for topo, value in report['topologies'].items():
        separated[topo] = {'simulated_sites': value['assignments']['full_fit']['simulated_sites'],
                           'W_relative_to_central': value['methods']['sgca']['parity']['full_fit']['central_delta']['W']['fro_relative'],
                           'methods': {}}
        for method, stage in value['methods'].items():
            fields = ('fit_rounds', 'fit_uplink_bytes', 'fit_downlink_logical_bytes', 'fit_downlink_unicast_bytes',
                      'optional_final_delivery_downlink_logical_bytes', 'optional_final_delivery_downlink_unicast_bytes')
            separated[topo]['methods'][method] = {'wire': {k: stage['wire'][k] for k in fields},
                                                   'outer_support': stage['outer_support']}
    return {'key': key, 'dataset': report['input']['dataset'], 'registration': report['input']['registration'],
            'shape': report['shape'], 'outer_evaluation': report['support_scoring']['outer_evaluation'],
            'source_only_outer': report['support_scoring']['source_only_outer'], 'methods_by_topology': separated,
            'evidence': evidence, 'readouts': report['readouts']}


def dual_teacher_batch(base, history, nsites):
    summary = base.with_name(base.name + '_summary.json')
    require(not summary.exists(), 'do not overwrite dual-teacher summary')
    prev = base.parent / 'e2_scn200_5shot_regis1'
    prev_json = prev.with_suffix('.json')
    if prev_json.is_file():
        result = json.loads(prev_json.read_text(encoding='utf-8'))
        require(result['input']['archive_sha256'] == ARCHIVE and result['input']['registration'] == 1
                and result['partitions']['requested_cluster_sites'] == nsites
                and result['readouts']['file'] == prev.name + '_readouts.npz'
                and result['readouts']['sha256'] == file_sha(prev.with_name(result['readouts']['file'])),
                'unexpected r1 evidence or readout')
        binding = {'file': prev_json.name, 'sha256': file_sha(prev_json)}
    else:
        result, binding = run_registration(prev, sealed_snapshot(history), nsites)
    rows = [registration_summary('sc200_k5_r1', result, binding)]
    for r in DUAL_ARCHIVES:
        result, binding = run_registration(base.with_name(f'{base.name}_r{r}'), dual_teacher_snapshot(history, r), nsites)
        rows.append(registration_summary(f'sc200_k5_r{r}', result, binding))
    write_evidence(summary, {'schema': 'e2_dualteacher_sc200_k5_multireg_v1', 'query_data_read': False, 'formal_query_HM': None,
                             'source_model': DUAL_SOURCE, 'independent_bank_per_registration': True,
                             'r1_distinct_legacy_seal_191_physical_rooms': True,
                             'not_matched_row_for_row_with_hop3d_banks': True, 'registrations': rows})


def main():
    require(sys.flags.isolated and sys.dont_write_bytecode, 'run Python with -I -B')
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    inp = p.add_mutually_exclusive_group(required=True)
    inp.add_argument('--history', type=Path)
    inp.add_argument('--bank', type=Path)
    inp.add_argument('--hop3d-root', type=Path)
    p.add_argument('--hop3d-key', choices=('all',) + HOP_KEYS)
    p.add_argument('--dual-teacher-regis', choices=('all', '2', '3', '4', '5'),
                   help='closed full-snapshot registration(s); requires --history')
    p.add_argument('--bank-sha256')
    p.add_argument('--dataset')
    p.add_argument('--shot', type=int)
    p.add_argument('--registration', type=int)
    p.add_argument('--encoder-sha256')
    p.add_argument('--sites', type=int, default=10)
    p.add_argument('--out', type=Path, required=True, help='exclusive output prefix in this experiment directory')
    args = p.parse_args()
    require(2 <= args.sites <= 64, 'invalid --sites')
    base = args.out.resolve()
    require(base.parent == Path(__file__).resolve().parent and re.fullmatch(r'e2_[a-zA-Z0-9_-]+', base.name),
            'output must be an e2_* prefix in the experiment directory')
    if args.dual_teacher_regis is not None:
        require(args.history is not None and args.hop3d_key is None and not any(v is not None for v in
                (args.dataset, args.shot, args.registration, args.bank_sha256, args.encoder_sha256)),
                'dual-teacher registered seal requires only --history')
        history = args.history.resolve(strict=True)
        if args.dual_teacher_regis == 'all':
            dual_teacher_batch(base, history, args.sites)
        else:
            run_registration(base, dual_teacher_snapshot(history, int(args.dual_teacher_regis)), args.sites)
        return
    if args.hop3d_root is None:
        require(args.hop3d_key is None, '--hop3d-key requires --hop3d-root')
        run_registration(base, load_input(args), args.sites)
        return
    require(args.hop3d_key is not None and not any(v is not None for v in
            (args.dataset, args.shot, args.registration, args.bank_sha256, args.encoder_sha256)),
            'HOP3D inputs use the verified report, not portable-bank arguments')
    root = args.hop3d_root.resolve(strict=True)
    ver = hop3d_report(root)
    if args.hop3d_key != 'all':
        run_registration(base, hop3d_snapshot(root, args.hop3d_key, ver[args.hop3d_key]), args.sites)
        return
    summary = base.with_name(base.name + '_summary.json')
    require(not summary.exists(), 'do not overwrite HOP3D summary')
    rows = []
    for key in HOP_KEYS:
        dest = base.with_name(base.name + '_' + key)
        result, record = run_registration(dest, hop3d_snapshot(root, key, ver[key]), args.sites)
        rows.append(registration_summary(key, result, record))
    write_evidence(summary, {'schema': 'e2_hop3d_k5_multireg_v1', 'query_data_read': False, 'formal_query_HM': None,
                             'verified_report_sha256': HOP_REPORT_SHA, 'source_model': HOP_SOURCE,
                             'independent_bank_per_dataset_and_registration': True,
                             'registrations': rows})


if __name__ == '__main__':
    main()
