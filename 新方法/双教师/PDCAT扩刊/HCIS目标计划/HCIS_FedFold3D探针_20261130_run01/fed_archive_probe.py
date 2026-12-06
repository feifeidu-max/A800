"""Bind the CPU probe to the sealed 191-room ScanNet200 support snapshot."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


SUPPORT = '20261107_native_semantics_n7/source_cache_attempt1/'
MEMORY = '20261106_selective_d1/bank_snapshot/'
SELECT = '20261108_score_calibration/select_attempt1/'
SOURCE_SHA = '3352d37b3b9436b136cd286165c5e884c96f869c3b87a855b5399364eefd3920'
MEMORY_SHA = '0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a'
MANIFEST_SHA = 'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42'
OOF_SHA = '74e1eb152e5ac821fb1fce42997f133977125b9a4ba7912140c49fc71c737f93'
MODEL_SHA = '8eda46ba94e2b5c54fb741814c727f601e0c0b31f6937d3842061a77fbf86077'
CACHE_SEAL_SHA = 'b3de2cce3dc5998c33d0533ec2efc82a3713d3d369aae4c2a3c97533a7ca3018'
SELECT_SEAL_SHA = '0c8cc2006b69e4aebb93a47236bf81a2c794219b553453c5df811d4fc630a5da'
CHECKPOINT_SHA = '9e1818014dfae8aad6389f355b0970c18c0869f59ebf5092e7e2d79022658f65'
STATE_SHA = 'a1dcbb5c3a6f5821f7c6f41f1ffea20eb72c2d4f74964f46e9fa1f6bb6064f7b'
READOUT_SHA = '66baa475ed1ad7cb6599438306dbb97b0485f4f4b9fac5ab463ca1b37f7c2044'
ARMS = ('linear', 'random_linear', 'random_relu')


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def read_bound(fed, root, relative, expected):
    path = fed.work2_member(root, relative)
    data = path.read_bytes()
    require(hashlib.sha256(data).hexdigest() == expected, 'bad digest: ' + relative)
    return json.loads(data)


def run(root, out):
    spec = importlib.util.spec_from_file_location('local_fed_probe', Path(__file__).resolve().with_name('fed_probe.py'))
    fed = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fed)
    np = fed.np
    select_seal = read_bound(fed, root, SELECT + 'selection_seal.json', SELECT_SEAL_SHA)
    cache_seal = read_bound(fed, root, SUPPORT + 'cache_seal.json', CACHE_SEAL_SHA)
    require(select_seal['status'] == 'sealed' and select_seal['stage'] == 'select' and
            select_seal['query_labels_read'] is False and
            tuple(select_seal['inputs'][k] for k in ('source_support', 'bank', 'bank_manifest')) ==
            (SOURCE_SHA, MEMORY_SHA, MANIFEST_SHA) and
            tuple(select_seal['files'][k] for k in ('support_oof.npz', 'models.npz')) == (OOF_SHA, MODEL_SHA),
            'selection seal does not bind the support snapshot and reference')
    require(cache_seal['status'] == 'sealed' and cache_seal['complete_source_support'] is True and
            cache_seal['files']['source_support.npz'] == SOURCE_SHA, 'source cache is unbound')
    state = read_bound(fed, root, SUPPORT + 'model_state.json', cache_seal['files']['model_state.json'])
    ident = read_bound(fed, root, SUPPORT + 'input_identity.json', cache_seal['files']['input_identity.json'])
    require(state['before'] == state['after'] == STATE_SHA and state['parameters_and_buffers_unchanged'] is True and
            [v for k, v in ident['input_sha256'].items()
             if k.endswith('/dualteach_f2_anchor_v2a12_k5_regis1_20260902/model/regis1_model_last.pth')]
            == [CHECKPOINT_SHA], 'reader and archived supports do not use the same frozen student')
    path_roles = {
        'source': (SUPPORT + 'source_support.npz', SOURCE_SHA,
                   ('row_index', 'scene', 'point_id', 'coord', 'prob', 'feat'), None),
        'memory': (MEMORY + 'control_memory.npz', MEMORY_SHA,
                   ('feat', 'coord', 'label', 'patch', 'scene', 'point_id'),
                   ('feat', 'coord', 'label', 'scene', 'point_id')),
        'oof': (SELECT + 'support_oof.npz', OOF_SHA,
                ('row_index', 'scene', 'point_id', 'room', 'label', 'weight', 'source_prob') +
                tuple(f'{a}_{key}' for a in ARMS for key in ('score_l0p01', 'score_l0p1', 'score_l1', 'prob')),
                ('row_index', 'scene', 'point_id', 'room', 'label', 'weight', 'source_prob')),
        'reference': (SELECT + 'models.npz', MODEL_SHA,
                      ('W', 'zero_B', 'zero_lambda_abs', 'zero_residual') +
                      tuple(f'{a}_{key}' for a in ARMS for key in ('B', 'fitted', 'lambda_abs', 'residual')),
                      ('linear_B',)),
    }
    arrays, records = {}, {}
    for role, (name, digest, members, selected) in path_roles.items():
        arrays[role], records[role] = fed.selected_npz(root, name, digest, members, selected or members)
    src, bank, oof, archived = (arrays[k] for k in ('source', 'memory', 'oof', 'reference'))
    manifest = read_bound(fed, root, MEMORY + 'manifest.json', MANIFEST_SHA)
    n = 7135
    require(np.array_equal(src['row_index'], np.arange(n, dtype=np.int64)) and
            len(set(zip(src['scene'].tolist(), src['point_id'].tolist()))) == n and (src['point_id'] >= 0).all() and
            all(np.array_equal(src[k], bank[k]) for k in ('scene', 'point_id', 'coord', 'feat')) and
            all(np.array_equal(src[k], oof[k]) for k in ('scene', 'point_id', 'row_index')) and
            np.array_equal(src['prob'], oof['source_prob']) and np.array_equal(bank['label'], oof['label']),
            'sealed support rows do not align')
    scenes = src['scene'].tolist()
    require(all(int(label) in manifest['allowed_labels_by_scene'][scene] for label, scene in zip(bank['label'], scenes)),
            'support labels exceed the original whitelist')
    require(len(set(scenes)) == 237 and len(np.unique(oof['room'])) == 191 and
            np.array_equal(oof['room'], [s[:9] for s in scenes]), 'physical scene grouping mismatch')
    x, y, rooms, _ = fed.validate(src['feat'], bank['label'], oof['room'], src['row_index'])
    b = archived['linear_B']
    require(b.shape == (256, 57) and b.dtype == np.float64 and
            hashlib.sha256(np.ascontiguousarray(b, dtype='<f8')).hexdigest() == READOUT_SHA, 'wrong archived linear head')
    stats, weights = fed.central(x, y, rooms)
    w, info = fed.solve(stats)
    delta = fed.array_delta(b, w)
    require(delta['fro_relative'] < 1e-10 and abs(info['lambda_actual'] - 0.04595928281573329) < 1e-12 and
            np.allclose(weights, oof['weight'], rtol=1e-12, atol=0), 'does not reproduce sealed SGCA objective')
    contains = np.count_nonzero(fed.group(y, rooms)[1], axis=1)
    identity = {'kind': 'real_authorized_support_only', 'dataset': 'ScanNet200', 'shot': 5, 'registration': 1,
                'rows': n, 'scans': len(set(scenes)), 'room_groups_simulated_sites': len(contains),
                'classes_per_room_min_median_max': [int(contains.min()), float(np.median(contains)), int(contains.max())],
                'class_room_pairs': int(contains.sum()), 'row_order_and_label_whitelist_verified': True,
                'source_cache_seal_sha256': CACHE_SEAL_SHA, 'selection_seal_sha256': SELECT_SEAL_SHA,
                'training_whitelist_sha256': MANIFEST_SHA, 'checkpoint_sha256_from_seal': CHECKPOINT_SHA,
                'model_state_sha256_from_seal': STATE_SHA, 'files': records}
    result = fed.run(x, y, rooms, identity)
    result['E2']['sealed_readout_crosscheck'] = {'reference_weight_sha256': READOUT_SHA,
                                               'central_vs_reference_W': delta, 'ridge': info['lambda_actual']}
    result['E2']['feature_array_bytes_for_context'] = int(src['feat'].nbytes)
    result['archive_loader_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    with out.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(result, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')
    print(f"Verified {n} support rows; CPU E2/E4/E5 completed in {result['wall_cpu_probe_seconds']:.2f} s")


def main():
    require(sys.flags.isolated and sys.dont_write_bytecode, 'use an isolated interpreter with -I -B')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--history', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    require(not args.out.exists(), 'keep the existing result')
    run(args.history.resolve(strict=True), args.out)


if __name__ == '__main__':
    main()
