"""Merge four sealed, support-only readout sources; never open support/query data."""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import struct
import sys
import zipfile

if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
        os.environ[key] = '1'

import numpy as np

SCHEMA = 'hcis_fedfold_extra_readouts_v1'
FIELDS = ('schema', 'metadata', 'name', 'W', 'bias', 'class_valid', 'temperature', 'alpha')
PARAMS = FIELDS[3:]
HEX = re.compile('[0-9a-f]{64}')
LIMIT = 32 * 1024**2
R1 = 'dualteacher_sc200_k5_r1'
SCOPE_GROUPS = (('dualteacher', 'sc200'), ('hop3d', 'sc200'), ('hop3d', 'scpp'))
SCOPES = tuple(f'{family}_{ds}_k5_r{r}' for family, ds in SCOPE_GROUPS for r in range(1, 6))
E3_SHA = '906e9e7e6946c29c40d6cac5921d633eb827ecba95f337a9e92274a60603b981'
E5_REPORTS = {
    'site_e5_dual_sc200_k5_r1.json': '33df73989c7d9545f35f395368f1cc38965b89ebff5f752461ff3b4e0c6aef39',
    'site_e5_dual_sc200_k5_r2r5_mtx.json': '1dd6bfd8c3b0e7217818aca09f666ff36a5100c34048f7ac6e3a0c61f6133cc3',
    'site_e5_hop3d_k5_mtx.json': 'cac29ed471aca077e5b476f29a286a3499e5cdb2e5edc4d0a4897e46dc94014e',
}
E4_SHA = {'dual': 'cc88e1116977610edbeae3456ba6fc9b0810c0b5adb8d8b79d16d7448fc6d0bb',
          'hop3d': '8a2ec5f95c2a8c8beda714a14feb61d4efe5e44fb045e82cecd119dcf386bf44'}
E2_SHA = {'dual': '72427f0912c81abe900e37a0e3431bf135d084d1bbd69d6ffc887e4c05174c74',
          'hop3d': '8a7cb4d22248b733754593cb9ec81082e3285d8d6c0fff1067d485a7d4752af4'}
E5_SCHEMA = 'hcis_fedfold_e5_site_corruption_v1'
E4_SCHEMA = 'hcis_fedfold_e4_spectral_support_v1'
E3_NAMES = tuple(f'e3__batch_{j:02d}' for j in range(1, 11)) + tuple(
    f'e3__{event}_{p}' for p in (10, 20, 40) for event in ('withdraw', 'rejoin'))
CASES = ('clean',) + tuple(f'{mode}__p{p}' for mode in ('semantic_near', 'uniform_label') for p in (10, 20, 30, 40))
E5_NAMES = tuple(f'e5__site__{c}__{m}' for c in CASES for m in ('raw_sgca', 'median_psd', 'trimmed_psd', 'loso_ce_mad'))
EPS = ('inf', '0p5', '1', '2', '5', '10')
E4_KEYS = tuple(f'W_eps{e}_spectral_damping' for e in EPS)
E4_NAMES = tuple(f'e4__eps{e}__spectral_damping' for e in EPS)
E2_NAME = 'e2__loso__scalar_calibrated'
NATIVE = 'frozen checkpoint native local indices [0,K)'
IDENTITY = ('scope', 'dataset', 'shot', 'registration', 'source_model', 'encoder_sha256', 'model_state_sha256',
            'support_seal_sha256', 'local_classes', 'native_base_classes', 'class_order', 'support_only', 'query_accessed')


def need(ok, what):
    if not ok:
        raise ValueError(what)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def canonical(doc):
    return json.dumps(doc, sort_keys=True, ensure_ascii=True, allow_nan=False,
                      separators=(',', ':')).encode('ascii')


def bound(path, digest):
    need(HEX.fullmatch(digest) and path.is_file() and not path.is_symlink() and path.stat().st_size <= LIMIT,
         f'unsafe source artifact: {path}')
    payload = path.read_bytes()
    need(sha(payload) == digest, f'full SHA-256 mismatch: {path}')
    return payload


def checked_npz(raw, keys):
    with zipfile.ZipFile(io.BytesIO(raw)) as z:
        infos = z.infolist()
        need(len(infos) == len(keys) and {x.filename for x in infos} == {k + '.npy' for k in keys}
             and sum(x.file_size for x in infos) <= LIMIT, 'NPZ member inventory or expanded size differs')
    with np.load(io.BytesIO(raw), allow_pickle=False, max_header_size=4096) as a:
        return {k: a[k] for k in keys}


def ident(meta, key):
    values = {k: meta[k] for k in IDENTITY}
    family, ds, _, r = key.split('_')
    dataset, k = ('ScanNet200', 57) if ds == 'sc200' else ('ScanNet++', 30)
    source = 'DualTeacher_frozen_student' if family == 'dualteacher' else 'HOP3D_same_protocol_reproduction'
    need((values['scope'], values['dataset'], values['shot'], values['registration'], values['local_classes'],
          values['native_base_classes'], values['source_model'], values['class_order']) ==
         (key, dataset, 5, int(r[1:]), k, 12, source, NATIVE) and values['support_only'] is True
         and values['query_accessed'] is False and all(HEX.fullmatch(values[x]) for x in
             ('encoder_sha256', 'model_state_sha256', 'support_seal_sha256')), f'{key}: unbound source/class axis')
    return values


def shape_w(a, shape, source):
    flipped = (*shape[:-2], shape[-1], shape[-2])
    need(a.shape != flipped, f'{source}: found transposed W.T {a.shape}; expected {shape}; no transpose or substitute')
    need(a.shape == shape and a.dtype == np.dtype('<f8') and np.isfinite(a).all(),
         f'{source}: invalid FP64 native [D,K] W; found {a.shape}/{a.dtype}, expected {shape}')


def head_arrays(raw, schema, key, n):
    a = checked_npz(raw, FIELDS)
    need(a['schema'].item() == schema and a['name'].ndim == 1, f'{key}: wrong NPZ schema')
    names, meta = tuple(a['name'].tolist()), json.loads(a['metadata'].item())
    k = ident(meta, key)['local_classes']
    need(len(names) == len(set(names)) == n and tuple(meta['branches']) == names, f'{key}: head axis mismatch')
    w, b, mask, t, alpha = (a[k0] for k0 in PARAMS)
    shape_w(w, (n, 256, k), key)
    need(b.shape == mask.shape == (n, k) and t.shape == alpha.shape == (n,)
         and all(x.dtype == np.dtype('<f8') and np.isfinite(x).all() for x in (b, t, alpha))
         and mask.dtype == np.dtype('bool') and mask.any(1).all() and (t > 0).all()
         and ((0 <= alpha) & (alpha <= 1)).all(), f'{key}: invalid calibration or bias/mask')
    return names, meta, (w, b, mask, t, alpha)


def w_sha(w):
    return sha(w.tobytes(order='C'))


def head_sha(w, b, mask, t, a):
    return sha(struct.pack('<4sHHdd', b'E35H', *w.shape, float(t), float(a)) +
               np.packbits(mask, bitorder='little').tobytes() + w.tobytes(order='C') + b.tobytes(order='C'))


def verify_parent_pack(root, key, row, n, seal_schema, head_hash_key):
    asset = PurePosixPath(row['path'])
    need(asset.parts[-2:] == (key, 'readouts.npz'), f'{key}: bound path is not its own scoped readout')
    digest = row['seal_sha256']
    seal = json.loads(bound(root / key / 'seal.json', digest))
    raw = bound(root / key / 'readouts.npz', row['npz_sha256'])
    names, meta, arrays = head_arrays(raw, SCHEMA, key, n)
    need(seal['schema'] == seal_schema and seal['status'] == 'complete'
         and seal['scope'] == meta and seal['shape'] == row['shape'] == list(arrays[0].shape)
         and seal['npz_sha256'] == row['npz_sha256'] and seal['npz_bytes'] == len(raw)
         and tuple(r['name'] for r in seal['heads']) == names, f'{key}: detached per-scope seal')
    for i, rec in enumerate(seal['heads']):
        h = tuple(a[i] for a in arrays)
        need(w_sha(h[0]) == rec['W_sha256_fp64_le'] and head_sha(*h) == rec[head_hash_key],
             f"{key}: source head hash mismatch: {rec['name']}")
    return names, meta, arrays


def old_e3(root, key, row, expected):
    names, meta, arrays = verify_parent_pack(root, key, row, 52, SCHEMA + '_seal', 'sha256')
    need(ident(meta, key) == expected and names[:16] == E3_NAMES and all(n.startswith('e5__') for n in names[16:]),
         f'{key}: old E3 parent or inventory differs')
    return tuple(a[:16] for a in arrays), {'batch_seal_sha256': E3_SHA, 'scope_seal_sha256': row['seal_sha256'],
                                          'npz_sha256': row['npz_sha256'], 'support_matrix_sha256': meta['source_matrix_sha256']}


def site_e5(root, key, report_row, digest, expected, matrix):
    row = report_row['heads']
    names, meta, arrays = verify_parent_pack(root, key, row, 36, E5_SCHEMA + '_heads_seal', 'head_sha256')
    need(report_row['status'] == 'completed' and ident(report_row['scope'], key) == ident(meta, key) == expected
         and row['scope'] == key and meta['experiment'] == E5_SCHEMA and names == E5_NAMES
         and meta['source_support_matrix_sha256'] == report_row['source_support_matrix_sha256'] == matrix,
         f'{key}: site E5 parent or inventory differs')
    cases = {v['key']: v['fit']['W_sha256_fp64_le'] for c in report_row['cases'] for v in c['arms'].values()}
    need(cases == {n: w_sha(w) for n, w in zip(names, arrays[0])}, f'{key}: site E5 weights disagree with report arms')
    return arrays, {'report_sha256': digest, 'scope_seal_sha256': row['seal_sha256'], 'npz_sha256': row['npz_sha256']}


def spectral_e4(root, key, family, record, expected, loso):
    sub = key.split('_', 1)[1]
    summary = json.loads(bound(root / sub / 'summary.json', record['summary_sha256']))
    info, arc = summary['input'], summary['candidate_archive']
    k = expected['local_classes']
    need(summary['schema'] == E4_SCHEMA and summary['status'] == 'complete' and summary['family'] == family
         and summary['key'] == record['key'] == sub and summary['query_accessed'] is False and summary['gpu_used'] is False
         and (info['dataset'], info['shot'], info['registration'], summary['features'], summary['classes']) ==
             (expected['dataset'], 5, expected['registration'], 256, k)
         and summary['support_rows'] == record['rows'] == loso['support_rows'], f'{key}: spectral run identity differs')
    if key == R1:
        parents = loso['support_parent_seals']
        need(info['binding'] == 'sealed_previous_probe' and info['row_alignment_and_label_whitelist_verified'] is True
             and info['room_groups'] == loso['physical_rooms'] == 191
             and info['selection_seal_sha256'] == parents['selection']
             and info['source_cache_seal_sha256'] == parents['source_cache'] == expected['support_seal_sha256']
             and info['checkpoint_sha256_from_seal_not_loaded'] == expected['encoder_sha256']
             and info['model_state_sha256_from_seal'] == expected['model_state_sha256'], f'{key}: legacy E4 parent differs')
    else:
        need(info['row_alignment_and_whitelist_verified'] is True and info['role'] == 'train_support'
             and info['class_order'] == 'base_first_native_local_indices' and info['native_base_classes'] == 12
             and (info['encoder_sha256'], info['model_state_sha256'], info['source_model'], info['seal_sha256']) ==
                 tuple(expected[x] for x in ('encoder_sha256', 'model_state_sha256', 'source_model', 'support_seal_sha256')),
             f'{key}: spectral support parents or native axis differ')
    contract = 'FP64 raw_feat @ W, checkpoint native local class IDs, no fusion'
    need(arc['file'] == 'dp_spectral_candidates.npz' and arc['sha256'] == record['candidates_sha256']
         and arc['shape'] == [256, k] and arc['dtype'] == '<f8' and arc['full_support'] is True
         and arc['full_draw_fixed_index'] == 0 and arc['score_contract'] == contract
         and arc['checkpoint_sha256'] == expected['encoder_sha256'] and arc['model_state_sha256'] == expected['model_state_sha256']
         and tuple(v['epsilon'] for v in summary['finite_epsilon']) == (.5, 1, 2, 5, 10)
         and summary['infinity']['epsilon'] == 'inf', f'{key}: incompatible spectral W layout or score contract')
    raw = bound(root / sub / arc['file'], arc['sha256'])
    need(len(raw) == arc['disk_bytes_not_wire'] and set(arc['weights_sha256_le_float64_C_order']) == set(E4_KEYS),
         f'{key}: spectral candidate inventory differs')
    mats = checked_npz(raw, E4_KEYS)
    for tag, w in mats.items():
        shape_w(w, (256, k), f'{key}/{tag}')
        need(w_sha(w) == arc['weights_sha256_le_float64_C_order'][tag], f'{key}/{tag}: spectral weight SHA differs')
    # The sealed pure raw-score arm has no intercept, mask, or source mixture.
    rule = summary['heldout_metrics_contract']
    temp = rule['fixed_softmax_temperature']
    need(rule['scores'] == 'uncentered raw features times W, no intercept/fusion/fit'
         and type(temp) in (float, int) and np.isfinite(temp) and temp > 0, f'{key}: missing spectral pure-score calibration')
    n = len(E4_KEYS)
    return (np.stack([mats[tag] for tag in E4_KEYS]), np.zeros((n, k), '<f8'), np.ones((n, k), bool),
            np.full(n, temp, dtype='<f8'), np.ones(n, '<f8')), {
        'batch_seal_sha256': E4_SHA[family], 'summary_sha256': record['summary_sha256'], 'npz_sha256': arc['sha256'],
        'encoded_pure_score_contract': contract, 'temperature': temp}


def loso_e2(root, key, record):
    filename = key + '_loso_scalar_readout.npz'
    need(record['file'] == filename, f'{key}: detached LOSO path')
    raw = bound(root / filename, record['sha256'])
    names, meta, arrays = head_arrays(raw, 'e2_readouts_v1', key, 1)
    need(names == (E2_NAME,) and len(raw) == record['bytes']
         and meta == {k: v for k, v in record.items() if k not in ('file', 'sha256', 'bytes')}
         and meta['oof_fold_scope'] == 'one_room' and meta['calibration_refit'] is False
         and meta['query_labels_read'] is False and w_sha(arrays[0][0]) == meta['W_sha256_fp64_le']
         and arrays[3][0] == meta['oof_selected_temperature'] and arrays[4][0] == meta['oof_selected_alpha'],
         f'{key}: invalid LOSO calibration or manifest binding')
    return meta, arrays


def index(rows, key, expected):
    result = {r[key]: r for r in rows}
    need(len(rows) == len(result) and set(result) == set(expected), f'invalid scope inventory for {key}')
    return result


def write_new(path, raw):
    with path.open('xb') as stream:
        stream.write(raw)
    need(path.read_bytes() == raw, f'output readback mismatch: {path}')
    return sha(raw)


def merged_pack(key, args, e3_row, e5_entry, e4_row, e2_row):
    family = 'dual' if key.startswith('dualteacher_') else 'hop3d'
    e4_root, e2_root = (args.e4_dual_root, args.loso_dual_root) if family == 'dual' else (args.e4_hop3d_root, args.loso_hop3d_root)
    loso, e2 = loso_e2(e2_root, key, e2_row)
    meta = ident(loso, key)
    e3, p3 = old_e3(args.e3_root, key, e3_row, meta)
    row, report_sha = e5_entry
    e5, p5 = site_e5(args.site_e5_root, key, row, report_sha, meta, p3['support_matrix_sha256'])
    e4, p4 = spectral_e4(e4_root, key, family, e4_row, meta, loso)
    p2 = {'manifest_sha256': E2_SHA[family], 'npz_sha256': e2_row['sha256'],
          'oof_evidence_sha256': loso['oof_evidence_sha256'], 'fit_mode': loso['final_fit']['mode']}
    names = (*E3_NAMES, *E5_NAMES, *E4_NAMES, E2_NAME)
    need(len(names) == len(set(names)) == 59, 'merged axis must contain 16+36+6+1 arms')
    order_sha = sha(canonical(list(names)))
    groups = (e3, e5, e4, e2)
    arrays = tuple(np.concatenate(col, axis=0) for col in zip(*groups))
    sources = {'E3': p3, 'E5_site': p5, 'E4_spectral': p4, 'E2_LOSO': p2}
    meta.update(branches=list(names), branch_order_sha256=order_sha, heads_by_source={'E3': 16, 'E5_site': 36, 'E4_spectral': 6, 'E2_LOSO': 1},
                sources=sources, W_layout='[head,feature,class] for raw_feat @ W; no transpose',
                old_queue_inputs_modified=False, query_labels_read=False, future_evaluation_only=True,
                E2_r1_alias_of_sealed_SGCA=key == R1 and p2['fit_mode'] == 'exact_sealed_raw_W_reuse')
    out = io.BytesIO()
    np.savez_compressed(out, schema=np.array(SCHEMA), metadata=np.array(canonical(meta).decode('ascii')),
                        name=np.array(names), **dict(zip(PARAMS, arrays)))
    raw = out.getvalue()
    read_names, read_meta, checked = head_arrays(raw, SCHEMA, key, len(names))
    need(read_names == names and read_meta == meta and all(np.array_equal(a, b) for a, b in zip(arrays, checked)),
         f'{key}: final round trip failed')
    seal = {'schema': SCHEMA + '_blueprint_merge_seal_v1', 'status': 'complete', 'scope': meta,
            'npz_sha256': sha(raw), 'npz_bytes': len(raw), 'shape': list(arrays[0].shape),
            'branch_order_sha256': order_sha, 'sources': sources,
            'heads': [{'name': name, 'W_sha256_fp64_le': w_sha(arrays[0][i]), 'head_sha256': head_sha(*(a[i] for a in arrays))}
                      for i, name in enumerate(names)]}
    return raw, seal


def main():
    need(sys.flags.isolated and sys.dont_write_bytecode, 'use python -I -B')
    p = argparse.ArgumentParser(description=__doc__)
    sources = ('e3-root', 'site-e5-root', 'site-e5-reports', 'e4-dual-root', 'e4-hop3d-root', 'loso-dual-root', 'loso-hop3d-root')
    for src in sources:
        p.add_argument('--' + src, type=Path, required=True)
    p.add_argument('--scope', choices=('all', *SCOPES), default='all')
    p.add_argument('--out-dir', type=Path, required=True)
    a = p.parse_args()
    out = a.out_dir.resolve()
    need(not out.exists() and out.parent.is_dir(), 'use a fresh output directory')
    for src in sources:
        field = src.replace('-', '_')
        path = getattr(a, field).resolve(strict=True)
        need(path.is_dir() and not out.is_relative_to(path), f'output may not be inside source {path}' if field != 'site_e5_reports'
             else f'output may not be inside the report directory {path}')
        setattr(a, field, path)
    batch = json.loads(bound(a.e3_root / 'batch_seal.json', E3_SHA))
    need(batch['schema'] == SCHEMA + '_batch' and batch['status'] == 'complete' and batch['scope_count'] == 15
         and batch['head_count'] == 780 and batch['support_only'] is True and batch['query_accessed'] is False,
         'invalid old E3 batch seal')
    e3 = index(batch['records'], 'scope', SCOPES)
    e5 = {}
    for file, digest in E5_REPORTS.items():
        report = json.loads(bound(a.site_e5_reports / file, digest))
        need(report['schema'] == E5_SCHEMA and report['status'] == 'complete'
             and report['query_or_checkpoint_accessed'] is False and report['raw_point_data_exported'] is False,
             'invalid site E5 report')
        for row in report['rows']:
            key = row['scope']['scope']
            need(key not in e5, 'duplicate site E5 scope')
            e5[key] = (row, digest)
    need(set(e5) == set(SCOPES), 'site E5 scope inventory differs')
    e4, e2 = {}, {}
    for family, r4, r2, scopes in (('dual', a.e4_dual_root, a.loso_dual_root, SCOPES[:5]),
                                  ('hop3d', a.e4_hop3d_root, a.loso_hop3d_root, SCOPES[5:])):
        b4 = json.loads(bound(r4 / 'batch_seal.json', E4_SHA[family]))
        b2 = json.loads(bound(r2 / 'manifest.json', E2_SHA[family]))
        need(b4['schema'] == 'hcis_fedfold_e4_spectral_support_batch_v1' and b4['status'] == 'complete'
             and b4['family'] == family and b4['no_query'] is True and b4['quantization'] is False,
             'invalid spectral batch seal')
        need(b2['schema'] == 'e2_loso_scalar_readouts_manifest_v1' and b2['status'] == 'complete'
             and b2['record_count'] == len(scopes) and b2['head_name'] == E2_NAME and b2['query_accessed'] is False,
             'invalid LOSO manifest')
        refs = index(b4['records'], 'key', [s.split('_', 1)[1] for s in scopes])
        e4.update({s: refs[s.split('_', 1)[1]] for s in scopes})
        e2.update(index(b2['records'], 'scope', scopes))
    keys = SCOPES if a.scope == 'all' else (a.scope,)
    # Do not commit any new files until every requested scope has passed.
    assets = []
    for key in keys:
        raw, seal = merged_pack(key, a, e3[key], e5[key], e4[key], e2[key])
        assets.append((key, raw, seal))
        print(f"{key}: {seal['shape']} {seal['npz_sha256']}", flush=True)
    out.mkdir(mode=0o700)
    records = []
    for key, raw, seal in assets:
        dest = out / key
        dest.mkdir(mode=0o700)
        npz_sha = write_new(dest / 'readouts.npz', raw)
        seal_sha = write_new(dest / 'seal.json', canonical(seal) + b'\n')
        records.append({'scope': key, 'path': key + '/readouts.npz', 'npz_sha256': npz_sha,
                        'seal_sha256': seal_sha, 'shape': seal['shape'], 'npz_bytes': seal['npz_bytes'],
                        'branch_order_sha256': seal['branch_order_sha256']})
    summary = {'schema': SCHEMA + '_blueprint_merge_batch_v1', 'status': 'complete', 'scope_count': len(records),
               'head_count': sum(r['shape'][0] for r in records), 'records': records,
               'branch_order_sha256': records[0]['branch_order_sha256'], 'source_validation': 'full bytes, each NPZ and parent seal',
               'merge_script_sha256': sha(Path(__file__).read_bytes()), 'query_accessed': False,
               'raw_data_accessed_or_copied': False, 'original_queues_modified': False}
    print('batch_seal_sha256=' + write_new(out / 'batch_seal.json', canonical(summary) + b'\n'), flush=True)


if __name__ == '__main__':
    main()
