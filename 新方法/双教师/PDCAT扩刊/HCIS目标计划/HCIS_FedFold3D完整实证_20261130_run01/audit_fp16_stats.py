"""Audit FP64 versus IEEE FP16 transport of E2 class/physical-room statistics."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import struct
import sys
from time import perf_counter

if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS'):
        os.environ[key] = '2'

import numpy as np


BASE_SHA = '32311d7306c7e979f17eb64b84e397eddbd394f930385c30e9da9809b1fc4dc4'
E2_INDEX = {
    'dualteacher': ('e2_dualteacher_sc200_k5_summary.json', '94c869da8f3c4dd659444317eec2c2d5c700f3c65b5eed34e95a60f360231fec'),
    'hop3d': ('e2_hop3d_summary.json', '7a934d447be34e70685c84979a36e45151365d26f947af7e1f9b733b47968048'),
}
HOT_SHA = '89647ad655fd6d88e6e0175b2435cde339dd5cc547e99e12deb9f6783dac360a'
PROBE = {
    'historical_report_sha256': '08d9a37ea20368face50dd10237d30e667e72a40c861b5b29ea2590356eba5df',
    'historical_source_sha256': 'a044dac70be8d503f22329b07274b1eeab9f95f7db0e0f1b79aa86e4ba7a5b15',
    'historical_source': '/chencen005/users/duqifei/HCIS_fedfold3d_probe_20261130_run01/tools/probe_b_fedsgca_cpu.py:416',
    'historical_probe_sites_not_in_the_dense_size': 194,
}
HEADER = struct.Struct('<4sH')
CLASS = struct.Struct('<HI')
PRECISIONS = {'FP64': ('<f8', b'G641'), 'FP16': ('<f2', b'G161')}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def read_bound(path, expected):
    data = path.read_bytes()
    need(sha(data) == expected, f'SHA-256 mismatch: {path}')
    return data


def baselines():
    path = Path(__file__).resolve().with_name('fed_baselines.py')
    read_bound(path, BASE_SHA)
    spec = importlib.util.spec_from_file_location('pinned_e2_cpu_loader', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    read_bound(path, BASE_SHA)
    need(module.RIDGE_REL == .01 and module.TEST_SEED == 20001130, 'unexpected E2 objective or split seed')
    return module


def no_paths(value):
    if isinstance(value, dict):
        return {k: no_paths(v) for k, v in value.items() if k not in ('file', 'path')}
    if isinstance(value, list):
        return [no_paths(v) for v in value]
    return value


def archived_evidence(root, family):
    index_name, digest = E2_INDEX[family]
    data = json.loads(read_bound(root / index_name, digest))
    rows = data['registrations']
    index = {r['key']: r['evidence'] for r in rows}
    need(len(rows) == len(index) == (5 if family == 'dualteacher' else 10)
         and data['formal_query_HM'] is None, 'unbound E2 evidence index')
    return index, {'file': index_name, 'sha256': digest}


def old_update_bytes(path):
    report = json.loads(read_bound(path, HOT_SHA))
    need(report['schema'] == 'hcis_sgca_int8_package_report_v1' and report['weight_shape'] == [256, 57],
         'wrong historical head package report')
    sizes = ('npz_bytes', 'gzip_bytes', 'coefficient_payload_bytes', 'scale_bytes', 'npz_sha256', 'gzip_sha256')
    return {'source': str(path), 'source_sha256': HOT_SHA, 'scope': report['scope'],
            'historical_final_head_package_not_statistics': True, 'reused_bytes_only': True,
            'payloads_loaded': False, 'accuracy_rerun': False,
            'formats': {k: {p: report['formats'][k][p] for p in sizes} for k in ('fp64', 'fp16', 'int8')}}


def le(values, dtype):
    return np.ascontiguousarray(values, dtype=dtype).tobytes()


def send(precision, class_ids, counts, values):
    dtype, tag = PRECISIONS[precision]
    with np.errstate(over='ignore', under='ignore'):
        cast = values.astype(dtype)
    need(np.isfinite(cast).all(), f'{precision}: FP overflow/nonfinite; no normalization, clipping, or precision fallback allowed')
    parts = [HEADER.pack(tag, len(class_ids))]
    for j, (c, n) in enumerate(zip(class_ids, counts)):
        parts.extend((CLASS.pack(int(c), int(n)), cast[j].tobytes(order='C')))
    loss = int(np.count_nonzero((cast == 0) & (values != 0)))
    return b''.join(parts), loss


def receive(precision, message, length, k):
    dtype, tag = PRECISIONS[precision]
    dt = np.dtype(dtype)
    magic, n = HEADER.unpack_from(message)
    stride = CLASS.size + length * dt.itemsize
    need(magic == tag and 0 < n <= k and len(message) == HEADER.size + n * stride, 'bad site wire envelope')
    ids, counts = np.empty(n, dtype=np.int64), np.empty(n, dtype=np.int64)
    values = np.empty((n, length), dtype=np.float64)
    for j in range(n):
        offset = HEADER.size + j * stride
        ids[j], counts[j] = CLASS.unpack_from(message, offset)
        need(ids[j] < k and counts[j] > 0 and (j == 0 or ids[j] > ids[j-1]), 'bad class ID or count')
        values[j] = np.frombuffer(message, dtype=dt, count=length, offset=offset + CLASS.size)
    need(np.isfinite(values).all(), 'decoded stats must be finite FP64')
    return ids, counts, values


def collect(x, y, rooms, k, base):
    d = x.shape[1]
    tri = np.triu_indices(d)
    p = len(tri[0])
    ix, counts = base.counts_by_room(y, rooms, k)
    sums = {name: np.zeros((k, p+d), dtype=np.float64) for name in PRECISIONS}
    rc = {name: np.zeros(k, dtype=np.int64) for name in PRECISIONS}
    total_points = {name: np.zeros(k, dtype=np.int64) for name in PRECISIONS}
    digests = {name: hashlib.sha256() for name in PRECISIONS}
    rounded_to_zero = dict.fromkeys(PRECISIONS, 0)
    sites = []
    for site, nrc in enumerate(counts):
        ss = ix == site
        xsite, ysite = x[ss], y[ss]
        classes = np.flatnonzero(nrc)
        # These are the E2 means, not a stabilization scale: both casts see the same FP64 stats.
        stats = np.empty((len(classes), p+d), dtype=np.float64)
        for j, label in enumerate(classes):
            v = xsite[ysite == label]
            stats[j, :p] = (v.T @ v)[tri] / len(v)
            stats[j, p:] = v.mean(axis=0, dtype=np.float64)
        header_bytes = HEADER.size + len(classes) * CLASS.size
        row = {'site_index': site, 'class_room_blocks': len(classes), 'site_point_count': len(ysite),
               'header_and_record_bytes': header_bytes, 'bytes': {}}
        for name in PRECISIONS:
            packet, zero_count = send(name, classes, nrc[classes], stats)
            c, count, decoded = receive(name, packet, p + d, k)
            need(np.array_equal(c, classes) and np.array_equal(count, nrc[classes]), 'wire ID/count changed')
            if name == 'FP64':
                need(np.array_equal(decoded, stats), 'FP64 serialization was not exact')
            sums[name][c] += decoded
            rc[name][c] += 1
            total_points[name][c] += count
            row['bytes'][name] = len(packet)
            digests[name].update(struct.pack('<Q', len(packet)))
            digests[name].update(packet)
            rounded_to_zero[name] += zero_count
        sites.append(row)
    stats, wires = {}, {}
    nsites = len(sites)
    expected = np.count_nonzero(counts, axis=0)
    for name in PRECISIONS:
        r = rc[name]
        need((r > 0).all() and np.array_equal(r, expected) and np.array_equal(total_points[name], counts.sum(axis=0)),
             'aggregate class-room counts or row counts changed')
        a = 1. / (k * r)
        mass = float(a @ r)
        need(abs(mass - 1.) <= 1e-12, 'class-room weights must have unit mass')
        g = np.zeros((d, d), dtype=np.float64)
        g[tri] = a @ sums[name][:, :p]
        g[(tri[1], tri[0])] = g[tri]
        h = (a[:, None] * sums[name][:, p:]).T.copy()
        stats[name] = (g, h)
        byte_counts = [v['bytes'][name] for v in sites]
        wires[name] = {'uplink_bytes': sum(byte_counts), 'uplink_messages': nsites,
                       'site_bytes_min_median_max': [min(byte_counts), float(np.median(byte_counts)), max(byte_counts)],
                       'sha256_of_messages_with_u64le_audit_lengths': digests[name].hexdigest(),
                       'nonzero_float_values_rounded_to_zero': rounded_to_zero[name]}
    return stats, wires, sites, expected, tri


def fit(g, h, base):
    d = len(g)
    rho = base.RIDGE_REL * float(np.trace(g)) / d
    need(g.dtype == h.dtype == np.float64 and rho > 0 and np.isfinite(rho), 'bad decoded FP64 system')
    eig = np.linalg.eigvalsh(g)
    tol = 64 * np.finfo(np.float64).eps * d * max(1., float(np.max(np.abs(eig))))
    system = g + rho * np.eye(d)
    try:
        np.linalg.cholesky(system)
        spd = True
    except np.linalg.LinAlgError:
        spd = False
    result = {'unregularized_gram_min_eigenvalue': float(eig[0]), 'gram_psd_numerical_tolerance': float(tol),
              'gram_negative_eigenvalues_below_tolerance': int(np.sum(eig < -tol)),
              'gram_is_psd_within_tolerance': bool(eig[0] >= -tol), 'trace_gram': float(np.trace(g)),
              'ridge_abs': rho, 'regularized_min_eigenvalue': float(eig[0] + rho),
              'regularized_cholesky_passed': spd, 'extra_psd_projection_used': False}
    if not spd or eig[0] + rho <= 0:
        result['status'] = 'not_a_positive_definite_ridge_objective_no_W_exported'
        return None, result
    w, solved = base.ridge_solve(g, h, base.RIDGE_REL)
    result.update(status='solved_without_psd_projection', residual_relative=solved['solver_rel_residual'])
    return w, result


def count_delivery(w, wire, n):
    d = 0
    if w is not None:
        blob = b'W641' + le(w, '<f8')
        restored = np.frombuffer(blob, '<f8', offset=4).reshape(w.shape)
        need(np.array_equal(restored, w), 'optional W downlink failed roundtrip')
        d = len(blob)
    wire.update(mandatory_fit_sync_phases=1, mandatory_fit_downlink_bytes=0,
                optional_final_FP64_W_logical_downlink_bytes=d if w is not None else None,
                optional_final_FP64_W_unicast_downlink_bytes=n*d if w is not None else None,
                total_with_optional_W_logical_broadcast=wire['uplink_bytes'] + d if w is not None else None,
                total_with_optional_W_unicast=wire['uplink_bytes'] + n*d if w is not None else None)


def evaluate_fit(x, y, rooms, k, base, heldout=None):
    oracle, weights, rc_oracle, fit_oracle = base.oracle(x, y, rooms, k)
    stats, wires, sites, rc, tri = collect(x, y, rooms, k, base)
    need(np.array_equal(rc, rc_oracle), 'wire R_c differs from original E2 objective')
    outputs, heads = {}, {}
    for name in PRECISIONS:
        g, h = stats[name]
        w, numerics = fit(g, h, base)
        heads[name] = w
        delta = {'G': base.delta(oracle[0], g), 'H': base.delta(oracle[1], h),
                 'W': base.delta(oracle[2], w) if w is not None else None}
        if name == 'FP64':
            need(w is not None and all(v['fro_relative'] < 1e-10 for v in delta.values()), 'FP64 transport does not reproduce E2 oracle')
        refer = oracle[0] + fit_oracle['lambda_actual'] * np.eye(len(g))
        outputs[name] = {'versus_central_E2': delta, 'solver': numerics,
                         'W_fp64le_sha256': sha(le(w, '<f8')) if w is not None else None,
                         'residual_of_W_in_original_central_system_relative':
                             float(np.linalg.norm(refer @ w - oracle[1]) / np.linalg.norm(oracle[1])) if w is not None else None}
        count_delivery(w, wires[name], len(sites))
    dense = np.concatenate((oracle[0][tri], oracle[1].ravel()))
    dense_single = {n: len(le(dense, dt)) for n, (dt, _) in PRECISIONS.items()}
    if k == 57:
        need(dense_single['FP16'] == 94976, 'unrecognized historical dense size')
    report = {'fit_rows': len(x), 'n_simulated_physical_sites': len(sites), 'class_room_blocks': int(rc.sum()),
              'min_max_rooms_per_class': [int(rc.min()), int(rc.max())],
              'same_original_R_c_for_both_precisions': True, 'central_E2_ridge_abs': fit_oracle['lambda_actual'],
              'summary_by_precision': outputs,
              'FP16_vs_FP64_wire_W': None if heads['FP16'] is None else base.delta(heads['FP64'], heads['FP16']),
              'network': {'by_precision': wires, 'shared_integer_metadata_bytes': sum(v['header_and_record_bytes'] for v in sites),
                           'per_site': sites,
                           'FP16_uplink_fraction_of_FP64': wires['FP16']['uplink_bytes'] / wires['FP64']['uplink_bytes'],
                           'single_dense_float_only_message_not_network_total_bytes': dense_single}}
    if heldout is not None:
        xx, yy = heldout
        score = {n: None if w is None else xx @ w for n, w in heads.items()}
        pm = {n: None if z is None else z.argmax(axis=1) for n, z in score.items()}
        raw = (xx @ oracle[2]).argmax(axis=1)
        need(np.array_equal(pm['FP64'], raw), 'FP64 holdout predictions differ from the E2 oracle')
        report['common_holdout_metrics'] = {n: None if pr is None else base.metric(pr, yy) for n, pr in pm.items()}
        report['FP16_vs_FP64_holdout_label_disagreements'] = None if pm['FP16'] is None else int(np.sum(pm['FP16'] != pm['FP64']))
        report['FP16_vs_FP64_holdout_score_error'] = None if score['FP16'] is None else base.delta(score['FP64'], score['FP16'])
    return report, oracle[2], weights


def evaluate_bank(scope, loaded, ref, e2_dir, base):
    began = perf_counter()
    bank, ident, archived = loaded
    x, y, rooms, _, k = base.validate(bank)
    doc = json.loads(read_bound(e2_dir / ref['file'], ref['sha256']))
    need(doc['schema'] == 'e2_room_topology_v1' and no_paths(ident) == no_paths(doc['input'])
         and doc['shape'] == {'rows': len(x), 'features': x.shape[1], 'classes': k}
         and x.shape[1] == 256 and k in (30, 57) and doc['boundaries']['query_or_query_labels_read'] is False,
         'did not reproduce sealed E2 support identity or dimensions')
    mask = base.split_rooms(y, rooms, k, base.TEST_SEED, 2)
    train, test = np.flatnonzero(mask), np.flatnonzero(~mask)
    fit_ref = base.split_info(y[train], rooms[train], train)
    test_ref = base.split_info(y[test], rooms[test], test)
    need(len(np.intersect1d(rooms[train], rooms[test])) == 0 and fit_ref == doc['support_scoring']['outer_fit']
         and test_ref == doc['support_scoring']['outer_evaluation'], 'authorized E2 holdout differs')
    held, _, _ = evaluate_fit(x[train], y[train], rooms[train], k, base, heldout=(x[test], y[test]))
    expected_top1 = doc['central_sgca']['outer_support']['pure_head']
    need(held['common_holdout_metrics']['FP64'] == expected_top1, 'common FP64 Top1 did not reproduce E2')
    full, w, weights = evaluate_fit(x, y, rooms, k, base)
    result = {'scope': scope, 'source_authority': ident, 'sealed_E2_evidence': ref, 'classes': k,
              'common_E2_room_holdout': {'train': fit_ref, 'test': test_ref, 'room_overlap': 0, 'seed': base.TEST_SEED,
                                         'E2_fp64_pure_top1_reproduced': True, 'query_metric': False},
              'outer_fit': held, 'full_support_fit': full}
    if archived is not None:
        d = base.delta(archived[0], w)
        need(d['fro_relative'] <= 1e-10 and np.allclose(weights, archived[1], rtol=1e-12, atol=0),
             'original 191-room sealed objective does not reproduce')
        result['legacy_191_room_archive_reproduction'] = {'central_W_difference': d, 'row_weights_match': True}
    s = full['network']['by_precision']
    f = held['common_holdout_metrics']['FP16']
    rel = full['FP16_vs_FP64_wire_W']
    print(f"{scope}: sites={full['n_simulated_physical_sites']} up {s['FP64']['uplink_bytes']} -> {s['FP16']['uplink_bytes']} B; "
          f"W relative={None if rel is None else rel['fro_relative']}; FP16 holdout={f}; "
          f"{perf_counter()-began:.2f}s", flush=True)
    return result


def main():
    need(sys.flags.isolated and sys.dont_write_bytecode, 'use python -I -B')
    p = argparse.ArgumentParser(description=__doc__)
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument('--history', type=Path)
    src.add_argument('--hop3d-root', type=Path)
    p.add_argument('--e2-dir', type=Path, required=True)
    p.add_argument('--key', default='all')
    p.add_argument('--legacy-head-report', type=Path)
    p.add_argument('--out', type=Path, required=True)
    args = p.parse_args()
    base = baselines()
    out = args.out.resolve()
    need(out.name.startswith('e2_fp16_stats_') and out.suffix == '.json' and not out.exists(),
         'choose a new e2_fp16_stats_*.json output')
    family = 'dualteacher' if args.history else 'hop3d'
    root = (args.history or args.hop3d_root).resolve(strict=True)
    directory = args.e2_dir.resolve(strict=True)
    ref, index = archived_evidence(directory, family)
    keys = tuple(sorted(ref)) if args.key == 'all' else (args.key,)
    need(set(keys) <= set(ref), 'scope not present in the sealed E2 matrix')
    hop = base.hop3d_report(root) if family == 'hop3d' else None
    results = []
    for key in keys:
        if hop is not None:
            loaded = base.hop3d_snapshot(root, key, hop[key])
        elif key == 'sc200_k5_r1':
            loaded = base.sealed_snapshot(root)
        else:
            loaded = base.dual_teacher_snapshot(root, int(key[-1]))
        results.append(evaluate_bank(f'{family}_{key}', loaded, ref[key], directory, base))
    projection = [{'scope': r['scope'], 'role': phase, 'precision': n}
                  for r in results for phase in ('outer_fit', 'full_support_fit') for n in PRECISIONS
                  if r[phase]['summary_by_precision'][n]['solver']['status'] != 'solved_without_psd_projection']
    report = {'schema': 'e2_class_room_stats_fp16_audit_v1', 'status': 'completed', 'family': family,
              'software': {'python': sys.version.split()[0], 'numpy': np.__version__, 'script_sha256': sha(Path(__file__).read_bytes()),
                           'verified_E2_loader_sha256': BASE_SHA, 'requested_BLAS_threads': 2,
                           'CUDA_VISIBLE_DEVICES': os.environ['CUDA_VISIBLE_DEVICES']},
              'source_E2_index': index, 'scope_count': len(results), 'registrations': results,
              'recipe': {'statistic': 'FP64 means of xx^T and x within each original class/physical room; one H column per class block',
                         'global_weight': 'one class-room mean times 1/(K * R_c), with R_c inferred as presence counts from distinct physical-site packets',
                         'FP16_precision': 'IEEE754 binary16 little endian; direct NumPy nearest-even cast of the same FP64 means; no scaling or clipping',
                         'solve': 'restore FP64 before reduction; unchanged gamma=.01 and rho=gamma*trace(decoded G)/D in each arm',
                         'PSD': 'report eigvalsh and Cholesky on the aggregate ridge system; no Gram projection, extra ridge or rescue precision; if not SPD, withhold Top1',
                         'top1': 'same sealed E2 whole-room support holdout, pure x@W, no retuning or fusion; not query HM',
                         'classification_on_unsupported_numeric_systems_omitted': projection},
              'wire': {'protocol': 'one application uplink per simulated room; fixed preagreed D/K; no real transport',
                       'header': '4 ASCII tag + u16 number of present classes',
                       'block': 'u16 class ID + u32 n_cr + upper triangle Gram means + mean feature RHS; n_cr is point count, one room per packet',
                       'layout': 'identical integer metadata for both float precisions; no per-site float scaling',
                       'size': 'actual bytes from encoded-and-decoded packets; file hashes are audit-only not wire overhead',
                       'exclusions': ['site addressing', 'network/TLS/retries', 'encoder and support provisioning'],
                       'dense_message_caution': {'57_class_FP16_float_only_single_dense_bytes': 94976,
                                                'counting_scope': 'one FP16 packed upper triangle plus one full dense H; no room multiplier or class-ID/header',
                                                'not_the_194_site_total': True, **PROBE},
                       'privacy': 'sufficient statistics and class/count metadata can reveal information; no privacy claim'},
              'limits': {'cpu_only': True, 'query_or_GT_read': False, 'cross_domain': False, 'model_training_run': False,
                         'new_INT8_execution': False, 'old_E2_modified': False, 'raw_support_or_W_persisted': False},
              'legacy_head_update_sizes': old_update_bytes(args.legacy_head_report) if args.legacy_head_report else None}
    with out.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
