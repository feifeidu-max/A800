"""Export one support-only FP64 LOSO-calibrated head per sealed registration.

Run with python -I -B. Supply --oof JSON-path SHA256 (repeatable), exactly one
support source, and a new --out-dir. The selected one-room/one-site recipe is
reused without calibration, query reads, or changes to any parent artifact.
"""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import sys
import zipfile

if __name__ == '__main__':
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
                'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[key] = '2'

import numpy as np


HEAD = 'e2__loso__scalar_calibrated'
SCHEMA = 'e2_readouts_v1'
OOF_CODE_SHA = 'd6c0f23d499b2ecd9bce769b331d4af8f948b5664781e081238475d3e104b342'
SCPP_LOADER_SHA = 'b3c7b0de871a8a3cc9080b718bc119adb2e413060363f5c98308c027093b3e4b'
HEX = re.compile('[0-9a-f]{64}')
FIELDS = ('schema', 'metadata', 'name', 'W', 'bias', 'class_valid', 'temperature', 'alpha')
BASE = Path(__file__).resolve().parent


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


def doc_bytes(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=True, allow_nan=False,
                      separators=(',', ':')).encode('ascii')


def verified_bytes(path, digest):
    need(bool(HEX.fullmatch(digest)), 'expected SHA-256')
    raw = path.read_bytes()
    need(sha(raw) == digest, f'input SHA-256 mismatch: {path}')
    return raw


def module(filename, digest):
    path = BASE / filename
    ns = {'__file__': str(path), '__name__': '_read_only_' + path.stem}
    exec(compile(verified_bytes(path, digest), str(path), 'exec'), ns)
    return ns


def authority(ident, baselines):
    dataset, shot, registration, encoder = (ident[x] for x in ('dataset', 'shot', 'registration', 'encoder_sha256'))
    need(dataset in ('ScanNet200', 'ScanNet++') and shot == 5 and type(registration) is int and 1 <= registration <= 5
         and ident['row_alignment_and_whitelist_verified'] is True, 'not an authorized k5 support scope')
    archive = ident.get('archive_sha256')
    parents = {}
    if archive is not None:
        need(archive == baselines.ARCHIVE and dataset == 'ScanNet200' and registration == 1
             and encoder == archive['checkpoint'], 'wrong legacy 191-room archive identity')
        source, support_seal, state = baselines.DUAL_SOURCE, archive['cache'], archive['state']
        parents = {'source_cache': support_seal, 'selection': archive['select']}
    else:
        need(ident['role'] == 'train_support' and ident['class_order'] == 'base_first_native_local_indices'
             and ident['native_base_classes'] == 12, 'unsupported data role or model class order')
        source, support_seal, state = (ident[x] for x in ('source_model', 'seal_sha256', 'model_state_sha256'))
        parents['support'] = support_seal
    family = {baselines.DUAL_SOURCE: 'dualteacher', baselines.HOP_SOURCE: 'hop3d'}[source]
    ds, classes = {'ScanNet200': ('sc200', 57), 'ScanNet++': ('scpp', 30)}[dataset]
    input_hashes = {role: item['sha256'] for role, item in ident.get('files', {}).items()}
    if 'support_npz' in ident:
        input_hashes['support_npz'] = ident['support_npz']['sha256']
    for key in ('whitelist_sha256', 'support_manifest_sha256', 'plan_sha256', 'identity_sha256'):
        if key in ident:
            input_hashes[key] = ident[key]
    need(input_hashes and all(HEX.fullmatch(v) for v in [encoder, state, *parents.values(), *input_hashes.values()]),
         'missing hash-bound support assets')
    return {'scope': f'{family}_{ds}_k5_r{registration}', 'dataset': dataset, 'shot': 5, 'registration': registration,
            'source_model': source, 'encoder_sha256': encoder, 'model_state_sha256': state,
            'support_seal_sha256': support_seal, 'support_parent_seals': parents,
            'support_asset_sha256': input_hashes, 'local_classes': classes, 'native_base_classes': 12,
            'class_order': 'frozen checkpoint native local indices [0,K)', 'support_only': True,
            'query_accessed': False, 'query_labels_read': False}


def close(a, b):
    return math.isclose(a, b, rel_tol=1e-10, abs_tol=1e-12)


def sealed_recipe(doc, run, oof, base):
    need(doc['schema'] == 'fedsgca_distributed_loso_oof_v1' and doc['status'] == 'completed'
         and doc['scope']['query_or_query_labels_read'] is False and doc['scope']['formal_query_HM'] is None
         and doc['recipe']['gamma'] == list(oof['GAMMA']) and doc['recipe']['alpha'] == list(oof['ALPHA'])
         and doc['recipe']['unique_candidates'] == 13 and doc['recipe']['interior_bisections'] == oof['BISECTIONS']
         and doc['recipe']['inverse_temperature_bounds'] == [oof['LO'], oof['HI']]
         and doc['recipe']['tie_nll_tol'] == oof['TIE'] and doc['blueprint_sha256'] == oof['BLUEPRINT_SHA']
         and doc['software']['baseline_loader_sha256'] == oof['BASELINES_SHA']
         and doc['software']['score_calibration_operators_sha256'] == oof['OPERATORS_SHA']
         and doc['software']['ridge_core_sha256'] == oof['RIDGE_CORE_SHA'], 'unverified OOF procedure')
    v = run['topologies']['one_room']
    need(run['original_support_scope'] is True and v['exact_fold_scope'] == 'whole physical room'
         and v['simulated_sites'] == v['rooms'] == run['physical_rooms']
         and v['folds_with_any_missing_training_class'] == 0
         and v['calibration_parity']['same_lambda_alpha'] is True
         and v['calibration_parity']['same_temperature_within_tolerance'] is True
         and v['calibration_parity']['grid_nll_max_abs'] <= 1e-12, 'unverified physical-room OOF evidence')
    selected = v['federated_selection']
    central = v['same_objective_central_selection']
    g, t, a = (selected[k] for k in ('lambda_rel', 'temperature', 'alpha'))
    need((g, a) == (central['lambda_rel'], central['alpha'])
         and ((g is None and t is None and a == 0.) or
              (g in oof['GAMMA'] and a in oof['ALPHA'][1:] and t > 0. and close(t, central['temperature'])))
         and len(selected['grid']) == 13 and close(selected['selected_nll'], central['selected_nll']),
         'unverified OOF winner')
    return authority(run['input'], base), v, (g, t, a)


def fitted_head(data, run, fit_doc, recipe, oof, base):
    bank, ident, archive = data
    x, y, rooms, p0, k = oof['validate_scope'](bank, base)
    d = x.shape[1]
    need((len(x), d, k, len(np.unique(rooms))) ==
         (run['support_rows'], run['feature_dim'], run['class_count'], run['physical_rooms']), 'support shape differs from OOF')
    tri = np.triu_indices(d)
    rows, info = base.partition(y, rooms, k, 'one_room', 10)
    need(info['room_to_site_sha256_sorted_physical_room_order'] == fit_doc['assignment_sha256'], 'different room partition')
    total = np.zeros((k, len(tri[0]) + d))
    rc = np.zeros(k, dtype=np.int64)
    for ix in rows:
        site = oof['Site'](x[ix], y[ix], rooms[ix], p0[ix], k, tri)
        ids, local_rc, packed = oof['decode_stats'](site.stats(), d, k, len(tri[0]))
        rc[ids] += local_rc
        total[ids] += packed
    gram, rhs, counts, _, mass = oof['weighted_system'](total, rc, tri, d, k)
    central, _, central_rc, _ = base.oracle(x, y, rooms, k)
    need(np.array_equal(counts, central_rc) and abs(mass - 1.) <= 1e-12 and (rc >= 2).all()
         and [int(rc.min()), int(rc.max())] == fit_doc['full_class_rooms_min_max'], 'final SGCA class-room coverage differs')
    for measured, oracle in zip((gram, rhs), central[:2]):
        need(oof['diff'](measured, oracle)['fro_relative'] <= 1e-10, 'final G/H differs from central')
    g, t, a = recipe
    if g is None:
        return np.zeros((d, k), dtype='<f8'), {'mode': 'source_only_selected_no_adaptation', 'ridge_actual': None}
    w, ridge, residual = oof['solve'](gram, rhs, g)
    oracle_w, oracle_ridge, _ = oof['solve'](*central[:2], g)
    difference = oof['diff'](oracle_w, w)
    reconstructed = fit_doc['full_fit_vs_central']['W_by_gamma'][str(g)]
    need(difference['fro_relative'] <= 1e-10 and close(ridge, reconstructed['ridge'])
         and close(oracle_ridge, reconstructed['central_ridge']), 'final W or ridge parity failed')
    proof = {'mode': 'full_support_class_room_refit', 'ridge_actual': ridge, 'trace_G': float(np.trace(gram)),
             'relative_solver_residual': residual, 'full_vs_central_W': difference}
    if archive is not None:
        w0, _, t0, a0 = archive
        raw_sha = sha(np.ascontiguousarray(w0, dtype='<f8').tobytes())
        delta = oof['diff'](w0, w)
        need(g == .01 and a == a0 and t == t0 and raw_sha == base.ARCHIVE['readout']
             and delta['fro_relative'] <= 1e-10 and delta['max_abs'] <= 1e-11, 'cannot reuse sealed legacy W/T/alpha')
        w = w0
        proof.update(mode='exact_sealed_raw_W_reuse', archived_W_sha256_fp64_le=raw_sha,
                     full_refit_vs_archived_W=delta, archived_temperature=t0, archived_alpha=a0)
    return np.ascontiguousarray(w, dtype='<f8'), proof


def archive_bytes(items):
    stream = io.BytesIO()
    with zipfile.ZipFile(stream, 'w', compression=zipfile.ZIP_STORED) as out:
        for key in FIELDS:
            block = io.BytesIO()
            np.lib.format.write_array(block, items[key], version=(1, 0), allow_pickle=False)
            member = zipfile.ZipInfo(key + '.npy', date_time=(1980, 1, 1, 0, 0, 0))
            member.create_system, member.external_attr = 3, 0o600 << 16
            out.writestr(member, block.getvalue())
    return stream.getvalue()


def make_pack(w, scope, fit, recipe, oof_digest, doc, run, base):
    g, t, a = recipe
    meta = dict(scope, branches=[HEAD], gamma=g, oof_selected_temperature=t, oof_selected_alpha=a,
                support_rows=run['support_rows'], physical_rooms=run['physical_rooms'], oof_fold_scope='one_room',
                oof_evidence_sha256=oof_digest, oof_runner_sha256=doc['software']['script_sha256'],
                calibration_refit=False, final_fit=fit, formal_query_status='not_verified',
                W_sha256_fp64_le=sha(w.tobytes(order='C')))
    items = dict(schema=np.array(SCHEMA), metadata=np.array(doc_bytes(meta).decode('ascii')),
                 name=np.array([HEAD]), W=w[None], bias=np.zeros((1, w.shape[1]), dtype='<f8'),
                 class_valid=np.ones((1, w.shape[1]), dtype=bool), temperature=np.array([t or 1.], dtype='<f8'),
                 alpha=np.array([a], dtype='<f8'))
    raw = archive_bytes(items)
    need(raw == archive_bytes(items), 'non-deterministic archive encoding')
    heads, roundtrip = base.load_readouts(io.BytesIO(raw))
    need(tuple(heads) == (HEAD,) and roundtrip == meta and np.array_equal(heads[HEAD][0], w)
         and heads[HEAD][0].dtype == np.dtype('<f8') and heads[HEAD][3:] == (t or 1., a), 'invalid single-head NPZ')
    return raw, meta


def main():
    need(sys.flags.isolated and sys.dont_write_bytecode, 'run with -I -B')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--oof', action='append', nargs=2, required=True, metavar=('JSON', 'SHA256'))
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument('--history', type=Path, help='original sealed dual-teacher ScanNet200 history')
    source.add_argument('--hop3d-root', type=Path)
    source.add_argument('--dual-scpp-support', type=Path, help='one future closed ScanNet++ dual-teacher support directory')
    p.add_argument('--support-seal-sha256', help='required with --dual-scpp-support')
    p.add_argument('--out-dir', type=Path, required=True)
    args = p.parse_args()
    oof = module('fed_oof_calibration.py', OOF_CODE_SHA)
    base = oof['load_baselines']()
    out = args.out_dir.resolve()
    need(not out.exists() and out.parent.is_dir(), 'write only to a new output directory')
    need(bool(args.dual_scpp_support) == bool(args.support_seal_sha256), 'specify the pending support seal only with --dual-scpp-support')
    root = (args.history or args.hop3d_root or args.dual_scpp_support).resolve(strict=True)
    hop = base.hop3d_report(root) if args.hop3d_root is not None else {}
    pending = None
    if args.dual_scpp_support is not None:
        pending = module('support_dual_scpp.py', SCPP_LOADER_SHA)['load_e2_support'](root, args.support_seal_sha256)
    pending_key = authority(pending[1], base)['scope'] if pending else None
    packs = {}
    for filename, digest in args.oof:
        doc = json.loads(verified_bytes(Path(filename).resolve(strict=True), digest))
        for run in doc['registration_runs']:
            scope, fit_doc, recipe = sealed_recipe(doc, run, oof, base)
            key, r = scope['scope'], scope['registration']
            if pending_key is not None and key != pending_key:
                continue
            need(key not in packs, 'multiple OOF selections for ' + key)
            if args.history is not None:
                need(key.startswith('dualteacher_sc200_'), 'wrong model or dataset for local history')
                data = base.sealed_snapshot(root) if r == 1 else base.dual_teacher_snapshot(root, r)
            elif args.hop3d_root is not None:
                subkey = key.removeprefix('hop3d_')
                need(subkey in base.HOP_KEYS and key.startswith('hop3d_'), 'wrong model or dataset for HOP3D root')
                data = base.hop3d_snapshot(root, subkey, hop[subkey])
            else:
                data = pending
            need(authority(data[1], base) == scope, 'OOF and support parents do not match for ' + key)
            w, fit = fitted_head(data, run, fit_doc, recipe, oof, base)
            raw, meta = make_pack(w, scope, fit, recipe, digest, doc, run, base)
            packs[key] = (raw, meta)
            print(f"{key}: {fit['mode']} {sha(raw)}", flush=True)
    need(bool(packs), 'no matching sealed OOF recipe')
    out.mkdir()
    records = []
    for key, (raw, meta) in sorted(packs.items()):
        name = key + '_loso_scalar_readout.npz'
        with (out / name).open('xb') as f:
            f.write(raw)
        records.append(dict(meta, file=name, sha256=sha(raw), bytes=len(raw)))
    manifest = {'schema': 'e2_loso_scalar_readouts_manifest_v1', 'status': 'complete', 'record_count': len(records),
                'head_name': HEAD, 'npz_schema': SCHEMA, 'exporter_sha256': sha(Path(__file__).read_bytes()),
                'oof_utility_sha256': OOF_CODE_SHA, 'support_loader_sha256': oof['BASELINES_SHA'],
                'python': sys.version.split()[0], 'numpy': np.__version__, 'blas_threads_requested': 2,
                'query_accessed': False, 'query_labels_read': False, 'raw_support_written': False,
                'records': records}
    with (out / 'manifest.json').open('xb') as f:
        f.write(doc_bytes(manifest) + b'\n')


if __name__ == '__main__':
    main()
