#!/usr/bin/env python3
"""Append six sealed DP-FedAvg v2 readouts to the native, aligned 15-scope worker."""
from contextlib import contextmanager
import hashlib
import importlib.util
import io
import math
from pathlib import Path
import sys
import zipfile

import numpy as np


BLUEPRINT_WORKER_SHA = '907aa8647ce86fb84bfd11e8032c6b54d614d47440141c437e57484d3340dd4d'


def load_blueprint_worker():
    path = Path(__file__).resolve().with_name('query_multihead_aligned_matrix.py')
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != BLUEPRINT_WORKER_SHA:
        raise RuntimeError('unexpected frozen blueprint worker')
    spec = importlib.util.spec_from_file_location('hcis_fedavg_v2_blueprint', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    exec(compile(data, str(path), 'exec'), module.__dict__)
    return module


B = load_blueprint_worker()
A, M, C, need = B.A, B.M, B.C, B.need
ROOT = C.ROOT / 'HCIS_fedfold3d_dp_fedavg_export_20261130_run01.ckmGh3jk'
BATCH_SHA = {
    'dual': '7c69d1ced1ebac901076de8cf949158ce716c4f64bed6b3710a581a09e2cb0e0',
    'hop3d': 'ae0d4aa1b375c1b14e8c367bc686e142c5cf2f47a2e92e6b9a757f524cfce213',
}
EXPORTER_SHA = '3828b775dd730fe59e7787e5cfbb08349853ce3e3e25d7f979a9ed5fc1db98a8'
MATRIX_SHA = 'cbd7197be9eda791b4f63ae5394dbce09a5f1c180b00640b5a48836925e29fed'
SCHEMA = 'hcis_e4_dp_fedavg_full_fp64_candidates_v2'
VERSION = 'fedavg_one_local_ce_e4_weights_public_nag_l2_v2'
SCORE_CONTRACT = 'FP64 raw_feat @ W, native class axis, no intercept/fusion'
EPS = (0.5, 1, 2, 5, 10, 'inf')
EPS_TAGS = tuple(str(e).replace('.', 'p') for e in EPS)
WEIGHTS = tuple(f'W_eps{key}_dp_fedavg_v2' for key in EPS_TAGS)
BRANCHES = tuple(f'e4__dp_fedavg_v2__eps{key}' for key in EPS_TAGS)
# Hashes of the ordered native names and (name, raw ID) pairs, respectively.
AXIS = {
    'sc200': ('99847a46765901f1793b1104aeac076ad3198c4209fa8d3e12e52c6971aacfe7',
              '4a5877f1b60c146019c744280fa33d025f39f663af6d82cc935614ebe58125cb'),
    'scpp': ('716d7533e2d1d238495fc68c1c4bb3e1e849bc2e0f289a10311c5518d46eb2d6',
             '5a6d6ba17a94ced5f2c7c9e87ef350c53a8e252c202cf750ad10a7a0f7b041d2'),
}
MAX_BYTES = 4 * 1024**2


def load_batches():
    batches = {}
    for family, digest in BATCH_SHA.items():
        folder = B.read_directory(ROOT / (family + '_evidence'))
        seal_path = folder / 'batch_seal.json'
        batch = M.bound_json(seal_path, digest)
        prefix = 'dualteacher_' if family == 'dual' else 'hop3d_'
        want = tuple(scope[len(prefix):] for scope in M.SCOPES if scope.startswith(prefix))
        rows = batch['records']
        need(batch['schema'] == SCHEMA and batch['status'] == 'complete' and batch['family'] == family
             and batch['matrix_script_sha256'] == MATRIX_SHA and batch['exporter_sha256'] == EXPORTER_SHA
             and batch['only_candidate_draw'] == 0 and batch['fixed_seed_internal_only'] is True
             and batch['gpu_used'] is False and batch['query_accessed'] is False
             and tuple(row['key'] for row in rows) == want,
             f'{family}: wrong DP-FedAvg v2 batch or scope axis')
        for row in rows:
            need(all(C.DIGEST.fullmatch(row[k]) for k in ('seal_sha256', 'npz_sha256')),
                 'invalid scope asset SHA-256')
            batches[prefix + row['key']] = folder, seal_path, digest, batch, row
    need(set(batches) == set(M.SCOPES), 'the two DP batches must bind the original fifteen scopes')
    return batches


def verify_axis(meta, scope):
    axis = meta['axis']
    names, ids = axis['class_names'], axis['raw_class_ids']
    actual = (C.sha(C.json_bytes(names)), C.sha(C.json_bytes(list(zip(names, ids)))))
    need(axis['class_order'] == 'base_first_native_local_indices' and axis['native_base_classes'] == 12
         and axis['local_class_ids'] == list(range(scope.classes)) and len(names) == len(set(names)) == scope.classes
         and len(ids) == len(set(ids)) == scope.classes and all(type(i) is int for i in ids)
         and tuple(axis[k] for k in ('class_order_sha256', 'ordered_name_raw_id_pairs_sha256')) == actual == AXIS[scope.ds],
         f'{scope.name}: DP-FedAvg v2 class columns are not the original native base-first axis')


def read_weights(path, meta):
    rows = meta['heads']
    need(tuple((r['array'], r['epsilon']) for r in rows) == tuple(zip(WEIGHTS, EPS)),
         'DP-FedAvg v2 epsilon or coefficient order differs')
    for i, row in enumerate(rows):
        cal = row['calibration']
        clean = EPS[i] == 'inf'
        need(row['draw_index'] == 0 and row['seed_coordinates'] == (
             None if clean else [meta['noise_seed'], meta['noise_scope_id'], 0x46554C4C, i, 0]),
             'DP-FedAvg v2 full support draw differs')
        need((cal['sigma'] == 0 and cal['delta'] is None and cal['no_noise_not_DP'] is True) if clean else
             (math.isfinite(cal['sigma']) and cal['sigma'] > 0 and cal['delta'] == 1e-5),
             'invalid DP-FedAvg v2 finite-noise/clean marker')
    size = C.regular(path).stat().st_size
    need(0 < size <= MAX_BYTES and size == meta['npz_bytes'], 'DP-FedAvg v2 NPZ size differs')
    data = C.bound_bytes(path, meta['npz_sha256'])
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        need(archive.namelist() == [w + '.npy' for w in WEIGHTS]
             and sum(r.file_size for r in archive.infolist()) <= MAX_BYTES, 'wrong DP-FedAvg v2 NPZ members')
    result = {}
    with np.load(io.BytesIO(data), allow_pickle=False, max_header_size=4096) as z:
        for branch, name, row in zip(BRANCHES, WEIGHTS, rows):
            w = z[name]
            need(list(w.shape) == meta['shape'] and w.dtype == np.dtype('<f8') and w.flags.c_contiguous
                 and np.isfinite(w).all() and C.sha(w.tobytes(order='C')) == row['W_sha256_le_f64_C'],
                 f'{branch}: invalid FP64 coefficients or weight SHA-256')
            k = w.shape[1]
            result[branch] = (w, np.zeros(k, dtype='<f8'), np.ones(k, dtype=bool), 1.0, 1.0)
    return result


def append_fedavg(scope, args, blueprint_row, selected):
    folder, batch_path, batch_sha, batch, row = selected
    seal_path = folder / scope.name / 'seal.json'
    npz_path = seal_path.with_name('readouts.npz')
    meta = M.bound_json(seal_path, row['seal_sha256'])
    want = dict(schema=SCHEMA, status='complete', scope=scope.name, key=scope.name.split('_', 1)[1],
                family='dual' if scope.family == 'dualteacher' else scope.family, dataset=M.DATASETS[scope.ds][0],
                shot=5, registration=scope.registration, encoder_sha256=scope.checkpoint_sha,
                model_state_sha256=scope.state_sha, support_seal_sha256=scope.support_seal_sha,
                shape=[C.D, scope.classes], dtype='<f8', matrix_script_sha256=MATRIX_SHA,
                version=VERSION, fit_partition='full_authorized_support', score_contract=SCORE_CONTRACT,
                npz_sha256=row['npz_sha256'], formal_rounds=row['rounds'])
    need(all(meta.get(key) == value for key, value in want.items()) and meta['support_only'] is True
         and meta['query_accessed'] is False and meta['e4_parity_verified'] is True
         and meta['fixed_rng_internal_experiment_not_DP_release'] is True,
         f'{scope.name}: DP-FedAvg v2 support, checkpoint, state or scoring identity differs')
    verify_axis(meta, scope)
    blueprint_path = args.blueprint_root / scope.name / 'seal.json'
    origin = M.bound_json(blueprint_path, blueprint_row['seal_sha256'])['sources']['E4_spectral']
    need(meta['e4_spectral_summary_sha256'] == origin['summary_sha256']
         and meta['e4_full_candidates_reference_sha256'] == origin['npz_sha256']
         and batch['E4_batch_seal_sha256'] == origin['batch_seal_sha256'],
         f'{scope.name}: DP-FedAvg v2 was not paired with the same frozen spectral archive')
    assets = {batch_path: batch_sha, seal_path: row['seal_sha256'], npz_path: row['npz_sha256']}
    if scope.name == M.SCOPES[0]:
        path = folder / 'sc200_k5_r1_support_v2.json'
        digest = batch['additional_r1_v2_support_sha256']
        report = M.bound_json(path, digest)
        need(meta['v2_support_sha256'] == digest and report['status'] == 'completed'
             and report['query_accessed'] is False and report['support_only'] is True
             and report['formal_rounds'] == row['rounds'], 'r1-specific support provenance differs')
        assets[path] = digest
    old = scope.readouts
    expected = 95 if scope.name == M.SCOPES[0] else 94
    need(tuple(old.extra) == B.EXTRAS and len(old.branches) == expected and expected + len(BRANCHES) <= A.MAX_BRANCHES
         and not set(old.branches).intersection(BRANCHES), 'DP-FedAvg v2 must extend the original branch axis exactly once')
    extra = {**old.extra, **read_weights(npz_path, meta)}
    scope.readouts = A.AlignedReadouts(old.e2, old.e4, {**old.asset_sha256, **{str(p): d for p, d in assets.items()}},
                                      extra, A.ordered_branch_sha256(extra), old.parent_fit_seal_sha256)
    scope.assets.update(assets)
    scope.dp_fedavg_v2 = dict(batch_sha256=batch_sha, scope_seal_sha256=row['seal_sha256'], npz_sha256=row['npz_sha256'],
                             previous_branches_count=expected, previous_branch_order_sha256=A.ordered_branch_sha256(old.branches),
                             extra_branch_order_sha256=scope.readouts.extra_branch_order_sha256,
                             added_branch_order_sha256=A.ordered_branch_sha256(BRANCHES),
                             added_branches=list(BRANCHES), local_class_axis_sha256=AXIS[scope.ds][1],
                             formal_rounds=row['rounds'], rng_fixed_internal_not_dp_release=True,
                             score_rule='pure FP64 raw feature @ W argmax; no intercept or fusion')


@contextmanager
def extension():
    # The frozen CLI and GPU launcher checks stay in the blueprint worker.
    base_prepare, base_describe, base_write = B.prepare, B.describe, M.write_set
    batches = None

    def prepare(args, name, row):
        nonlocal batches
        scope, *rest = base_prepare(args, name, row)
        if batches is None:
            batches = load_batches()
        append_fedavg(scope, args, row, batches[name])
        if args.out is not None:
            path = Path(__file__).resolve(strict=True)
            scope.assets[path] = digest = C.file_sha(path)
            scope.readouts.asset_sha256[str(path)] = digest
        return scope, *rest

    def describe(scope, rows, manifest_sha, record):
        info = base_describe(scope, rows, manifest_sha, record)
        return dict(info, extra_branch_order_sha256=scope.readouts.extra_branch_order_sha256,
                    locked_blueprint_worker_sha256=BLUEPRINT_WORKER_SHA, dp_fedavg_v2=scope.dp_fedavg_v2)

    def write(out, scope, rows, infer, final_meta):
        def v2_meta():
            return dict(final_meta(), locked_blueprint_worker_sha256=BLUEPRINT_WORKER_SHA,
                        dp_fedavg_v2=scope.dp_fedavg_v2)
        return base_write(out, scope, rows, infer, v2_meta)

    try:
        B.prepare, B.describe, M.write_set = prepare, describe, write
        yield
    finally:
        B.prepare, B.describe, M.write_set = base_prepare, base_describe, base_write


def main(argv=None):
    need(sys.flags.isolated and sys.dont_write_bytecode, 'invoke with Python -I -B')
    with extension():
        B.main(argv)


if __name__ == '__main__':
    main()
