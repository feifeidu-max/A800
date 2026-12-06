#!/usr/bin/env python3
"""Fit E2, E4 and E3/E5 point controls from completed, sealed ScanNet++ support.

Run with python -I -B. No dataset, checkpoints, GPU, network or waiting.
"""
import argparse
from contextlib import contextmanager
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import time
from types import ModuleType, SimpleNamespace


ROOT = Path('/chencen005/users/duqifei')
STAGE = ROOT / 'hcis_fedfold_full_20261130_run01.k27jyP'
BATCH = 'scpp_dual_support_batch/completed.json'
KEYS = tuple(f'scpp_k5_r{r}' for r in range(1, 6))
THREADS = ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS', 'BLIS_NUM_THREADS',
           'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')
D, K, BASE, SITES = 256, 30, 12, 10
E5_ROLE = 'original_point_corruption_control_only'
HEX = re.compile(r'[0-9a-f]{64}')
MAX_JSON = 16 * 1024**2
RAW_IDS = (0, 2, 4, 1, 3, 14, 15, 5, 70, 6, 9, 21, 17, 13, 11, 56, 19, 45, 16, 81, 48, 7,
           27, 61, 28, 18, 37, 24, 38, 76)
CODE = {
    'support_dual_scpp': 'b3c7b0de871a8a3cc9080b718bc119adb2e413060363f5c98308c027093b3e4b',
    'fed_baselines': '32311d7306c7e979f17eb64b84e397eddbd394f930385c30e9da9809b1fc4dc4',
    'dp_readout': '8b76354124ddf3fb431d7790fdcf9b6507df1740b687607091e73db5d4b1d46a',
    'elastic_robust': '9e3907e15d52c5ac7d4613b6d6ead5cd297a7949cb7973819802fdcf7dd0e38a',
    'export_elastic_readouts': '5c8ed629b98f7c3e61b3a9fc732ee831ac617c5d33546e3a0a84ac7ce70267d4',
}
E2_NAMES = ('sgca_central', 'central_uniform_ridge') + tuple(
    f'{t}__{m}' for t in ('iid', 'dirichlet_b01', 'dirichlet_b05', 'one_room')
    for m in ('sgca', 'local_only', 'fedavg', 'fedprox', 'fedproto'))
E4_NAMES = ('W_epsinf_clip_only', 'W_unclipped_probe_reference') + tuple(
    f'W_eps{e}_{m}' for e in ('0p5', '1', '2', '5', '10') for m in ('naive', 'second_order'))


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path, expected=None, limit=MAX_JSON):
    need(path.is_absolute() and path.resolve(strict=True) == path and path.is_file(), f'unsafe input: {path}')
    with path.open('rb') as handle:
        raw = handle.read(limit + 1)
    need(0 < len(raw) <= limit and (expected is None or sha(raw) == expected), f'input hash/size mismatch: {path}')
    return raw


def read_json(path, expected=None):
    raw = read(path, expected)

    def unique(pairs):
        result = dict(pairs)
        need(len(result) == len(pairs), 'duplicate JSON field')
        return result

    return json.loads(raw, object_pairs_hook=unique), sha(raw)


def publish(path, payload):
    with path.open('xb') as handle:
        handle.write(payload)
    actual = sha(read(path))
    need(actual == sha(payload), f'output readback failed: {path}')
    return {'path': str(path), 'sha256': actual}


def result_file(path):
    return {'path': str(path), 'sha256': sha(read(path))}


def authorized_inputs(stage, batch=None, batch_sha=None, support=None, seal_sha=None):
    expected = {key: stage / f'{key}_dual_support/result' for key in KEYS}
    if batch is not None:
        need(batch == stage / BATCH and support is None and seal_sha is None, 'not the official support batch path')
        need(batch_sha is None or HEX.fullmatch(batch_sha), 'invalid expected batch SHA-256')
        doc, digest = read_json(batch, batch_sha)
        rows = doc['rows']
        need(doc['status'] == 'complete' and tuple(row['key'] for row in rows) == KEYS,
             'official support batch has not completed all five registrations')
        need(all(row['result_dir'] == str(expected[key]) and type(row['returncode']) is int
                 and row['returncode'] == 0 and row['support_complete'] is True
                 and isinstance(row['seal_sha256'], str) and HEX.fullmatch(row['seal_sha256'])
                 for key, row in zip(KEYS, rows)), 'batch has a failed, redirected or unbound support result')
        return ([(key, expected[key], row['seal_sha256']) for key, row in zip(KEYS, rows)],
                {'mode': 'official_batch', 'path': str(batch), 'sha256': digest})
    matches = [key for key, path in expected.items() if support == path]
    need(len(matches) == 1 and batch_sha is None and seal_sha and HEX.fullmatch(seal_sha),
         'single registration requires its official result directory and external support seal SHA-256')
    return [(matches[0], support, seal_sha)], {'mode': 'single_seal', 'path': str(support / 'seal.json'), 'sha256': seal_sha}


def set_cpu(n):
    os.environ['CUDA_VISIBLE_DEVICES'] = ''
    for name in THREADS:
        os.environ[name] = str(n)


def load_dependencies(here):
    set_cpu(1)
    modules = {}
    for name, digest in CODE.items():
        file = here / (name + '.py')
        payload = read(file, digest, 1024**2)
        mod = ModuleType('_hcis_scpp_cpu_' + name)
        mod.__file__ = str(file)
        sys.modules[mod.__name__] = mod
        exec(compile(payload, str(file), 'exec'), mod.__dict__)
        modules[name] = mod
    set_cpu(1)  # dp_readout sets its own defaults when imported.
    return SimpleNamespace(**modules)


@contextmanager
def blas(elastic, n):
    set_cpu(n)
    try:
        with elastic.threadpool_limits(limits=n, user_api='blas'):
            yield
    finally:
        set_cpu(1)


def install_input_guard(stage, rows, source, out, here, members):
    allowed = {here / (name + '.py') for name in CODE} | {Path(__file__).resolve(), Path(source['path'])}
    allowed.update(p / name for _, p, _ in rows for name in ('seal.json', *members))
    protected = (ROOT / 'from_home', ROOT / 'open3dis_cache', ROOT / 'work2_recovery_20261118_v1/repo',
                 Path('/datasets'), Path('/chencen005/server_management/datasets'))
    write = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND

    def audit(event, args):
        if event != 'open' or not isinstance(args[0], (str, bytes)):
            return
        path = Path(os.path.abspath(os.fsdecode(args[0])))
        need(path.name not in {'segment.npy', 'segment100.npy', 'segment200.npy', 'instance.npy'}
             and not any(p in path.parents for p in protected), 'dataset, checkpoint and checkout reads are forbidden')
        if path in allowed:
            need(not args[2] & write, 'authorized inputs are read-only')
        elif stage in path.parents:
            need(out in path.parents, f'file outside authorized support/CPU output: {path}')

    sys.addaudithook(audit)


def load_support(deps, key, path, seal_sha):
    support, elastic = deps.support_dual_scpp, deps.elastic_robust
    seal, _ = read_json(path / 'seal.json', seal_sha)
    r = int(key[-1])
    names = tuple(seal['extra']['class_names'])
    need(seal['key'] == key and names == elastic.SCPP_NAMES and tuple(seal['extra']['raw_class_ids']) == RAW_IDS,
         'local 12+18 ScanNet++ output order or registration changed')
    bank, who, archived = deps.support_dual_scpp.load_e2_support(path, seal_sha)
    need(archived is None and (who['dataset'], who['shot'], who['registration'], who['native_base_classes'])
         == ('ScanNet++', 5, r, BASE) and who['source_model'] == support.SOURCE_MODEL
         and who['role'] == 'train_support' and who['row_alignment_and_whitelist_verified'] is True,
         'expected authorized frozen dual-teacher support')
    return (bank, who, archived), names


def export_controls(deps, folder, scope, loaded, names, held_sha, code_ids):
    bank, ident, _ = loaded
    elastic, export, fed = deps.elastic_robust, deps.export_elastic_readouts, deps.fed_baselines
    np = elastic.np
    b = elastic.SupportBank(bank['features'], bank['labels'], bank['rooms'], bank['source_prob'],
                            ident['registration'], 5, ident['support_manifest_sha256'], names)
    _, room = np.unique(b.rooms, return_inverse=True)
    holdout, _ = elastic.support_holdout(b.labels, room, len(np.unique(room)), K)
    need(held_sha == fed.array_sha(np.flatnonzero(holdout), '<i8'), 'E5 outer support holdout does not match E2/E4')
    with elastic.cpu_blas():
        e3 = elastic.run_e3(b)
        e5, _ = elastic.run_e5(b)
    need(e3['status'] == e5['status'] == 'completed' and e5['holdout']['overlap_rooms'] == 0
         and e5['holdout']['held_out_not_used_in_fit_gate_or_calibration'] is True,
         'coverage-constrained E3 or point-control E5 is incomplete')
    e5['protocol'].update(role=E5_ROLE, corruption_unit='support_training_point',
                          site_level_experiment_included=False,
                          uniform_labels='uniform over the other 29 native classes on selected paired training points')
    identity = export.scope_info(scope, ident, fed, K)
    reference_value = dict(schema='hcis_fedfold_dual_scpp_e35_reference_v1', status='complete', scope=identity,
                           support_only=True, query_accessed=False, e5_protocol_role=E5_ROLE,
                           outer_support_holdout_row_positions_sha256=held_sha, E3=e3, E5_point_control=e5)
    reference_file = publish(folder / 'reference.json', export.doc_bytes(reference_value))
    ref = dict(scope=identity, rows=len(b.labels), matrix_sha256=reference_file['sha256'],
               e3=export.e3_ref(e3), e5=export.e5_ref(e5))
    data, seal = export.pack(b, ident, ref, elastic, fed, code_ids)
    # Keep the fixed coefficient/name axis; explicitly distinguish this control in query metadata.
    with np.load(io.BytesIO(data), allow_pickle=False, max_header_size=4096) as archive:
        arrays = {name: archive[name] for name in archive.files}
    meta = dict(seal['scope'], e5_protocol_role=E5_ROLE, e5_corruption_unit='support_training_point',
                e5_site_level_experiment_included=False, reference_kind='fresh_same_support_matrix')
    arrays['metadata'] = np.array(export.doc_bytes(meta).decode('ascii').strip())
    stream = io.BytesIO()
    np.savez_compressed(stream, **arrays)
    data = stream.getvalue()
    seal = dict(seal, scope=meta, npz_sha256=sha(data), npz_bytes=len(data), reference=reference_file)
    seal['fresh_reference_coverage_ridge_and_e5_holdout_match'] = seal.pop('archived_coverage_ridge_and_e5_holdout_match')
    export.validate_pack(data, seal)
    return (publish(folder / 'readouts.npz', data), publish(folder / 'seal.json', export.doc_bytes(seal)), reference_file)


def fit_one(deps, out, key, path, seal_sha, loaded, names, code_ids):
    started = time.perf_counter()
    fed, dp, elastic, export = deps.fed_baselines, deps.dp_readout, deps.elastic_robust, deps.export_elastic_readouts
    bank, ident, reference = loaded
    scope = f'dualteacher_{key}'
    out.mkdir(mode=0o700)
    e4_dir, extra_dir = out / 'e4', out / 'extra'
    for p in (e4_dir, extra_dir):
        p.mkdir(mode=0o700)
    with blas(elastic, 2):
        x, y, rooms, p0, k = fed.validate(bank)
        need(k == K and x.shape[1] == D and p0 is not None and reference is None, 'wrong native 30-class bank')
        e2, record = fed.run_registration(out / 'e2', loaded, SITES)
        weights, e4 = dp.evaluate(x, y, rooms, bank['row_ids'], ident, None, None, K, D)
    e2_report, e2_pack = result_file(out / 'e2.json'), result_file(out / 'e2_readouts.npz')
    scoring = e2['support_scoring']
    holdout = e4['holdout_split']
    held_sha = scoring['outer_evaluation']['row_positions_sha256']
    need(e2_report['sha256'] == record['sha256'] and e2['readouts']['sha256'] == e2_pack['sha256']
         and tuple(e2['readouts']['heads']) == E2_NAMES and e2['boundaries']['query_or_query_labels_read'] is False
         and scoring['room_overlap'] == holdout['train_test_room_overlap'] == 0
         and scoring['held_out_not_used_for_selection'] is True and holdout['used_for_selection'] is False
         and holdout['query_labels_used'] is False and holdout['held_out_position_sha256'] == held_sha,
         'E2/E4 head axis or held-out support boundary changed')
    weights = {name: dp.canonical_w(w) for name, w in weights.items()}
    need(tuple(weights) == E4_NAMES and all(w.shape == (D, K) and dp.np.isfinite(w).all() for w in weights.values()),
         'E4 head axis does not match the query contract')
    stream = io.BytesIO()
    dp.np.savez(stream, **weights)
    e4_pack = publish(e4_dir / 'readouts.npz', stream.getvalue())
    e4.update(schema='hcis_fedfold_e4_multi_support_v1', status='completed', key=key, no_query_data=True,
              no_gpu=True, privacy_scope=dp.scope(), loader_sha256=CODE['support_dual_scpp'],
              mechanism_sha256=CODE['dp_readout'], readout_npz_sha256=e4_pack['sha256'])
    e4_summary = publish(e4_dir / 'summary.json', export.doc_bytes(e4))
    extra_pack, extra_seal, e35_reference = export_controls(deps, extra_dir, scope, loaded, names, held_sha, code_ids)
    options = {'--scope': scope, '--dual-support': str(path), '--dual-support-sha256': seal_sha,
               '--e2-report': e2_report['path'], '--e2-report-sha256': e2_report['sha256'],
               '--e4-summary': e4_summary['path'], '--e4-summary-sha256': e4_summary['sha256'],
               '--extra-heads': extra_pack['path'], '--extra-heads-sha256': extra_pack['sha256']}
    result = dict(key=key, scope=scope, support_seal_sha256=seal_sha, status='complete', query_accessed=False,
                  no_gpu=True, e5_protocol_role=E5_ROLE, room_disjoint_outer_support_holdout_sha256=held_sha,
                  files=dict(e2_report=e2_report, e2_readouts=e2_pack, e4_summary=e4_summary, e4_readouts=e4_pack,
                             extra_readouts=extra_pack, extra_seal=extra_seal, extra_reference=e35_reference),
                  query_argv=[s for path_value in options.items() for s in path_value],
                  head_counts={'E2': 22, 'E4': 12, 'E3': 16, 'E5_point_control': 36},
                  wall_seconds=time.perf_counter() - started)
    return dict(result, fit_seal=publish(out / 'fit_seal.json', export.doc_bytes(result)))


def main():
    need(sys.flags.isolated and sys.dont_write_bytecode, 'invoke with Python -I -B')
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--batch', type=Path, help='the formal scpp_dual_support_batch/completed.json')
    source.add_argument('--support', type=Path, help='one formal scpp_k5_rN_dual_support/result directory')
    parser.add_argument('--batch-sha256', help='optional external digest for the completed batch JSON')
    parser.add_argument('--support-seal-sha256', help='required external seal digest in single-registration mode')
    parser.add_argument('--out', required=True, type=Path, help='fresh scpp_dual_fit_cpu_* directory in the formal stage')
    args = parser.parse_args()
    stage, out = STAGE, args.out
    need(stage.resolve(strict=True) == stage and out.parent == stage and out.resolve() == out
         and not out.exists() and re.fullmatch(r'scpp_dual_fit_cpu_[A-Za-z0-9_]{1,48}', out.name),
         'expected a fresh, exclusive CPU output directory in the formal stage')
    rows, origin = authorized_inputs(stage, args.batch, args.batch_sha256, args.support, args.support_seal_sha256)
    here = Path(__file__).resolve().parent
    deps = load_dependencies(here)
    install_input_guard(stage, rows, origin, out, here, deps.support_dual_scpp.MEMBERS)
    # Validate all requested seals before creating a result, including batches with one bad member.
    checked = [(key, path, digest, *load_support(deps, key, path, digest)) for key, path, digest in rows]
    ids = {n + '.py': v for n, v in CODE.items()}
    ids['fit_dual_scpp_cpu.py'] = sha(read(Path(__file__).resolve()))
    out.mkdir(mode=0o700)
    records = []
    for key, path, digest, loaded, names in checked:
        value = fit_one(deps, out / key, key, path, digest, loaded, names, ids)
        records.append(value)
        print(json.dumps({'key': key, 'fit_seal': value['fit_seal']}), flush=True)
    need(sha(read(Path(origin['path']))) == origin['sha256'], 'support authority changed during fitting')
    completed = dict(schema='hcis_fedfold_dual_scpp_cpu_fit_v1', status='complete', input=origin,
                     code_sha256=ids, query_accessed=False, no_gpu=True, e5_protocol_role=E5_ROLE, records=records)
    print(json.dumps({'completed': publish(out / 'completed.json', deps.export_elastic_readouts.doc_bytes(completed))}),
          flush=True)


if __name__ == '__main__':
    main()
