#!/usr/bin/env python3
"""Fit blueprint additions to a sealed dual-teacher ScanNet++ CPU result.

Requires python -I -B. This entry never runs or queries a model.
The separate query worker can call add_aligned_extra_heads to bind the pack.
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
from types import ModuleType, SimpleNamespace
import zipfile


ROOT = Path('/chencen005/users/duqifei')
STAGE = ROOT / 'hcis_fedfold_full_20261130_run01.k27jyP'
REPO = ROOT / 'work2_recovery_20261118_v1/repo'
BUNDLE = REPO / 'dual_teacher_v4/work2_raw_four_settings_20261109/bundle_v1'
OPERATORS = {
    'score_operators': (BUNDLE / 'score_calibration/operators.py',
                        'c7b34aafe9052b95abc27827980380b3a6541284efbc8ecccd3012b233020c44'),
    'ridge_operators': (BUNDLE / 'random_discriminant/operators.py',
                        '6ee81b589a8abd71f1f407694c5f8a6b6081777dbbc450ad2cd24df7df3d1336'),
}
CODE = {
    'fit_dual_scpp_cpu': '73278e9305a19bf45d1c3f041add40f94bffb646d0605761a0c0ff39c18cf6bd',
    'site_corruption_e5': '66c91d3a460df3bb3c8d92bf6d14f4e2818c231dfbde29757f2c62fbd9952bef',
    'dp_spectral_damping': 'a3e76e1c05bda4afad5c804b71e3b547b02a55d00fe2ac83b55b36230d506985',
    'fed_oof_calibration': 'd6c0f23d499b2ecd9bce769b331d4af8f948b5664781e081238475d3e104b342',
}
BLUEPRINT_SHA = 'c297660222211ead0b165a087cdf950294ed4e90aa63469c205114ceda3fd7b7'
SCHEMA = 'hcis_fedfold_extra_readouts_v1'
PROFILE = 'dualteacher_scpp_blueprint_aligned_v1'
K, D, BASE = 30, 256, 12
KEYS = tuple(f'scpp_k5_r{r}' for r in range(1, 6))
FIELDS = ('W', 'bias', 'class_valid', 'temperature', 'alpha')
MAX_PACK = 16 * 1024**2
HEX = re.compile(r'[0-9a-f]{64}')
E3 = tuple(f'e3__batch_{j:02d}' for j in range(1, 11)) + tuple(
    f'e3__{phase}_{pct}' for pct in (10, 20, 40) for phase in ('withdraw', 'rejoin'))
SITE = tuple(f'e5__site__{cond}__{arm}' for cond in ('clean',) + tuple(
    f'{mode}__p{pct}' for mode in ('semantic_near', 'uniform_label') for pct in (10, 20, 30, 40))
    for arm in ('raw_sgca', 'median_psd', 'trimmed_psd', 'loso_ce_mad'))
EPS = ('inf', '0p5', '1', '2', '5', '10')
SPECTRAL = tuple(f'e4__spectral__eps{eps}' for eps in EPS)
OOF = tuple(f'e2__loso__{t}' for t in ('one_room', 'iid', 'dirichlet_b01', 'dirichlet_b05'))
REQUIRED_HEADS = E3 + SITE + SPECTRAL
OLD_FILES = {'e2_report': 'e2.json', 'e2_readouts': 'e2_readouts.npz', 'e4_summary': 'e4/summary.json',
             'e4_readouts': 'e4/readouts.npz', 'extra_readouts': 'extra/readouts.npz',
             'extra_seal': 'extra/seal.json', 'extra_reference': 'extra/reference.json'}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def bound(path, digest, limit=MAX_PACK):
    need(isinstance(digest, str) and HEX.fullmatch(digest), 'expected external SHA-256')
    need(path.is_absolute() and path.resolve(strict=True) == path and path.is_file(), f'unsafe artifact: {path}')
    with path.open('rb') as stream:
        data = stream.read(limit + 1)
    need(0 < len(data) <= limit and sha(data) == digest, f'hash/size mismatch: {path}')
    return data


def json_bytes(obj):
    return (json.dumps(obj, ensure_ascii=True, sort_keys=True, separators=(',', ':'), allow_nan=False) + '\n').encode('ascii')


def branch_order_sha(names):
    return sha(json.dumps(list(names), separators=(',', ':'), ensure_ascii=True).encode('ascii'))


def load_code(here, name):
    path = here / f'{name}.py'
    raw = bound(path, CODE[name], 1024**2)
    m = ModuleType(f'_hcis_scpp_aligned_{name}')
    sys.modules[m.__name__] = m
    m.__file__ = str(path)
    exec(compile(raw, str(path), 'exec'), m.__dict__)
    return m


def load_deps(here):
    prior = load_code(here, 'fit_dual_scpp_cpu')
    prior.set_cpu(1)
    deps = prior.load_dependencies(here)
    deps.prior = prior
    deps.site = load_code(here, 'site_corruption_e5')
    deps.spectral = load_code(here, 'dp_spectral_damping')
    deps.oof = load_code(here, 'fed_oof_calibration')
    prior.set_cpu(1)  # The spectral module has its own import-time CPU defaults.
    return deps


def parent_records(stage, path, digest):
    is_batch = path.name == 'completed.json'
    root = path.parent if is_batch else path.parent.parent
    need(root.parent == stage and re.fullmatch(r'scpp_dual_fit_cpu_[A-Za-z0-9_]{1,48}', root.name)
         and (is_batch or (path.name == 'fit_seal.json' and path.parent.name in KEYS)), 'not a formal CPU fit seal path')
    value = json.loads(bound(path, digest))
    if is_batch:
        records = value['records']
        keys = tuple(row['key'] for row in records)
        need(value['schema'] == 'hcis_fedfold_dual_scpp_cpu_fit_v1' and value['status'] == 'complete'
             and value['no_gpu'] is True and value['query_accessed'] is False
             and value['code_sha256']['fit_dual_scpp_cpu.py'] == CODE['fit_dual_scpp_cpu']
             and (keys == KEYS or (len(keys) == 1 and keys[0] in KEYS and value['input']['mode'] == 'single_seal')),
             'unexpected prior CPU batch')
    else:
        records = [dict(value, fit_seal={'path': str(path), 'sha256': digest})]
    for row in records:
        key, binding = row['key'], row['fit_seal']
        folder = root / key
        need(key in KEYS and binding['path'] == str(folder / 'fit_seal.json')
             and row['scope'] == f'dualteacher_{key}' and row['status'] == 'complete'
             and row['no_gpu'] is True and row['query_accessed'] is False
             and row['e5_protocol_role'] == 'original_point_corruption_control_only'
             and HEX.fullmatch(row['support_seal_sha256']) and set(row['files']) == set(OLD_FILES)
             and all(rec['path'] == str(folder / OLD_FILES[name]) and HEX.fullmatch(rec['sha256'])
                     for name, rec in row['files'].items()), 'prior CPU fit is incomplete, redirected, or unbound')
        expected = {k: v for k, v in row.items() if k != 'fit_seal'}
        need(json.loads(bound(folder / 'fit_seal.json', binding['sha256'])) == expected, 'prior index/fit seal disagree')
    return records


def support_path(stage, key):
    return stage / f'{key}_dual_support/result'


def install_input_guard(stage, rows, source, out, here, deps):
    allowed = {source, Path(__file__).resolve(), *(path for path, _ in OPERATORS.values()),
               *(here / (name + '.py') for name in (*CODE, *deps.prior.CODE))}
    for row in rows:
        allowed.add(Path(row['fit_seal']['path']))
        allowed.update(Path(item['path']) for item in row['files'].values())
        path = support_path(stage, row['key'])
        allowed.update(path / name for name in ('seal.json', *deps.support_dual_scpp.MEMBERS))
    protected = (REPO, ROOT / 'from_home', ROOT / 'open3dis_cache', Path('/datasets'),
                 Path('/chencen005/server_management/datasets'))
    write = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND

    def audit(event, args):
        if event != 'open' or not isinstance(args[0], (str, bytes)):
            return
        path = Path(os.path.abspath(os.fsdecode(args[0])))
        if path in allowed:
            need(not args[2] & write, 'frozen sources and parent evidence are read-only')
            return
        need(path.name not in ('segment.npy', 'segment100.npy', 'segment200.npy', 'instance.npy')
             and not any(root in path.parents for root in protected), 'dataset or unlisted checkout file is forbidden')
        if stage in path.parents:
            need(out in path.parents, 'unlisted research artifact is forbidden')

    sys.addaudithook(audit)


def arrays_from(payload):
    import numpy as np

    names = {'schema', 'metadata', 'name', *FIELDS}
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        need(sorted(archive.namelist()) == sorted(n + '.npy' for n in names)
             and sum(member.file_size for member in archive.infolist()) <= MAX_PACK, 'unexpected head archive layout')
    with np.load(io.BytesIO(payload), allow_pickle=False, max_header_size=4096) as z:
        need(z['schema'].item() == SCHEMA and z['name'].ndim == 1 and z['name'].dtype.kind == 'U', 'wrong head archive schema')
        return json.loads(z['metadata'].item()), tuple(z['name'].tolist()), tuple(z[k] for k in FIELDS)


def identity_for(scope, who):
    return dict(scope=scope, dataset='ScanNet++', shot=5, registration=who['registration'], local_classes=K,
                native_base_classes=BASE, source_model='DualTeacher_frozen_student', encoder_sha256=who['encoder_sha256'],
                model_state_sha256=who['model_state_sha256'], support_seal_sha256=who['seal_sha256'],
                class_order='frozen checkpoint native local indices [0,K)', support_only=True, query_accessed=False)


def aligned_heads(payload, expected_identity, parent_sha=None):
    import numpy as np

    meta, names, values = arrays_from(payload)
    w, b, valid, t, a = values
    m = len(names)
    present_oof = tuple(name for name in OOF if name in names)
    need(names == REQUIRED_HEADS + present_oof and meta['branches'] == list(names) and meta['profile'] == PROFILE
         and meta['branch_order_sha256'] == branch_order_sha(names)
         and all(meta.get(k) == v for k, v in expected_identity.items())
         and HEX.fullmatch(meta['parent_fit_seal_sha256']) and HEX.fullmatch(meta['parent_e3_archive_sha256'])
         and (parent_sha is None or meta['parent_fit_seal_sha256'] == parent_sha)
         and meta['original_point_e5_included'] is False and meta['blueprint_sha256'] == BLUEPRINT_SHA
         and meta['head_counts'] == {'E3': 16, 'E5_site': 36, 'E4_spectral': 6, 'E2_loso': len(present_oof)},
         'aligned pack identity, family, order or counts differ')
    need(w.shape == (m, D, K) and b.shape == valid.shape == (m, K) and t.shape == a.shape == (m,)
         and all(v.dtype == np.dtype('<f8') and np.isfinite(v).all() for v in (w, b, t, a))
         and valid.dtype == np.dtype(bool) and valid.all() and not b.any()
         and (t > 0).all() and ((0 < a) & (a <= 1)).all()
         and np.all(t[:len(REQUIRED_HEADS)] == 1) and np.all(a[:len(REQUIRED_HEADS)] == 1), 'invalid FP64 head arrays')
    return meta, {name: (w[i], b[i], valid[i], float(t[i]), float(a[i])) for i, name in enumerate(names)}


def add_aligned_extra_heads(scope, path, digest, readouts_type, parent_sha=None):
    """Query adapter: the caller retains its source, GPU and geometry guards."""
    need(scope.ds == 'scpp' and scope.classes == K and scope.name == f'dualteacher_scpp_k5_r{scope.registration}',
         'not a same-domain ScanNet++ dual-teacher scope')
    ident = identity_for(scope.name, dict(registration=scope.registration, encoder_sha256=scope.checkpoint_sha,
                                        model_state_sha256=scope.state_sha, seal_sha256=scope.support_seal_sha))
    meta, heads = aligned_heads(bound(path, digest), ident, parent_sha)
    old = scope.readouts
    need(not (set(old.branches) & set(heads)) and len(old.branches) + len(heads) <= 128, 'query branch collision or limit')
    scope.readouts = readouts_type(old.e2, old.e4, {**old.asset_sha256, str(path): digest}, heads)
    scope.assets[path] = digest
    return meta


def load_parent_artifacts(deps, row, identity):
    files = row['files']
    data = {name: bound(Path(rec['path']), rec['sha256']) for name, rec in files.items()}
    e2, e4 = json.loads(data['e2_report']), json.loads(data['e4_summary'])
    ref, old_extra_seal = json.loads(data['extra_reference']), json.loads(data['extra_seal'])
    held_sha = row['room_disjoint_outer_support_holdout_sha256']
    need(e2['readouts']['sha256'] == files['e2_readouts']['sha256']
         and e4['readout_npz_sha256'] == files['e4_readouts']['sha256']
         and e2['boundaries']['query_or_query_labels_read'] is False and e4['no_query_data'] is True
         and e2['support_scoring']['outer_evaluation']['row_positions_sha256'] == held_sha
         and e4['holdout_split']['held_out_position_sha256'] == held_sha
         and ref['outer_support_holdout_row_positions_sha256'] == held_sha, 'prior CPU evidence does not share the same split')
    need(old_extra_seal['source_code_sha256']['fit_dual_scpp_cpu.py'] == CODE['fit_dual_scpp_cpu']
         and old_extra_seal['scope']['source_matrix_sha256'] == files['extra_reference']['sha256']
         and all(old_extra_seal['scope'].get(k) == v == ref['scope'].get(k) for k, v in identity.items())
         and old_extra_seal['scope']['e5_protocol_role'] == deps.prior.E5_ROLE
         and ref['e5_protocol_role'] == deps.prior.E5_ROLE, 'prior extra archive belongs to a different support or experiment')
    deps.export_elastic_readouts.validate_pack(data['extra_readouts'], old_extra_seal)
    _, names, columns = arrays_from(data['extra_readouts'])
    need(names[:16] == E3 and all(name.startswith('e5__') and not name.startswith('e5__site__') for name in names[16:]),
         'prior E3 or point control branch axis changed')
    e3 = {name: tuple(col[i] for col in columns) for i, name in enumerate(E3)}
    return e3, e2, e4, data['e4_readouts'], ref


def plain_heads(weights, np, temperature):
    return {name: (np.ascontiguousarray(w, dtype='<f8'), np.zeros(K, dtype='<f8'), np.ones(K, dtype=bool),
                   float(temperature), 1.0) for name, w in weights.items()}


def calibrate(deps, loaded, calibration_paths):
    oof, np = deps.oof, deps.oof.np
    bank, who, _ = loaded
    p0 = bank['source_prob']
    if not np.all(p0[np.arange(len(p0)), bank['labels']] > 0):
        return {}, dict(status='not_run_zero_source_target_probability', input=who, smoothed=False, query_accessed=False)
    captures = []
    original = oof.calibrated_head

    def retain(models, selection, tape):
        delivered = original(models, selection, tape)
        if delivered:
            g, t, a = (selection[k] for k in ('lambda_rel', 'temperature', 'alpha'))
            captures.append(plain_heads({'W': models[g].copy()}, np, t)['W'][:4] + (float(a),))
        else:
            captures.append(None)
        return delivered

    with deps.prior.blas(deps.elastic_robust, 2):
        oof.calibrated_head = retain
        try:
            report = oof.run_bank(loaded, deps.fed_baselines, calibration_paths, oof.TOPOLOGIES)
        finally:
            oof.calibrated_head = original
    need(len(captures) == len(OOF) and tuple(report['topologies']) == oof.TOPOLOGIES, 'wrong LOSO topology or delivery axis')
    heads = {}
    for name, tag, head in zip(OOF, oof.TOPOLOGIES, captures):
        block = report['topologies'][tag]
        selected = block['federated_selection']
        need((head is not None) == block['optional_final_calibrated_head_serialized'], 'LOSO delivery evidence differs')
        if head is not None:
            need(head[-2:] == (selected['temperature'], selected['alpha']) and head[-1] > 0,
                 'LOSO delivered calibration parameters differ')
            heads[name] = head
            block['exported_head'] = {'name': name, 'W_sha256_fp64_le': sha(head[0].tobytes())}
        else:
            need(selected['alpha'] == 0 and selected['lambda_rel'] is None, 'no delivered W for a selected readout')
            block['exported_head'] = None
    return heads, dict(report, status='complete', query_accessed=False, smoothed=False,
                       selection_scope='training support leave-one-site-out scalar NLL', source_only_deduplicated=True)


def pack(meta, heads, export):
    np = export.np
    names = tuple(heads)
    columns = tuple(np.stack(v) for v in zip(*heads.values()))
    stream = io.BytesIO()
    np.savez_compressed(stream, schema=np.array(SCHEMA), metadata=np.array(json_bytes(meta).decode('ascii').strip()),
                        name=np.array(names), **dict(zip(FIELDS, columns)))
    data = stream.getvalue()
    echoed, parsed = aligned_heads(data, meta, meta['parent_fit_seal_sha256'])
    need(echoed == meta and all(all(np.array_equal(x, y) for x, y in zip(head, parsed[name]))
                                 for name, head in heads.items()), 'merged pack round trip changed weights')
    return data


def fit_one(deps, folder, row, path, loaded, names, calibration_paths, code_ids):
    prior, elastic, fed, dp, site, spectral, export = (deps.prior, deps.elastic_robust, deps.fed_baselines,
        deps.dp_readout, deps.site, deps.spectral, deps.export_elastic_readouts)
    bank, who, ref = loaded
    x, y, rooms, _, k = fed.validate(bank)
    need(k == K and ref is None, 'expected an original 30-class dual-teacher registration')
    identity = identity_for(row['scope'], who)
    e3, e2, previous_e4, e4_pack, previous_e35 = load_parent_artifacts(deps, row, identity)
    need(e2['input'] == who and all(previous_e4['input'].get(key) == val for key, val in who.items()),
         'parent E2/E4 reports did not use this exact support bank')
    b = elastic.SupportBank(bank['features'], bank['labels'], bank['rooms'], bank['source_prob'],
                            who['registration'], 5, who['support_manifest_sha256'], names)
    with elastic.cpu_blas():
        site.cpu_guard()
        e5, site_weights = site.run_bank(b, previous_e35['E5_point_control']['holdout'], elastic)
    site_params = site.protocol(elastic)
    site_params['taxonomy_semantic_groups'] = {'ScanNet++': site_params['taxonomy_semantic_groups']['ScanNet++']}
    folder.mkdir(mode=0o700)
    held_sha = row['room_disjoint_outer_support_holdout_sha256']
    site_file = prior.publish(folder / 'e5_site.json', json_bytes(dict(e5, protocol=site_params, input=who,
                              outer_support_holdout_sha256=held_sha, query_accessed=False)))
    need(e5['status'] == 'completed' and tuple(site_weights) == SITE and all(
         c['requested_stations'] == c['actually_corrupted_stations'] and c['retained_all_original_class_room_clean_anchors']
         for c in e5['cases']), 'site attack shortfall; no aligned pack issued')
    site_hashes = {a['key']: a['fit']['W_sha256_fp64_le'] for c in e5['cases'] for a in c['arms'].values()}
    site_heads = plain_heads(site_weights, elastic.np, site.T)
    need(all(sha(h[0].tobytes()) == site_hashes[n] for n, h in site_heads.items()), 'site candidate differs from its fit')
    with prior.blas(elastic, 2):
        candidates, e4 = spectral.run_scope(dp, (x, y, rooms, bank['row_ids'], who, K), previous_e4, e4_pack, False)
    old_names = tuple(f'W_eps{eps}_spectral_damping' for eps in EPS)
    need(tuple(candidates) == old_names and e4['status'] == 'complete'
         and e4['holdout_split']['held_out_position_sha256'] == held_sha and e4['query_accessed'] is False,
         'spectral head axis or holdout changed')
    spectral_heads = plain_heads(dict(zip(SPECTRAL, candidates.values())), elastic.np, spectral.TEMPERATURE)
    spectral_file = prior.publish(folder / 'e4_spectral.json', json_bytes(dict(e4,
        candidate_W_sha256={n: sha(h[0].tobytes()) for n, h in spectral_heads.items()},
        fixed_seed_diagnostics_not_a_DP_release=True)))
    loso_heads, e2_oof = calibrate(deps, loaded, calibration_paths)
    loso_file = prior.publish(folder / 'e2_loso.json', json_bytes(e2_oof))
    all_heads = {**e3, **site_heads, **spectral_heads, **loso_heads}
    parent_sha = row['fit_seal']['sha256']
    meta = dict(identity, profile=PROFILE, branches=list(all_heads), branch_order_sha256=branch_order_sha(all_heads),
                parent_fit_seal_sha256=parent_sha, parent_e3_archive_sha256=row['files']['extra_readouts']['sha256'],
                blueprint_sha256=BLUEPRINT_SHA, original_point_e5_included=False,
                spectral_inference='raw_FP64_X_at_W_without_source_fusion',
                head_counts={'E3': 16, 'E5_site': 36, 'E4_spectral': 6, 'E2_loso': len(loso_heads)})
    readouts = prior.publish(folder / 'aligned_readouts.npz', pack(meta, all_heads, export))
    e2_report, e4_summary = (row['files'][name] for name in ('e2_report', 'e4_summary'))
    query = ['--scope', row['scope'], '--dual-support', str(path), '--dual-support-sha256', who['seal_sha256'],
             '--e2-report', e2_report['path'], '--e2-report-sha256', e2_report['sha256'], '--e4-summary', e4_summary['path'],
             '--e4-summary-sha256', e4_summary['sha256'], '--extra-heads', readouts['path'], '--extra-heads-sha256', readouts['sha256']]
    result = dict(schema='hcis_fedfold_dual_scpp_aligned_seal_v1', status='complete', scope=meta,
                  parent_fit_seal=row['fit_seal'], parent_support_sha256=who['seal_sha256'], readouts=readouts,
                  query_argv=query, support_only=True, query_accessed=False, no_gpu=True, code_sha256=code_ids,
                  evidence={'site': site_file, 'spectral': spectral_file, 'loso': loso_file},
                  head_sha256={n: export.head_sha(*h) for n, h in all_heads.items()})
    seal = prior.publish(folder / 'aligned_seal.json', json_bytes(result))
    return dict(result, aligned_seal=seal)


def main():
    need(sys.flags.isolated and sys.dont_write_bytecode, 'invoke with Python -I -B')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prior', type=Path, required=True, help='old CPU completed.json or registration fit_seal.json')
    parser.add_argument('--prior-sha256', required=True, help='externally confirmed SHA-256 of that prior seal')
    parser.add_argument('--out', type=Path, required=True, help='fresh scpp_dual_fit_aligned_* directory in the formal stage')
    a = parser.parse_args()
    stage, out = STAGE, a.out
    need(stage.resolve(strict=True) == stage and out.parent == stage and out.resolve() == out and not out.exists()
         and re.fullmatch(r'scpp_dual_fit_aligned_[A-Za-z0-9_]{1,48}', out.name), 'expected an exclusive aligned output')
    rows = parent_records(stage, a.prior, a.prior_sha256)
    here = Path(__file__).resolve().parent
    deps = load_deps(here)
    install_input_guard(stage, rows, a.prior, out, here, deps)
    code = {n + '.py': v for n, v in {**deps.prior.CODE, **CODE}.items()}
    for name, (path, digest) in OPERATORS.items():
        bound(path, digest, 1024**2)
        code[name] = digest
    code[Path(__file__).name] = sha(Path(__file__).read_bytes())
    calibration_paths = SimpleNamespace(**{k: p for k, (p, _) in OPERATORS.items()})
    checked = []
    for row in rows:
        key, digest = row['key'], row['support_seal_sha256']
        path = support_path(stage, key)
        loaded, names = deps.prior.load_support(deps, key, path, digest)
        checked.append((row, path, loaded, names))
    out.mkdir(mode=0o700)
    records = []
    for row, path, loaded, names in checked:
        result = fit_one(deps, out / row['key'], row, path, loaded, names, calibration_paths, code)
        records.append(result)
        print(json.dumps({'scope': row['scope'], 'aligned_seal': result['aligned_seal']}), flush=True)
    bound(a.prior, a.prior_sha256)
    for row, path, _, _ in checked:
        bound(path / 'seal.json', row['support_seal_sha256'])
        bound(Path(row['fit_seal']['path']), row['fit_seal']['sha256'])
    complete = deps.prior.publish(out / 'completed.json', json_bytes(dict(schema='hcis_fedfold_dual_scpp_aligned_batch_v1',
        status='complete', parent={'path': str(a.prior), 'sha256': a.prior_sha256}, code_sha256=code,
        no_gpu=True, query_accessed=False, records=records)))
    print(json.dumps({'completed': complete}), flush=True)


if __name__ == '__main__':
    main()
