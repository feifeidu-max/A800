#!/usr/bin/env python3
"""Add five same-domain ScanNet++ dual-teacher scopes to the fixed query worker."""
import argparse
from contextlib import contextmanager
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import sys

import numpy as np


MATRIX_SHA = 'ce878fcaa905d2ccccf467b198f7dbfacf71e6c05b658d7a2cbc04f89e3f1048'


def load_matrix():
    f = Path(__file__).resolve().with_name('query_multihead_sc200_matrix.py')
    payload = f.read_bytes()
    if hashlib.sha256(payload).hexdigest() != MATRIX_SHA:
        raise RuntimeError('unexpected fixed matrix worker')
    spec = importlib.util.spec_from_file_location('hcis_query_matrix_base', f)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    exec(compile(payload, str(f), 'exec'), module.__dict__)
    return module


M = load_matrix()
C, need = M.C, M.need
FROZEN = C.REPO / 'dual_teacher_v4/work2_raw_four_settings_20261109'
LEDGER = FROZEN / 'plans_v1/source_ledger.json'
LEDGER_SHA = 'bae05dafa62dbb7d277896c86f48583182da48274c7a620de64904a7c039d471'
SUPPORT_PROTOCOL = FROZEN / 'plans_v1/manifest.json'
SUPPORT_PROTOCOL_SHA = 'c335bf8b8dec8e12a13c5d556add7758ef39b510a7251e5e94bb70776a95ec14'
ADAPTER = FROZEN / 'bundle_v1/scannetpp_raw/feature_io.py'
ADAPTER_SHA = '759cd0ed999708274fa906b631c514dc67190c66860e84ad6ed244911b609f63'
REPORT_SHA = '9ab2bd0e0776ca3d4c6942eba38386b8cb2395d3a1890e8804cab858091d0d67'
BASE, CLASSES, DATA = 12, 30, C.DATA.with_name('ScanNetpp')
SOURCE = M.FAMILY['dualteacher']
SCOPES = tuple(f'dualteacher_scpp_k5_r{r}' for r in range(1, 6))
MEMBERS = {'bank.npz', 'plan.json', 'support_manifest.json', 'identity.json', 'runtime.json', 'cost.json'}
# Frozen source state and original authorized plan reference for each registration.
PINS = {
    1: ('bd0a29eddaa99e35c1abc6f819d60538f04ae6909c352cb7c9743841261c71ac',
        'dfdda947531162fad453bcb8828f8436813083de5d044917f55c3df19bba512e', 3682),
    2: ('24fca9bfd6d0838e9005e69513fe36c7b13a17f5ad83d8fe20aa40094272b0f3',
        '14250fe3a0d2a3a8698f6da2b14a2fe06a8958a6118e771764583a52574f15a2', 3724),
    3: ('5814b4eb362332f9fbba645826925a9d71136a5f479f7aac72bc2ef21effbfe6',
        '21eedfd26c4d199033fcfc66d55c426995c543d723136027f75a29d23473b5ac', 3688),
    4: ('cea3078877ffefd36d099c4f60b43c06895d8224d192b0c09498050c24b9e0ad',
        'd189080b3a8572b514f6e9ca47e2d3132fc008a11668c44830db6c2dff34be49', 3728),
    5: ('56ce8cf8f1c6fd51833c4788536ebf36232cb3a773126b6d6fcb1dc4c56920c0',
        'ffcfe19f1ebb419038dbc7f6e59ff5387d3f66a0b2805d6d7c8e11509e18f782', 3709),
}


def bound_payload(path, digest):
    need(C.DIGEST.fullmatch(digest) and C.regular(path).stat().st_size <= 16 * 1024**2,
         'support/readout artifact must have a fixed SHA-256 and bounded size')
    return C.bound_bytes(path, digest)


def bound_report(path, digest):
    need(path.suffix == '.json', 'expected a JSON evidence path')
    return json.loads(bound_payload(path, digest))


def support_for(entry, key, r, seal_path, seal_sha):
    state, plan_ref, _ = PINS[r]
    seal = bound_report(seal_path, seal_sha)
    need((seal['schema_version'], seal['status'], seal['stage'], seal['key'], seal['seed']) ==
         (1, 'complete', 'support', key, C.SEED) and seal_path.name == 'seal.json'
         and set(seal['files']) == MEMBERS and all(C.DIGEST.fullmatch(v) for v in seal['files'].values()),
         'missing complete same-registration support seal')
    inputs, extra, files = (seal[x] for x in ('inputs', 'extra', 'files'))
    required = {x: entry[x] for x in ('dataset', 'shot', 'regis', 'config_sha256', 'checkpoint_sha256',
                                     'support_sha256', 'query_inventory_sha256', 'source_sha256')}
    required.update(key=key, manifest_sha256=SUPPORT_PROTOCOL_SHA, ledger_sha256=LEDGER_SHA,
                    plan_reference_sha256=plan_ref)
    need(inputs == required and extra['source_model'] == SOURCE and extra['model_state_sha256'] == state
         and extra['class_order'] == 'base_first' and len(set(extra['class_names'])) == CLASSES
         and len(set(extra['raw_class_ids'])) == CLASSES and extra['same_backbone'] is True
         and all(extra[flag] is False for flag in ('query_gt_loaded', 'query_data_read', 'anchor_bank_read'))
         and extra['source_model_update_count'] == 0 and extra['geometry_count_report_sha256'] == REPORT_SHA,
         'wrong support bank model, registration, plan or query boundary')
    identity_path = seal_path.with_name('identity.json')
    need(bound_report(identity_path, files['identity.json']) ==
         dict(inputs=inputs, model_state_sha256=state, seed=C.SEED), 'sealed support model identity differs')
    # CPU producers already validate the bank contents. Query checks their lineage without opening bank.npz.
    bank_id = {'kind': 'real_authorized_sealed_dualteacher_support', 'dataset': 'ScanNet++', 'dataset_key': 'scpp',
               'shot': 5, 'registration': r, 'source_model': SOURCE, 'encoder_sha256': entry['checkpoint_sha256'],
               'model_state_sha256': state, 'native_base_classes': BASE, 'class_order': 'base_first_native_local_indices',
               'role': 'train_support', 'row_alignment_and_whitelist_verified': True, 'seal_sha256': seal_sha,
               'identity_sha256': files['identity.json'], 'plan_sha256': files['plan.json'],
               'support_manifest_sha256': files['support_manifest.json']}
    return bank_id, files['bank.npz'], {seal_path: seal_sha, identity_path: files['identity.json']}


def check_bank(report, bank_id, bank_sha):
    info = report['input']
    need(all(info.get(k) == v for k, v in bank_id.items()) and info['support_npz']['sha256'] == bank_sha,
         'readout report was not built from the selected sealed support bank')


def load_candidates(key, r, bank_id, bank_sha, e2_report, e2_sha, e4_report, e4_sha):
    e2, e4 = bound_report(e2_report, e2_sha), bound_report(e4_report, e4_sha)
    for doc in (e2, e4):
        check_bank(doc, bank_id, bank_sha)
    readouts = e2['readouts']
    need(e2['schema'] == 'e2_room_topology_v1' and e2['boundaries']['query_or_query_labels_read'] is False
         and e2['boundaries']['cpu_only'] is True
         and e2['shape'] == {'rows': PINS[r][2], 'features': C.D, 'classes': CLASSES}
         and tuple(readouts['heads']) == M.E2_OTHER
         and Path(readouts['file']).name == readouts['file'] and Path(readouts['file']).suffix == '.npz',
         'unexpected E2 evidence, branch axis, or candidate basename')
    need(e4['schema'] == 'hcis_fedfold_e4_multi_support_v1' and e4['key'] == key
         and e4['status'] == 'completed' and e4['no_query_data'] is True and e4['no_gpu'] is True
         and e4['privacy_scope']['query_accessed'] is False
         and e4['privacy_scope']['noise_plan']['full_candidate_draw_index_predeclared'] == 0
         and tuple(e4['input'][x] for x in ('support_rows', 'feature_dim', 'local_classes')) ==
         (PINS[r][2], C.D, CLASSES), 'unexpected E4 evidence or candidate draw')
    p2, p4 = e2_report.with_name(readouts['file']), e4_report.with_name('readouts.npz')
    with np.load(io.BytesIO(bound_payload(p2, readouts['sha256'])), allow_pickle=False, max_header_size=4096) as f:
        need(set(f.files) == {'schema', 'metadata', 'name', 'W', 'bias', 'class_valid', 'temperature', 'alpha'}
             and f['schema'].item() == 'e2_readouts_v1' and tuple(f['name'].tolist()) == M.E2_OTHER,
             'bound E2 head axis differs')
        meta = json.loads(f['metadata'].item())
        w, b, masks, t, alpha = (f[x] for x in ('W', 'bias', 'class_valid', 'temperature', 'alpha'))
    count = len(M.E2_OTHER)
    need(meta == readouts['contract'] and all(meta[k] == bank_id[k] for k in ('dataset', 'shot', 'registration',
         'encoder_sha256', 'native_base_classes', 'source_model'))
         and meta['class_order'] == 'frozen checkpoint native local indices [0,K)'
         and w.shape == (count, C.D, CLASSES) and b.shape == masks.shape == (count, CLASSES)
         and t.shape == alpha.shape == (count,) and masks.dtype == np.dtype('bool') and masks.any(1).all()
         and all(a.dtype == np.dtype('<f8') and np.isfinite(a).all() for a in (w, b, t, alpha))
         and (t > 0).all() and ((0 <= alpha) & (alpha <= 1)).all(), 'E2 readout parameters or metadata differ')
    heads = {name: (w[i], b[i], masks[i], float(t[i]), float(alpha[i])) for i, name in enumerate(M.E2_OTHER)}
    with np.load(io.BytesIO(bound_payload(p4, e4['readout_npz_sha256'])), allow_pickle=False, max_header_size=4096) as f:
        need(tuple(f.files) == C.E4_NAMES, 'bound E4 head axis differs')
        dp = {name: f[name] for name in C.E4_NAMES}
    need(all(a.shape == (C.D, CLASSES) and a.dtype == np.dtype('<f8') and np.isfinite(a).all() for a in dp.values()),
         'E4 FP64 weight layout differs')
    return heads, dp, {e2_report: e2_sha, p2: readouts['sha256'], e4_report: e4_sha, p4: e4['readout_npz_sha256']}


def preflight(args):
    r = int(args.scope[-1])
    key = f'scpp_k5_r{r}'
    ledger = bound_report(LEDGER, LEDGER_SHA)
    protocol = bound_report(SUPPORT_PROTOCOL, SUPPORT_PROTOCOL_SHA)
    entry = ledger['entries'][key]
    need(ledger['query_gt_read'] is False and ledger['checkpoint_tensors_loaded'] is False
         and protocol['ledger_sha256'] == LEDGER_SHA and protocol['code']['scannetpp_raw/feature_io.py'] == ADAPTER_SHA
         and tuple(entry[k] for k in ('dataset', 'shot', 'regis', 'num_base', 'num_classes', 'dual_teacher_strict',
                                      'training_type', 'query_inventory_sha256')) ==
         ('scpp', 5, r, BASE, CLASSES, True, 'ScanNetPPDataset_DualTeacherAnchorTrain', M.DATASETS['scpp'][-1])
         and set(entry['query_scenes']) == set(entry['query_geometry']), 'unexpected frozen dual-teacher ledger')
    support = DATA / f'scpp_regis_5_{10*r}.txt'
    ckpt = C.ROOT / 'from_home/fewshot/HOP3D/exp/scannetpp' / (
        f'dualteach_pp_k5_regis{r}_bs2accum4_20260902/model/regis{r}_model_last.pth')
    cfg = FROZEN / 'source_v1' / f'{key}_config.py'
    need(ckpt == Path(entry['checkpoint_path']) and cfg.name == Path(entry['config_path']).name
         and support.name == Path(entry['support_path']).name, 'unexpected frozen path mapping')
    seal = args.dual_support / 'seal.json' if args.dual_support.is_dir() else args.dual_support
    bank_id, bank_sha, assets = support_for(entry, key, r, seal, args.dual_support_sha256)
    e2, e4, bound = load_candidates(key, r, bank_id, bank_sha, args.e2_report, args.e2_report_sha256,
                                    args.e4_summary, args.e4_summary_sha256)
    adapter_entry = Path(__file__).resolve()
    assets.update({**bound, LEDGER: LEDGER_SHA, SUPPORT_PROTOCOL: SUPPORT_PROTOCOL_SHA,
                   adapter_entry: C.file_sha(adapter_entry)})
    pack = C.Readouts(e2, e4, {str(p): digest for p, digest in assets.items()})
    source_hashes = dict(entry['source_sha256'], **M.BACKBONE)
    scope = M.Scope(args.scope, 'dualteacher', 'scpp', r, cfg, entry['config_sha256'], ckpt,
                    entry['checkpoint_sha256'], bank_id['model_state_sha256'], support, entry['support_sha256'],
                    bank_id['seal_sha256'], pack, assets, entry['query_geometry'], source_hashes)
    if args.extra_heads is not None:
        M.add_extra_heads(scope, args.extra_heads, args.extra_heads_sha256)
        need({name.split('__', 1)[0] for name in scope.readouts.extra} == {'e3', 'e5'},
             'expected both predeclared E3 and E5 families in the extra pack')
    return scope


@contextmanager
def source_environment():
    # Only this process is rebound; the frozen 15-scope worker remains byte-identical.
    keys = ('PP_EXTRACTOR', 'PP_EXTRACTOR_SHA', 'HOP', 'HOP_LEDGER_SHA')
    original = tuple(getattr(M, k) for k in keys)
    try:
        for k, v in zip(keys, (ADAPTER, ADAPTER_SHA, FROZEN, LEDGER_SHA)):
            setattr(M, k, v)
        yield
    finally:
        for k, v in zip(keys, original):
            setattr(M, k, v)


def main():
    need(sys.flags.isolated and sys.dont_write_bytecode, 'invoke with Python -I -B')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', type=Path, required=True)
    p.add_argument('--scope', choices=SCOPES, required=True)
    p.add_argument('--dual-support', type=Path, required=True)
    p.add_argument('--dual-support-sha256', required=True)
    p.add_argument('--e2-report', type=Path, required=True)
    p.add_argument('--e2-report-sha256', required=True)
    p.add_argument('--e4-summary', type=Path, required=True)
    p.add_argument('--e4-summary-sha256', required=True)
    p.add_argument('--extra-heads', type=Path)
    p.add_argument('--extra-heads-sha256')
    modes = p.add_mutually_exclusive_group(required=True)
    modes.add_argument('--out', type=Path)
    modes.add_argument('--check-inputs-only', action='store_true')
    args = p.parse_args()
    if (args.extra_heads is None) != (args.extra_heads_sha256 is None):
        p.error('--extra-heads and --extra-heads-sha256 must be paired')
    if args.out is not None and args.extra_heads is None:
        p.error('formal query requires the predeclared E3/E5 pack for the same support seal')
    args.frozen_stage = args.stage   # SC200 frozen staging is not used for the ScanNet++ raw axis.
    need(all(x.is_absolute() and C.ROOT in x.parents for x in (args.dual_support, args.e2_report,
              args.e4_summary, args.extra_heads) if x is not None), 'read only explicitly authorized work-disk artifacts')
    if args.out is not None:
        C.safe_directories(args.stage, args.frozen_stage, args.out)
        C.check_launcher()
    scope = preflight(args)
    rows, report, digest = M.axis_for(scope, args.frozen_stage)
    if args.check_inputs_only:
        print(json.dumps({'scope': scope.name, 'checkpoint_sha256': scope.checkpoint_sha,
                          'support_seal_sha256': scope.support_seal_sha, 'manifest_sha256': digest,
                          'scenes': len(rows), 'points': sum(row['points'] for row in rows),
                          'branches': list(scope.readouts.branches)}, allow_nan=False))
        return
    with source_environment():
        M.run(args, scope, rows, report, digest)


if __name__ == '__main__':
    main()
