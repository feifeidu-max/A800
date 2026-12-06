#!/usr/bin/env python3
"""Run one frozen, in-domain k5 query scope using SC200 or ScanNet++ geometry."""
import argparse
from dataclasses import dataclass
import hashlib
import importlib.util
import io
import json
import os
from pathlib import Path
import re
import sys
import time
import zipfile

import numpy as np


def load_core():
    path = Path(__file__).resolve().with_name('query_multihead_sc200.py')
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != '32dd23a9b6c93bcf9b49e1fa247e96777f8062ae39d061f01d9241622981715c':
        raise RuntimeError('unexpected first-scope worker bytes')
    spec = importlib.util.spec_from_file_location('hcis_query_core', path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    exec(compile(payload, str(path), 'exec'), mod.__dict__)
    return mod


C = load_core()
need = C.need
HOP = C.ROOT / 'work2_hop3d_readout_20261123_v3'
HOP_LEDGER = HOP / 'plans_v1/source_ledger.json'
HOP_LEDGER_SHA = '9e2b93fc6cd96e5aa341e75e63f26626697bb442b8df06134623d679774b05d8'
HOP_E4 = C.ROOT / 'hcis_fedfold_e4_batch_20261130.XVgVOq/results'
HOP_E4_SHA = '677619836dd7f40857a594bdc7bcd37b00e8dc5322d08f6c9a87c103e36c1378'
DUAL_E4_SHA = '8aa40057b84a274deea9f2a806a3ecf9e8c3b4d595c7bb930e7e08f36cce0cab'
PP_REPORT = C.ROOT / 'work2_pipeline_revisit_20261112_v1/runs/bfull_reg1_a2/report.json'
PP_REPORT_SHA = 'fb47c1a71bb7c6f60f60f4e5f8cdd203a329d1fde5dff587b45e12fb461997a7'
PP_EXTRACTOR = HOP / 'bundle_v1/scannetpp_raw/feature_io.py'
PP_EXTRACTOR_SHA = '9ed8af83602747232c32526a135a35ba078828feb1e4cd7fad7b0387565c3fef'
BACKBONE = {
    'pointcept/models/point_transformer_v3/point_transformer_v3m1_base.py':
        '226b5876367e1f7a4ae789bd3ad8c1e2fde4406d88d3e07e685274fec74c8b0b',
    'pointcept/models/utils/structure.py': 'ef926b65f7ccdf7c384e44cf75946d4cbd6061459581ae5e3c0606b78b223e90',
}
DATASETS = {
    'sc200': ('ScanNet200', 57, C.SCENE, 312, 49540568, '121bd0f3809bb04d575a56afef6c0d73b0eeb6dabc69e18bd63530b402310771'),
    'scpp': ('ScanNet++', 30, re.compile(r'[0-9a-f]{10}'), 50, 75624966,
             'f01e5eb4d33654d94ddee806a6d1edce778bce6150659e5abfbf193887017172'),
}
FAMILY = {'dualteacher': 'DualTeacher_frozen_student', 'hop3d': 'HOP3D_same_protocol_reproduction'}
SCOPES = tuple(f'{model}_{ds}_k5_r{r}' for model, ds in (
    ('dualteacher', 'sc200'), ('hop3d', 'sc200'), ('hop3d', 'scpp')) for r in range(1, 6))
E2_SHA = dict(zip(SCOPES, (
    C.R1_INPUTS[C.E2_BASE],
    '5939f6c53b69cf516f704ab14d7d689e5db81f1bbb1ac5d5bf3889f1cb11b886',
    '30972cfa14fe46d4f16bc080a176a7dc2a28504f8f27929eeb1d7cc937c3ee9a',
    'fa307ec44b0c0f64f08b2e48e1d93a207cc9ae3c4a4eaede6298c5e366ac5068',
    '2c11bb009f53f82daa7b65574421d04ccc1fe269e29bbf6110a0d5a2d279a9d7',
    '6f95352745a49be946543e97a748a0a6983f1d2f02272f025efe1ffb3d0e4b30',
    'b61e059dff5ed0d3a2ff1acff1d4d5843dc8e0a6b3441af6133eea143f9b9352',
    'aa440d9be0ed71648fd2dbc2163eb93995191be2bf84c24e983716743285fb02',
    'af5e9faaab5ead5695a90efa6af41724b3473514e370a79b2fdde3c3f4f90a31',
    'fc8f0fcb4d3d3c3f75bfe2c744071a65b7370caf8fef63b1f042c0afc5606b74',
    '513ce9be6b10eb8c32e1d466b3b6aed3f740b744dc87fed7729c0ecc216d313b',
    '6a68d4697804d2b93f451777f46f371ef918fde3135edb10725ffacb7f98252a',
    'f40302560abc0560b2f8556d897f11ffdb537e85ad4fc3516dc6546e1edb5e98',
    '369df8304a65bacaddfbc4001ce3ff7b42cee0422436ed5ad37e3a488c7a54a9',
    '56b06b0c75dd7dff6c74d0ba5dd79f93e26ec948f20ca669ff95795a7dd012af',
)))
# Date suffix, config, checkpoint, state, registration text, support seal.
DUAL = {
    2: ('20260828', '486971357b5a3620d8d70c171281cbaea5144fcc5575cd2e26b717883b378554',
        'abfc4f6a84ee39501bc0ac70044487512f9167525955bd5add4c6984e6bfce65',
        'a2be4865d7eecd3770709d672979b0ded7d29b366257be61d3a808eeb99b22c3',
        'c85537b9fbfd0fb833d46f4cce4705463ea90b7dc3cd9915026129893f776ced',
        '923faa4176cae35d4dd54b3696897873333b0445af26b095f097a367f6151ac5'),
    3: ('20260902', '449454b8ad38c89672d8468c29ce0c7e81c077b6c4a183490ed542cbbf8fc889',
        'cd27f08a182af091680fd78895fac8d8b81f26b7cea3ec4b0d78dfe964df9bba',
        'e76220b3b10cd2a012a0333cfef49e18ec9f1e7beecb876d6d41127f1ec7444d',
        '4a0875787e2d9c694faa2990c64847dd3d946f224f62495855c8318e352af15d',
        '674d96014ecd2dd0eef43272827a2bba3b99ff23de97ba0baad33f673f1e9e8d'),
    4: ('20260828', '6c9ea485c74be5a61e40f6ea1d3674f6c5c2cdc6c822c5090572cf192d0939c9',
        '79981f3723bc8837f35bbf0d5b6040c6fad5ce4a3affaf17e83b6534416b764a',
        '2da7141a2ff4db5018f3577a0b36241bb9976a7d9205ab106cb17a66dfc3c76a',
        'b510b2af255e97a67af1a7c116651c08055be882f65ec618bd072b6b0ac4bd3a',
        'f60c9785cc8fb87dcfa9cece5075d7f3cf1b78c54248100c919ff58805e68570'),
    5: ('20260828', 'a683fbd57d5d0bf018d905cdd23055babcc86c2917ad0d7d95ba4e2a4dc4d20b',
        'dd9af390c49fb2f5c2ecd00921bbd69f6bdbe8ce88f84d47675052161ce198f2',
        '2330454cba5a174b18c061fd69331c52c48a75195848d5fb2ace2f70d49a9908',
        '67ad47f71c464ca4020a6614cf879f3ce2915fe755e7ced2da0fdd09961a43ed',
        'a496532bcad0ad73c8dff8ec472e4c0eb7eb062f41ae0ccbd7c28f323c6b4bf9'),
}
E2_OTHER = tuple(k for k in C.E2_NAMES if k != 'sgca_archived_mix')
SCHEMA = 'hcis_fedfold_full_query_matrix_prediction_seal_v1'


@dataclass
class Scope:
    name: str
    family: str
    ds: str
    registration: int
    config: Path
    config_sha: str
    checkpoint: Path
    checkpoint_sha: str
    state_sha: str
    support: Path
    support_sha: str
    support_seal_sha: str
    readouts: object
    assets: dict
    geometry: dict
    source_hashes: dict

    @property
    def data_root(self):
        return C.DATA if self.ds == 'sc200' else C.DATA.with_name('ScanNetpp')

    @property
    def classes(self):
        return DATASETS[self.ds][1]


@dataclass
class ExtendedReadouts(C.Readouts):
    extra: dict

    @property
    def branches(self):
        return super().branches + tuple(self.extra)


def add_extra_heads(scope, path, digest):
    need(path.suffix == '.npz' and C.DIGEST.fullmatch(digest) and C.regular(path).stat().st_size <= 32 * 1024**2,
         'unexpected extra readout pack or digest')
    payload = C.bound_bytes(path, digest)
    names = {'schema', 'metadata', 'name', 'W', 'bias', 'class_valid', 'temperature', 'alpha'}
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        need(len(z.infolist()) == len(names) and set(z.namelist()) == {key + '.npy' for key in names}
             and sum(entry.file_size for entry in z.infolist()) <= 32 * 1024**2, 'extra readout archive layout differs')
    with np.load(io.BytesIO(payload), allow_pickle=False, max_header_size=4096) as z:
        need(z['schema'].item() == 'hcis_fedfold_extra_readouts_v1' and z['name'].ndim == 1,
             'unknown extra readouts schema')
        branches = tuple(z['name'].tolist())
        meta = json.loads(z['metadata'].item())
        m, k = len(branches), scope.classes
        need(0 < m <= 128 - len(scope.readouts.branches) and len(set(branches)) == m
             and all(isinstance(key, str) and re.fullmatch(r'e[35]__[a-zA-Z0-9_.-]{1,144}', key) for key in branches)
             and not set(branches).intersection(scope.readouts.branches) and tuple(meta['branches']) == branches,
             'extra branch names or predeclared order differ')
        need(tuple(meta[key] for key in ('dataset', 'shot', 'registration', 'scope', 'encoder_sha256',
                                        'model_state_sha256', 'support_seal_sha256')) ==
             (DATASETS[scope.ds][0], 5, scope.registration, scope.name, scope.checkpoint_sha, scope.state_sha,
              scope.support_seal_sha) and meta['class_order'] == 'frozen checkpoint native local indices [0,K)'
             and meta['support_only'] is True and meta['query_accessed'] is False, 'extra support identity differs')
        w, bias, mask, t, alpha = (z[key] for key in ('W', 'bias', 'class_valid', 'temperature', 'alpha'))
    need(w.shape == (m, C.D, k) and bias.shape == mask.shape == (m, k) and t.shape == alpha.shape == (m,)
         and all(v.dtype == np.dtype('<f8') and np.isfinite(v).all() for v in (w, bias, t, alpha))
         and mask.dtype == np.dtype('bool') and mask.any(1).all() and (t > 0).all()
         and ((0 <= alpha) & (alpha <= 1)).all(), 'unexpected extra readout dimensions or calibration')
    heads = {key: (w[i], bias[i], mask[i], float(t[i]), float(alpha[i])) for i, key in enumerate(branches)}
    old = scope.readouts
    scope.readouts = ExtendedReadouts(old.e2, old.e4, {**old.asset_sha256, str(path): digest}, heads)
    scope.assets[path] = digest


def bound_json(path, digest):
    return json.loads(C.bound_bytes(path, digest))


def load_candidates(candidate_dir, e4_root, name, ds, model, registration, checkpoint_sha, state_sha):
    if name == SCOPES[0]:
        pack = C.r1_readouts(candidate_dir)
        return pack, {candidate_dir / k: v for k, v in pack.asset_sha256.items()}, None
    dataset, k = DATASETS[ds][:2]
    key = f'{ds}_k5_r{registration}'
    is_hop = model == 'hop3d'
    batch = e4_root if is_hop else candidate_dir / 'e4_dual_sc200_r2_r5'
    seal_path = batch / 'batch_seal.json'
    seal_sha = HOP_E4_SHA if is_hop else DUAL_E4_SHA
    seal = bound_json(seal_path, seal_sha)
    need(seal['status'] == 'complete' and seal['schema'] == 'hcis_fedfold_e4_multi_support_seal_v1',
         'unexpected E4 batch seal')
    records = [r for r in seal['records'] if r['key'] == key]
    need(len(records) == 1, 'missing or duplicate current registration E4 record')
    row, = records
    report_path = batch / key / 'summary.json'
    report_sha = row['sha256' if is_hop else 'summary_sha256']
    doc = bound_json(report_path, report_sha)
    info, privacy = doc['input'], doc['privacy_scope']
    need(doc['schema'] == 'hcis_fedfold_e4_multi_support_v1' and doc['status'] == 'completed'
         and doc['key'] == key and doc['no_query_data'] is True and doc['no_gpu'] is True
         and doc['mechanism_sha256'] == seal['mechanism_sha256'] and doc['loader_sha256'] == seal['loader_sha256']
         and privacy['query_accessed'] is False and privacy['noise_plan']['full_candidate_draw_index_predeclared'] == 0
         and tuple(info[x] for x in ('dataset', 'shot', 'registration', 'source_model', 'encoder_sha256',
                                    'native_base_classes', 'class_order', 'local_classes', 'role')) ==
         (dataset, 5, registration, FAMILY[model], checkpoint_sha, 12, 'base_first_native_local_indices', k, 'train_support')
         and info['row_alignment_and_whitelist_verified'] is True, 'E4 support identity changed')
    if state_sha is not None:
        need(info['model_state_sha256'] == state_sha, 'E4 model state mismatch')
    e2_path = candidate_dir / f'e2_{name}_readouts.npz'
    e4_path = batch / key / 'readouts.npz'
    assets = {e2_path: E2_SHA[name], e4_path: doc['readout_npz_sha256'],
              report_path: report_sha, seal_path: seal_sha}
    with np.load(io.BytesIO(C.bound_bytes(e2_path, assets[e2_path])), allow_pickle=False, max_header_size=4096) as z:
        need(set(z.files) == {'schema', 'metadata', 'name', 'W', 'bias', 'class_valid', 'temperature', 'alpha'} and
             z['schema'].item() == 'e2_readouts_v1' and tuple(z['name'].tolist()) == E2_OTHER,
             'unexpected E2 branch axis')
        meta = json.loads(z['metadata'].item())
        w, bias, mask, t, alpha = (z[x] for x in ('W', 'bias', 'class_valid', 'temperature', 'alpha'))
    m = len(E2_OTHER)
    need(tuple(meta[x] for x in ('dataset', 'shot', 'registration', 'source_model', 'encoder_sha256', 'native_base_classes')) ==
         (dataset, 5, registration, FAMILY[model], checkpoint_sha, 12)
         and meta['class_order'] == 'frozen checkpoint native local indices [0,K)'
         and w.shape == (m, C.D, k) and bias.shape == mask.shape == (m, k) and t.shape == alpha.shape == (m,)
         and all(v.dtype == np.dtype('<f8') and np.isfinite(v).all() for v in (w, bias, t, alpha))
         and mask.dtype == np.dtype('bool') and mask.any(1).all() and (t > 0).all()
         and ((0 <= alpha) & (alpha <= 1)).all(), 'unexpected E2 encoder or candidate layout')
    e2 = {branch: (w[i], bias[i], mask[i], float(t[i]), float(alpha[i])) for i, branch in enumerate(E2_OTHER)}
    with np.load(io.BytesIO(C.bound_bytes(e4_path, assets[e4_path])), allow_pickle=False, max_header_size=4096) as z:
        need(tuple(z.files) == C.E4_NAMES, 'unexpected E4 branch axis')
        e4 = {key: z[key] for key in C.E4_NAMES}
    need(all(w.shape == (C.D, k) and w.dtype == np.dtype('<f8') and np.isfinite(w).all() for w in e4.values()),
         'unexpected E4 FP64 readout shape')
    return C.Readouts(e2, e4, {str(p): v for p, v in assets.items()}), assets, info


def scope_inputs(name, candidate_dir, frozen_stage, e4_root):
    need(name in SCOPES, 'scope is not one of the 15 sealed in-domain evaluations')
    model, ds, _, rs = name.split('_')
    r = int(rs[1:])
    key = f'{ds}_k5_r{r}'
    data = C.DATA if ds == 'sc200' else C.DATA.with_name('ScanNetpp')
    support = data / f'{ds}_regis_5_{10*r}.txt'
    ledger = bound_json(HOP_LEDGER, HOP_LEDGER_SHA)
    need(ledger['query_gt_read'] is False and ledger['checkpoint_tensors_loaded'] is False,
         'source ledger provenance mismatch')
    entry = ledger['entries'][key]
    need(tuple(entry[k] for k in ('dataset', 'shot', 'regis', 'num_base', 'num_classes', 'query_inventory_sha256')) ==
         (ds, 5, r, 12, DATASETS[ds][1], DATASETS[ds][-1])
         and Path(entry['source_root']) == C.REPO and Path(entry['data_root']) == data
         and Path(entry['support_path']) == support and len(entry['query_geometry']) == DATASETS[ds][3],
         'frozen scene or registration ledger mismatch')
    if model == 'hop3d':
        need(entry['teacher_control'] == 'no_extra_dualteacher_anchor' and entry['anchor_path'] is None
             and entry['dual_teacher_strict'] is False and entry['blocked_reason'] is None, 'unexpected HOP3D source')
        path_cfg, cfg_sha, path_ckpt, ckpt_sha, support_sha = (entry[z] for z in (
            'config_path', 'config_sha256', 'checkpoint_path', 'checkpoint_sha256', 'support_sha256'))
        config, checkpoint = Path(path_cfg), Path(path_ckpt)
        pack, assets, e4_id = load_candidates(candidate_dir, e4_root, name, ds, model, r, ckpt_sha, None)
        run = HOP / 'runs' / f'{key}_support_s20261106_a1'
        identity, seal_path = run / 'identity.json', run / 'seal.json'
        ident_sha, seal_sha = e4_id['identity_sha256'], e4_id['seal_sha256']
        ident, seal = bound_json(identity, ident_sha), bound_json(seal_path, seal_sha)
        inp = ident['inputs']
        state = ident['model_state_sha256']
        fields = ('dataset', 'shot', 'regis', 'config_path', 'config_sha256', 'checkpoint_path', 'checkpoint_sha256',
                  'support_sha256', 'query_inventory_sha256', 'source_sha256')
        need(seal['status'] == 'complete' and seal['stage'] == 'support' and seal['key'] == key
             and seal['files']['identity.json'] == ident_sha and seal['inputs'] == inp
             and seal['extra']['model_state_sha256'] == state == e4_id['model_state_sha256']
             and seal['extra']['dual_teacher_checkpoint_reuse'] is False
             and ident['seed'] == seal['seed'] == C.SEED and inp['ledger_sha256'] == HOP_LEDGER_SHA
             and all(inp[k] == entry[k] for k in fields), 'HOP3D bank identity mismatch')
        assets.update({identity: ident_sha, seal_path: seal_sha})
    elif r == 1:
        config, checkpoint = frozen_stage / 'config_inference.py', C.CHECKPOINT
        cfg_sha, ckpt_sha, state, support_sha = C.CONFIG_SHA, C.CHECKPOINT_SHA, C.STATE_SHA, C.SUPPORT_SHA
        pack, assets, _ = load_candidates(candidate_dir, e4_root, name, ds, model, r, ckpt_sha, state)
        seal_sha = json.loads(C.bound_bytes(candidate_dir / 'dp_real.json', C.R1_INPUTS['dp_real.json']))[
            'input']['source_cache_seal_sha256']
    else:
        date, cfg_sha, ckpt_sha, state, support_sha, seal_sha = DUAL[r]
        exp = C.CHECKPOINT.parents[2] / f'dualteach_f2_anchor_v2a12_k5_regis{r}_{date}'
        config, checkpoint = exp / 'config.py', exp / 'model' / f'regis{r}_model_last.pth'
        pack, assets, e4_id = load_candidates(candidate_dir, e4_root, name, ds, model, r, ckpt_sha, state)
        need(e4_id['seal_sha256'] == seal_sha, 'dual-teacher support seal mismatch')
    need(support_sha == entry['support_sha256'], 'registration text identity differs')
    assets[HOP_LEDGER] = HOP_LEDGER_SHA
    source = {name: digest for name, digest in entry['source_sha256'].items()
              if not (ds == 'sc200' and ('scannetpp' in name))
              and not (ds == 'scpp' and (name.endswith('/scannet.py') or 'scannet/meta_data' in name))}
    source.update(BACKBONE)
    return Scope(name, model, ds, r, config, cfg_sha, checkpoint, ckpt_sha, state, support, support_sha,
                 seal_sha, pack, assets, entry['query_geometry'], source)


def axis_for(scope, frozen_stage):
    dataset, _, pattern, expected, points, _ = DATASETS[scope.ds]
    if scope.ds == 'sc200':
        axis, _ = C.load_manifest(frozen_stage)
        want = {row['scene']: row for row in axis}
        manifest, manifest_sha = frozen_stage / 'experiment_inputs.json', C.MANIFEST_SHA
    else:
        manifest, manifest_sha = PP_REPORT, PP_REPORT_SHA
        report = bound_json(manifest, manifest_sha)
        order = report['scene_order']
        need(report['query_gt_read'] is False and len(order) == len(report['scenes'])
             and set(order) == set(report['scenes']), 'unexpected ScanNet++ frozen raw axis')
        want = {scene: report['scenes'][scene] for scene in order}
    need(len(want) == expected and set(want) == set(scope.geometry)
         and all(pattern.fullmatch(s) for s in want) and sum(item['points'] for item in want.values()) == points,
         'official geometry inventory mismatch: ' + dataset)
    rows = []
    for scene, row in want.items():
        geometry = scope.geometry[scene]
        need(set(geometry) == set(C.GEOMETRY) and type(row['points']) is int and row['points'] > 0,
             'invalid geometry axis')
        for kind, item in geometry.items():
            need(C.DIGEST.fullmatch(item['sha256']) and type(item['bytes']) is int and item['bytes'] > 0,
                 'invalid frozen geometry metadata')
            if scope.ds == 'sc200':
                need(all(item[k] == row['geometry'][kind][k] for k in ('sha256', 'bytes')),
                     'ScanNet200 frozen inventories differ')
        result = {'scene': scene, 'points': row['points'], 'geometry': geometry}
        if scope.ds == 'scpp':
            nv = row['representatives']
            need(type(nv) is int and 0 < nv <= row['points'], 'unexpected ScanNet++ representative count')
            result['representatives'] = nv
        rows.append(result)
    return rows, manifest, manifest_sha


def representative_predictions(raw, p0, readouts, block=C.BLOCK):
    """Identical D12 rules with a variable native vocabulary, before inverse expansion."""
    n, k = p0.shape
    extra = getattr(readouts, 'extra', {})
    if k == C.K and not extra:
        return C.predict(raw, p0, readouts, block=block)
    need(k in (C.K, DATASETS['scpp'][1]) and raw.shape == (n, C.D) and n > 0 and block > 0
         and raw.dtype == p0.dtype == np.dtype('<f4'), 'representative shape or precision changed')
    out = np.empty((len(readouts.branches), n), dtype=np.uint8)
    mixed = (*enumerate(readouts.e2.values(), 1),
             *enumerate(extra.values(), 1 + len(readouts.e2) + len(readouts.e4)))
    for pos in range(0, n, block):
        sl = slice(pos, pos + block)
        x, p = raw[sl].astype(np.float64), p0[sl].astype(np.float64)
        mass = p.sum(axis=1, keepdims=True)
        need(np.isfinite(p).all() and ((0 <= p) & (p <= 1)).all() and np.allclose(mass, 1., atol=1e-5, rtol=0),
             'invalid source probabilities')
        out[0, sl] = p.argmax(1)
        p /= mass
        finite = np.isfinite(x).all(1)
        need(not readouts.e4 or finite.all(), 'pure E4 cannot score a nonfinite point')
        good = finite & np.any(x != 0., axis=1)
        xf, pf = (x, p) if good.all() else (x[good], p[good])
        for i, (weight, bias, valid, temp, alpha) in mixed:
            out[i, sl] = out[0, sl]
            if not len(xf) or alpha == 0.:
                continue
            z = xf @ weight + bias
            need(np.isfinite(z).all(), 'nonfinite E2 affine scores')
            z[:, ~valid] = -np.inf
            z -= z.max(1, keepdims=True)
            z /= temp
            np.exp(z, out=z)
            z /= z.sum(1, keepdims=True)
            out[i, sl][good] = ((1. - alpha) * pf + alpha * z).argmax(1)
        for i, weight in enumerate(readouts.e4.values(), 1 + len(readouts.e2)):
            z = x @ weight
            need(np.isfinite(z).all(), 'nonfinite E4 scores')
            out[i, sl] = z.argmax(1)
    return out


def validate_inverse(inverse, n, nv):
    inv = np.asarray(inverse)
    need(inv.shape == (n,) and np.issubdtype(inv.dtype, np.integer) and 0 < nv <= n
         and inv.min() >= 0 and inv.max() < nv, 'invalid ScanNet++ raw-to-representative axis')
    inv = np.ascontiguousarray(inv, dtype='<i8')
    need(np.all(np.bincount(inv, minlength=nv) > 0), 'inverse does not cover every representative')
    return inv


def expand_labels(pred, inverse):
    if inverse is None:
        return pred
    out = np.empty((pred.shape[0], len(inverse)), dtype=np.uint8)
    for i, labels in enumerate(pred):
        np.take(labels, inverse, mode='clip', out=out[i])  # Inverse was validated before inference.
    return out


class ReadAudit:
    def __init__(self, scope):
        self.root, self.support = scope.data_root, scope.support
        self.protected = (C.DATA, C.DATA.with_name('ScanNetpp'), C.REPO, HOP, C.CHECKPOINT.parents[3])
        self.aliases = (C.REPO / 'data/ScanNet200', C.REPO / 'data/ScanNetpp')
        self.current = set()
        self.opens = {}

    def __call__(self, event, values):
        if event != 'open' or not values or not isinstance(values[0], (str, bytes)):
            return
        path = Path(os.path.abspath(os.fsdecode(values[0])))
        need(path.name.lower() not in {'segment.npy', 'segment100.npy', 'segment200.npy', 'instance.npy',
                                       'semantic.npy', 'label.npy', 'labels.npy', 'label_ids.npy'}
             and not any(key in path.parts for key in ('open3dis_cache', 'regionplc_val_evidence',
                     'regionplc_train_evidence_pp', '.ssh', '.olsauth')), 'blocked label, teacher or credential path')
        if any(root in path.parents for root in self.aliases):
            path = Path(os.path.realpath(path))
        if any(root in path.parents for root in self.protected):
            need(not values[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND),
                 'frozen research inputs are read-only')
        if any(root in path.parents for root in self.protected[:2]) and path != self.support:
            need(self.root in path.parents and path in self.current, 'only current-scope scene geometry is permitted')
            self.opens[path] = self.opens.get(path, 0) + 1


def extract_pp(torch, fio, ex, ds, collate, scene, points, reps):
    captured = []

    def capture(_module, _inputs, value):
        captured.append((value.feat if hasattr(value, 'feat') else value).detach())

    with ex._rng(fio.stable_seed(C.SEED, 'val', scene)), torch.no_grad(), torch.autocast(device_type='cuda', enabled=False):
        try:
            prepared = ds.prepare_test_data(ds.scene_to_idx[scene])
            segment, origin = np.asarray(prepared['segment']), np.asarray(prepared['origin_segment'])
            need(len(ds.raw_coord) == points and segment.shape == (reps,) and origin.shape == (points,)
                 and np.all(segment == fio.IGNORE_INDEX) and np.all(origin == fio.IGNORE_INDEX),
                 'ScanNet++ placeholder or raw axis mismatch')
            inverse = validate_inverse(prepared['inverse'], points, reps)
            fragments = prepared.pop('fragment_list')
            del prepared, segment, origin, ds.raw_coord
            acc = fio.FragmentAccumulator(reps, ex.num_classes, C.D)
            hook = ex.model.backbone.register_forward_hook(capture)
            try:
                for i, fragment in enumerate(fragments):
                    batch = fio.query_model_input(collate([fragment]))
                    index = batch['index'].cpu().numpy()
                    need(index.ndim == 1 and 0 < len(index) <= 102400, 'bad ScanNet++ fragment index')
                    batch = {k: v.to(ex.device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                             for k, v in batch.items()}
                    z = ex.model(batch)['seg_logits']
                    need(len(captured) == 1 and captured[0].shape == (len(index), C.D)
                         and z.shape == (len(index), ex.num_classes), 'native same-pass extraction changed')
                    feat = captured.pop().float().cpu().numpy()
                    prob = torch.softmax(z, dim=-1).float().cpu().numpy()
                    acc.add(index, prob, feat)
                    fragments[i] = None
                    del z, feat, prob, index, batch, fragment
                    if ex.cfg.get('empty_cache', False):
                        torch.cuda.empty_cache()
            finally:
                hook.remove()
                captured.clear()
            need(acc.fragments == len(fragments) > 0, 'incomplete ScanNet++ fragments')
            p0, raw = acc.finish(None, reps)
            info = {'fragments': acc.fragments, 'backbone_forwards': acc.fragments,
                    'min_point_visits': int(acc.count.min()), 'max_point_visits': int(acc.count.max()),
                    'representatives': reps, 'inverse_sha256_le_int64': C.sha(inverse)}
            return raw, p0, inverse, info
        finally:
            if hasattr(ds, 'raw_coord'):
                del ds.raw_coord


def write_set(out, scope, rows, infer, final_meta):
    branches = scope.readouts.branches
    _, classes, scene_pattern, count, points, _ = DATASETS[scope.ds]
    expected = {row['scene'] for row in rows}
    need(len(expected) == count == len(rows) and sum(r['points'] for r in rows) == points
         and all(scene_pattern.fullmatch(s) for s in expected), 'cannot start with a partial prediction axis')
    started = time.perf_counter()
    out.mkdir(mode=0o700, exist_ok=False)
    pdir = out / 'predictions'
    pdir.mkdir(mode=0o700)
    records = []
    with (out / 'run_rows.jsonl').open('x', encoding='utf-8') as log:
        for i, row in enumerate(rows, 1):
            scene, n = row['scene'], row['points']
            pred, details = infer(row)
            need(pred.shape == (len(branches), n) and pred.dtype == np.uint8 and pred.flags.c_contiguous
                 and int(pred.max()) < classes, f'{scene}: unexpected predictions for the raw axis')
            raw = memoryview(pred).cast('B')
            digest = C.sha(raw)
            with (pdir / (scene + '.bin')).open('xb') as stream:
                need(stream.write(raw) == len(raw), 'short prediction write')
            del raw, pred
            record = dict(details, scene=scene, points=n, sha256=digest)
            log.write(json.dumps(record, allow_nan=False) + '\n')
            log.flush()
            records.append(record)
            if i <= 3 or i % 10 == 0 or i == count:
                print(f'{scope.name} ROOMS {i}/{count} {scene}; wall={time.perf_counter()-started:.1f}s', flush=True)
    need(len(records) == count and {p.name for p in pdir.iterdir()} == {s + '.bin' for s in expected},
         'partial predictions cannot be sealed')
    for row in records:
        path = C.regular(pdir / (row['scene'] + '.bin'))
        need(path.stat().st_size == len(branches) * row['points'] and C.file_sha(path) == row['sha256'],
             'prediction size or hash changed before sealing: ' + row['scene'])
    axes = json.dumps([(r['scene'], r['points']) for r in records], separators=(',', ':')).encode('ascii')
    doc = dict(final_meta(), schema=SCHEMA, status='sealed', scope=scope.name, dataset=DATASETS[scope.ds][0],
               dataset_key=scope.ds, model_family=scope.family, registration=scope.registration, shot=5, seed=C.SEED,
               query_labels_read=False, evaluation_performed=False, features_or_scores_written=False,
               branches=list(branches), rows=records, num_classes=classes, layout='uint8 C-order B x N',
               point_order='original raw NPY rows', axes_sha256=C.sha(axes), total_points=points,
               prediction_bytes=len(branches) * points, wall_seconds=time.perf_counter() - started)
    payload = C.json_bytes(doc)
    pending = out / '.prediction_seal.pending'
    with pending.open('xb') as stream:
        stream.write(payload)
        stream.flush()
        os.fsync(stream.fileno())
    need(pending.read_bytes() == payload, 'prediction seal readback differs')
    pending.rename(out / 'prediction_seal.json')
    print(json.dumps({'scope': scope.name, 'output': str(out), 'seal_sha256': C.sha(payload),
                      'scenes': count, 'branches': len(branches), 'points': points}), flush=True)


def run(args, scope, rows, manifest, manifest_sha):
    C.safe_directories(args.stage, args.frozen_stage, args.out)
    launcher = C.check_launcher()
    gpu_index = {35: '5', 57: '6'}[launcher['reservation_id']]
    need(os.environ.get('HCIS_GPU_INDEX') == gpu_index, 'launcher GPU index differs from reservation')
    audit = ReadAudit(scope)
    sys.addaudithook(audit)
    extractor, extractor_sha = (C.EXTRACTOR, C.EXTRACTOR_SHA) if scope.ds == 'sc200' else (PP_EXTRACTOR, PP_EXTRACTOR_SHA)
    assets = {scope.config: scope.config_sha, scope.checkpoint: scope.checkpoint_sha, scope.support: scope.support_sha,
              manifest: manifest_sha, extractor: extractor_sha, **scope.assets}
    assets.update({C.REPO / file: digest for file, digest in scope.source_hashes.items()})
    if scope.ds == 'scpp':
        assets[HOP / 'bundle_v1/joint_inference/feature_io.py'] = C.EXTRACTOR_SHA
    stamps = {p: C.bound_file(p, digest) for p, digest in assets.items()}
    fio = C.load_bound_module(extractor, extractor_sha, 'hcis_query_matrix_extractor')
    fio._find_root = lambda _: C.REPO
    import torch
    need(torch.cuda.device_count() == 1, 'launcher must expose one GPU only')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    kwargs = {'expected_metadata': dict(regis=scope.registration, shot=5, config_sha256=scope.config_sha,
                                        checkpoint_sha256=scope.checkpoint_sha, support_sha256=scope.support_sha
                                        )} if scope.ds == 'scpp' else {}
    ex = fio.FrozenExtractor(scope.config, scope.checkpoint, device='cuda:0', seed=C.SEED, **kwargs)
    need(ex.shot == 5 and ex.regis == scope.registration and ex.data_root == scope.data_root
         and ex.num_base == 12 and ex.num_classes == scope.classes and ex.config_sha256 == scope.config_sha
         and ex.checkpoint_sha256 == scope.checkpoint_sha, 'frozen extractor registration or vocabulary changed')
    ex._ensure_model()
    need(ex.sha256_model() == scope.state_sha and not ex.model.training
         and not any(p.requires_grad for p in ex.model.parameters()), 'unexpected frozen model state')
    from pointcept.datasets.utils import collate_fn
    ds = ex._dataset('val')
    need(set(ds.scene_to_idx) == {r['scene'] for r in rows}, 'official dataset scene membership changed')

    def infer(row):
        t0 = time.perf_counter()
        scene, n = row['scene'], row['points']
        paths = {scope.data_root / 'val' / scene / (k + '.npy'): v for k, v in row['geometry'].items()}
        audit.current = set(paths)
        try:
            stamps_geom = C.verify_geometry(paths)
            t1 = time.perf_counter()
            if scope.ds == 'sc200':
                raw, p0, detail = C.extract_room(torch, fio, ex, ds, collate_fn, scene, n)
                inverse = None
            else:
                raw, p0, inverse, detail = extract_pp(torch, fio, ex, ds, collate_fn, scene, n, row['representatives'])
            t2 = time.perf_counter()
            need(all(C.sid(p) == old and audit.opens.get(p, 0) >= 2 for p, old in stamps_geom.items()),
                 'verified geometry changed or was not used')
            rep = representative_predictions(raw, p0, scope.readouts)
            del p0, raw
            pred = expand_labels(rep, inverse)
            del rep, inverse
            detail.update(geometry_seconds=t1-t0, extract_seconds=t2-t1, readout_seconds=time.perf_counter()-t2)
            return pred, detail
        finally:
            audit.current.clear()

    def final_meta():
        need(len(audit.opens) == len(rows) * len(C.GEOMETRY) and ex.sha256_model() == scope.state_sha
             and not ex.model.training and all(C.sid(p) == old for p, old in stamps.items()),
             'frozen assets, model or query read inventory changed')
        classes_sha = C.sha(C.json_bytes(ex.class_names))
        return dict(manifest_sha256=manifest_sha, source_ledger_sha256=HOP_LEDGER_SHA,
                    geometry_inventory_sha256=DATASETS[scope.ds][-1], geometry_paths_verified=len(audit.opens),
                    checkpoint_sha256=scope.checkpoint_sha, model_state_sha256=scope.state_sha,
                    config_sha256=scope.config_sha, extractor_sha256=extractor_sha,
                    registration_sha256=scope.support_sha, support_seal_sha256=scope.support_seal_sha,
                    class_names=ex.class_names, raw_class_ids=ex.raw_class_ids, class_order_sha256=classes_sha,
                    input_candidate_sha256=scope.readouts.asset_sha256,
                    script_sha256=C.file_sha(Path(__file__)), core_script_sha256=C.file_sha(Path(C.__file__)),
                    source_rule='native per-fragment FP32 softmax sum then row normalization; argmax',
                    e2_rule='FP64 affine + class mask + support temperature + recorded P0 fusion; degenerate fallback',
                    e4_rule='pure FP64 raw feature @ W argmax; no fitting or fusion',
                    e2_branch_parameters={name: {'temperature': h[-2], 'alpha': h[-1]}
                                          for name, h in scope.readouts.e2.items()},
                    extra_branch_parameters={name: {'temperature': h[-2], 'alpha': h[-1]}
                                             for name, h in getattr(scope.readouts, 'extra', {}).items()},
                    inverse_rule='official inverse on labels only' if scope.ds == 'scpp' else 'identity',
                    runtime=dict(torch=str(torch.__version__), numpy=np.__version__, device=torch.cuda.get_device_name(0),
                                 readout_device='CPU FP64', gpu_index=int(gpu_index), **launcher))

    write_set(args.out, scope, rows, infer, final_meta)


def main():
    need(sys.flags.isolated and sys.dont_write_bytecode, 'invoke with Python -I -B')
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', type=Path, required=True)
    p.add_argument('--scope', choices=SCOPES, required=True)
    p.add_argument('--candidate-dir', type=Path, help='default: --stage')
    p.add_argument('--frozen-stage', type=Path, default=C.DEFAULT_FROZEN)
    p.add_argument('--e4-hop-root', type=Path, default=HOP_E4)
    p.add_argument('--extra-heads', type=Path, help='optional E3/E5 export for this scope only')
    p.add_argument('--extra-heads-sha256', help='predeclared SHA-256 of --extra-heads')
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--out', type=Path)
    mode.add_argument('--check-inputs-only', action='store_true')
    args = p.parse_args()
    if (args.extra_heads is None) != (args.extra_heads_sha256 is None):
        p.error('--extra-heads and --extra-heads-sha256 must be paired')
    if args.out:
        C.safe_directories(args.stage, args.frozen_stage, args.out)
        C.check_launcher()
        if args.extra_heads is not None:
            need(args.extra_heads.is_absolute() and C.ROOT in args.extra_heads.parents,
                 'extra heads must be staged on the authorized work disk')
    scope = scope_inputs(args.scope, args.candidate_dir or args.stage, args.frozen_stage, args.e4_hop_root)
    if args.extra_heads is not None:
        add_extra_heads(scope, args.extra_heads, args.extra_heads_sha256)
    rows, manifest, manifest_sha = axis_for(scope, args.frozen_stage)
    if args.check_inputs_only:
        print(json.dumps({'scope': scope.name, 'checkpoint_sha256': scope.checkpoint_sha,
                          'model_state_sha256': scope.state_sha, 'manifest_sha256': manifest_sha,
                          'scenes': len(rows), 'branches': list(scope.readouts.branches),
                          'points': sum(r['points'] for r in rows)}, allow_nan=False))
        return
    run(args, scope, rows, manifest, manifest_sha)


if __name__ == '__main__':
    main()
