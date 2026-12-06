#!/usr/bin/env python3
"""Read-only E6 preflight, or predict one encoder of a strictly matched E6 pair."""
import argparse
import importlib.util
import io
import json
import os
from pathlib import Path
import sys
import time
from types import SimpleNamespace
import zipfile

import numpy as np


MATRIX_SHA = 'ce878fcaa905d2ccccf467b198f7dbfacf71e6c05b658d7a2cbc04f89e3f1048'


def load_matrix():
    import hashlib
    path = Path(__file__).resolve().with_name('query_multihead_sc200_matrix.py')
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != MATRIX_SHA:
        raise RuntimeError('unexpected frozen matrix worker')
    spec = importlib.util.spec_from_file_location('hcis_e6_frozen_matrix', path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    exec(compile(payload, str(path), 'exec'), module.__dict__)
    return module


M = load_matrix()
C, need = M.C, M.need
SCHEMA = 'hcis_fedfold_e6_paired_pure_prediction_seal_v1'
SUMMARY = C.ROOT / 'hcis_e6_20261130_phase1.AjtICu/real_sc200_k5_r1_tri/e6_summary.json'
SUMMARY_SHA = '1d52f5535d2b835dc46edd115864e58953747919f1748ba179483920348138dc'
R1_KEY_SHA = 'd26d5f099b043328745249f546bad6fb19de3d358a5ec31747adac7ab2d6d39a'
ROLES = ('dual', 'hop3d')
SALT, GROUPS = 'hcis-e6-room-groups-v1|', ('sim_0', 'sim_1')
ARMS = ('local', 'stats_blend', 'classwise_stats_blend')
PURE = 'pure FP64 raw feature @ W argmax; no intercept, mask or fusion'
DUAL_PP = C.REPO / 'dual_teacher_v4/work2_raw_four_settings_20261109'
DUAL_LEDGER_SHA = 'bae05dafa62dbb7d277896c86f48583182da48274c7a620de64904a7c039d471'
DUAL_PP_IO_SHA = '759cd0ed999708274fa906b631c514dc67190c66860e84ad6ed244911b609f63'
SCOPE_SUPPORT_FILES = {'bank.npz', 'identity.json', 'plan.json', 'support_manifest.json'}
MAX_PACK = 16 * 1024**2


def work_path(path):
    need(path.is_absolute() and C.ROOT in path.parents and path.resolve(strict=True) == path,
         'input must be a canonical, authorized work-disk path')
    return path


def args_inputs(parser):
    parser.add_argument('--stage', type=Path, required=True)
    parser.add_argument('--frozen-stage', type=Path, default=C.DEFAULT_FROZEN)
    parser.add_argument('--dataset', choices=('sc200', 'scpp'), default='sc200')
    parser.add_argument('--registration', type=int, choices=range(1, 6), default=1)
    parser.add_argument('--e6-summary', type=Path, default=SUMMARY)
    parser.add_argument('--e6-summary-sha256', default=SUMMARY_SHA)
    parser.add_argument('--personalization', action='store_true', help='add only exported non-global simulated-group variants')


def bound_json(path, digest):
    need(isinstance(digest, str) and C.DIGEST.fullmatch(digest), 'missing SHA-256 for a sealed input')
    return M.bound_json(path, digest)


def load_evidence(args):
    ds, r = args.dataset, args.registration
    key = f'{ds}_k5_r{r}'
    loc = work_path(args.e6_summary)
    need(loc.name in ('e6_summary.json', 'e6_scpp_summary.json') and 0 < C.regular(loc).stat().st_size <= MAX_PACK,
         'expected a bounded E6 support summary')
    if loc == SUMMARY:
        need((ds, r, args.e6_summary_sha256) == ('sc200', 1, SUMMARY_SHA), 'the exact r1 default cannot stand in for another scope')
    outer = bound_json(loc, args.e6_summary_sha256)
    need(outer['runtime']['query_data_read'] is False, 'source E6 evidence is not query-blind')
    if outer['schema'] == 'hcis_e6_scpp_support_attribution_v1':
        need(ds == 'scpp' and outer['mode'] == 'real', 'wrong ScanNet++ evidence scope')
        doc = outer['registration_results'][key]
        vocab = outer['native_vocabulary']
        digest = C.sha(json.dumps(vocab, ensure_ascii=True, sort_keys=True, separators=(',', ':'),
                                  allow_nan=False).encode('ascii'))
        need(doc['candidate_archive']['native_vocabulary_sha256'] == digest and vocab['num_base'] == 12,
             'ScanNet++ native vocabulary is detached from the candidate archive')
    else:
        doc, vocab = outer, None
    k = M.DATASETS[ds][1]
    reg, paired, arc = (doc[name] for name in ('registration', 'pairing', 'candidate_archive'))
    need(doc['schema'] == 'hcis_e6_support_attribution_v1' and doc['status'] == 'complete'
         and tuple(reg[n] for n in ('dataset', 'shot', 'regis', 'seed', 'classes', 'num_base', 'class_order')) ==
         (ds, 5, r, C.SEED, k, 12, 'base_first'), 'wrong completed E6 scope or native vocabulary')
    sides = doc['source_evidence']
    roles = set(sides)
    need(roles in (set(ROLES), set(ROLES) | {'phase1'}) and roles == set(doc['backbones']) == set(arc['backbone_model_sha256'])
         and roles == set(paired['by_backbone']), 'E6 roles or pairing sources differ')
    matched = paired['matched_rows']
    need(paired['identical_selected_key_sets'] is True and paired['key'] == ['scene', 'point_id', 'label']
         and type(matched) is int and matched > 0 and C.DIGEST.fullmatch(paired['matched_key_sha256'])
         and len(paired['matched_by_class']) == k and min(paired['matched_by_class']) > 0
         and sum(paired['matched_by_class']) == matched
         and len(paired['pairwise']) == len(roles) * (len(roles) - 1) // 2
         and all(v['rows'] == matched and v['discarded_rows'] == 0 for v in paired['by_backbone'].values())
         and all(v == {'exact_matched': matched, 'only_left': 0, 'only_right': 0, 'same_scene_point_id_discordant_label': 0}
                 for v in paired['pairwise'].values()), 'E6 support banks are not strictly matched')
    if loc == SUMMARY:
        need(matched == 7142 and paired['matched_key_sha256'] == R1_KEY_SHA and 'phase1' in roles,
             'exact r1 trio changed')
    ro = doc['readout']
    need(ro['schema'] == 'raw_frozen_linear_v1' and ro['score'] == 'X @ W' and ro['source_head_used'] is False
         and arc['shape'] == [C.D, k] and arc['dtype'] == 'float64' and arc['state'] == 'full_matched_support_fit_not_OOF'
         and arc['alpha'] == arc['temperature'] == ro['alpha'] == ro['temperature'] == 1.0,
         'E6 archive is not the full matched-support pure readout')
    pack = work_path(Path(arc['server_path']))
    need(pack.name == 'e6_candidates.npz' and (pack.parent == loc.parent or
         (vocab is not None and pack.parent == loc.parent / key)) and 0 < C.regular(pack).stat().st_size <= MAX_PACK,
         'candidate pack is outside its sealed evidence directory')
    payload = C.bound_bytes(pack, arc['sha256'])
    names = tuple(arc['keys'])
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        need(len(set(names)) == len(names) == len(z.infolist()) and len(names) <= 32
             and set(z.namelist()) == {n + '.npy' for n in names}
             and sum(x.file_size for x in z.infolist()) <= MAX_PACK, 'invalid E6 candidate inventory')
    with np.load(io.BytesIO(payload), allow_pickle=False, max_header_size=4096) as z:
        weights = {n: z[n] for n in names if n.split('__')[0] in ROLES}
    need(all(w.shape == (C.D, k) and w.dtype == np.dtype('<f8') and np.isfinite(w).all() for w in weights.values())
         and all(role + '__global' in weights for role in ROLES), 'missing or invalid E6 FP64 weight')
    return doc, vocab, weights, {loc: args.e6_summary_sha256, pack: arc['sha256']}


def verify_side(doc, role, key):
    item = doc['source_evidence'][role]
    root = work_path(Path(item['path']))
    seal_path = root / 'seal.json'
    seal = bound_json(seal_path, item['seal_sha256'])
    files, tags, state = seal['files'], seal['inputs'], seal['extra']['model_state_sha256']
    reg = doc['registration']
    need((seal['status'], seal['stage'], seal['key'], seal['seed']) == ('complete', 'support', key, C.SEED)
         and set(item['bound_files']) == SCOPE_SUPPORT_FILES
         and all(files[k] == d and C.DIGEST.fullmatch(d) for k, d in item['bound_files'].items())
         and tuple(tags[k] for k in ('key', 'dataset', 'shot', 'regis', 'support_sha256')) ==
         (key, reg['dataset'], 5, reg['regis'], reg['registration_sha256'])
         and tags['config_sha256'] == item['config_sha256'] and tags['checkpoint_sha256'] == item['checkpoint_sha256']
         and state == item['model_state_sha256'] == doc['candidate_archive']['backbone_model_sha256'][role],
         f'{role}: E6 bank lineage differs from its parent support seal')
    identity = bound_json(root / 'identity.json', files['identity.json'])
    plan = bound_json(root / 'plan.json', files['plan.json'])
    manifest = bound_json(root / 'support_manifest.json', files['support_manifest.json'])
    need(identity['inputs'] == tags and identity['model_state_sha256'] == state and identity['seed'] == C.SEED
         and plan['plan_sha256'] == manifest['plan_sha256'] == item['plan_sha256']
         and plan['split'] == 'train' and plan['registration_sha256'] == reg['registration_sha256']
         and plan['registration_entries_sha256'] == reg['registration_entries_sha256']
         and manifest['mode'] == 'full' and manifest['same_pass_checked'] is True,
         f'{role}: incomplete support-only identity, plan or manifest')
    C.regular(root / 'bank.npz')  # Bank bytes and labels are not opened by this worker.
    return item, tags, {seal_path: item['seal_sha256'], **{root / f: files[f] for f in SCOPE_SUPPORT_FILES if f != 'bank.npz'}}


def routing_for(doc, role, weights, enabled):
    name = role + '__global'
    route = {name: {'global': name}}
    if not enabled:
        return route
    provenance = doc['personalization']['group_provenance']
    need(provenance['kind'] == 'simulated_groups_not_buildings' and provenance['label_use_for_assignment'] is False
         and provenance['salt'] == SALT and tuple(provenance['planned_group_ids']) == GROUPS,
         'optional personalization requires the frozen label-free simulated-group policy')
    data = doc['backbones'][role]
    for arm in ARMS:
        if arm == 'classwise_stats_blend' and 'classwise_personalization' not in data:
            continue
        obj = data['classwise_personalization'] if arm == 'classwise_stats_blend' else data
        policy = obj['candidate_routing']
        need(policy['global'] == policy['unknown_group'] == name and set(policy['groups']) == set(GROUPS),
             'unexpected simulated branch routing')
        keys = {g: policy['groups'][g][arm] for g in GROUPS}
        need(all(k in (name, f'{role}__{arm}__{g}') and k in weights for g, k in keys.items()),
             'simulation uses an unsealed or mismatched readout')
        if any(k != name for k in keys.values()):
            route[role + '__routed_' + arm] = {'global': name, **keys}
    return route


def group_for(scene, ds):
    need(M.DATASETS[ds][2].fullmatch(scene), 'invalid official scene name for simulation')
    parent = scene[:9] if ds == 'sc200' else scene
    value = C.sha((SALT + parent).encode('utf-8'))
    return GROUPS[int(value[:16], 16) % 2]


def model_assets(args, role, item, tags, hop):
    ds, r = args.dataset, args.registration
    key, geom = f'{ds}_k5_r{r}', M.DATASETS[ds][-1]
    assets = {}
    if role == 'hop3d':
        cfg, cfg_sha = Path(hop['config_path']), hop['config_sha256']
        ckpt, ckpt_sha = Path(hop['checkpoint_path']), hop['checkpoint_sha256']
        state = item['model_state_sha256']
        need(tags['teacher_control'] == 'no_extra_dualteacher_anchor' and item['config_sha256'] == cfg_sha,
             'E6 HOP3D support must use the pinned same-protocol configuration')
    elif ds == 'sc200':
        if r == 1:
            cfg, cfg_sha, ckpt, ckpt_sha, state = (args.frozen_stage / 'config_inference.py', C.CONFIG_SHA,
                                                 C.CHECKPOINT, C.CHECKPOINT_SHA, C.STATE_SHA)
        else:
            date, cfg_sha, ckpt_sha, state, _, _ = M.DUAL[r]
            exp = C.CHECKPOINT.parents[2] / f'dualteach_f2_anchor_v2a12_k5_regis{r}_{date}'
            cfg, ckpt = exp / 'config.py', exp / 'model' / f'regis{r}_model_last.pth'
    else:
        ledger = DUAL_PP / 'plans_v1/source_ledger.json'
        ent = bound_json(ledger, DUAL_LEDGER_SHA)['entries'][key]
        cfg, cfg_sha = DUAL_PP / 'source_v1' / f'{key}_config.py', ent['config_sha256']
        ckpt, ckpt_sha = Path(ent['checkpoint_path']), ent['checkpoint_sha256']
        state = item['model_state_sha256']
        need(ent['dual_teacher_strict'] is True and ent['query_inventory_sha256'] == geom
             and item['config_sha256'] == cfg_sha, 'unexpected frozen dual-teacher ScanNet++ config')
        assets[ledger] = DUAL_LEDGER_SHA
    need((ckpt_sha, state) == (item['checkpoint_sha256'], item['model_state_sha256'])
         and tags.get('query_inventory_sha256', geom) == geom, 'E6 support and query encoders do not match')
    return cfg, cfg_sha, ckpt, ckpt_sha, state, assets


def prepare(args):
    doc, vocabulary, weights, assets = load_evidence(args)
    ds, r = args.dataset, args.registration
    key = f'{ds}_k5_r{r}'
    parents = {role: verify_side(doc, role, key) for role in doc['source_evidence']}
    if 'phase1' in parents:
        tags = parents['phase1'][1]
        need(tags['paired_key_sha256'] == doc['pairing']['matched_key_sha256'], 'Phase1 provenance is detached from the E6 pair')
        if args.e6_summary == SUMMARY:
            for role in ROLES:
                parent = parents[role][0]
                need(tags[role + '_seal_sha256'] == parent['seal_sha256']
                     and tags[role + '_bank_sha256'] == parent['bound_files']['bank.npz'], 'r1 trio ancestor differs')
    for _, _, files in parents.values():
        assets.update(files)
    hop = bound_json(M.HOP_LEDGER, M.HOP_LEDGER_SHA)['entries'][key]
    data = C.DATA if ds == 'sc200' else C.DATA.with_name('ScanNetpp')
    support = data / f'{ds}_regis_5_{10*r}.txt'
    registration_sha = doc['registration']['registration_sha256']
    need(hop['query_inventory_sha256'] == M.DATASETS[ds][-1] and hop['support_sha256'] == registration_sha,
         'official geometry or registration list differs from E6 support')
    assets[M.HOP_LEDGER] = M.HOP_LEDGER_SHA
    C.bound_file(support, registration_sha)
    cases = {}
    for role in ROLES:
        item, tags, _ = parents[role]
        cfg, cfg_sha, ckpt, ckpt_sha, state, more = model_assets(args, role, item, tags, hop)
        C.bound_file(cfg, cfg_sha)
        C.regular(ckpt)
        route = routing_for(doc, role, weights, args.personalization)
        family = 'dualteacher' if role == 'dual' else role
        scope = M.Scope(f'{family}_{key}', family, ds, r, cfg, cfg_sha, ckpt, ckpt_sha, state, support,
                        registration_sha, item['seal_sha256'], SimpleNamespace(branches=tuple(route)),
                        {**assets, **more}, hop['query_geometry'], {**hop['source_sha256'], **M.BACKBONE})
        cases[role] = scope, route
    rows, manifest, manifest_sha = M.axis_for(cases['dual'][0], args.frozen_stage)
    return doc, vocabulary, weights, cases, rows, manifest, manifest_sha


class FeatureSum:
    def __init__(self, n):
        self.sum = np.zeros((n, C.D), dtype=np.float32)
        self.visits = np.zeros(n, dtype=np.int32)
        self.fragments = 0

    def add(self, idx, feat):
        n = len(self.visits)
        need(idx.ndim == 1 and 0 < len(idx) <= 102400 and idx.dtype.kind in 'iu'
             and int(idx.min()) >= 0 and int(idx.max()) < n and len(np.unique(idx)) == len(idx)
             and feat.shape == (len(idx), C.D) and feat.dtype == np.float32 and np.isfinite(feat).all(),
             'uncovered, aliased, or nonfinite official fragment')
        self.sum[idx] += feat
        self.visits[idx] += 1
        self.fragments += 1

    def finish(self):
        need(self.fragments > 0 and int(self.visits.min()) > 0, 'official representative coverage is incomplete')
        self.sum /= self.visits[:, None]
        return self.sum


def fragment_features(torch, fio, ex, ds, collate, point_type, row):
    scene, n = row['scene'], row['points']
    reps = row.get('representatives', n)
    with ex._rng(fio.stable_seed(C.SEED, 'val', scene)), torch.no_grad(), torch.autocast(device_type='cuda', enabled=False):
        try:
            prepared = ds.prepare_test_data(ds.scene_to_idx[scene])
            segment = np.asarray(prepared['segment'])
            origin = np.asarray(prepared.get('origin_segment', [fio.IGNORE_INDEX]))
            need(len(ds.raw_coord) == n and segment.shape == (reps,) and np.all(segment == fio.IGNORE_INDEX)
                 and np.all(origin == fio.IGNORE_INDEX), 'non-placeholder or wrong official raw axis')
            if 'representatives' in row:
                need(origin.shape == (n,), 'wrong ScanNet++ original placeholder axis')
                inverse = M.validate_inverse(prepared['inverse'], n, reps)
            else:
                C.check_identity_axis(prepared.get('inverse'), n)
                inverse = None
            fragments = prepared.pop('fragment_list')
            del prepared, segment, origin, ds.raw_coord
            acc = FeatureSum(reps)
            for i, fragment in enumerate(fragments):
                batch = fio.query_model_input(collate([fragment]))
                index = batch['index'].cpu().numpy()
                batch = {k: v.to(ex.device, non_blocking=True) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                point = ex.model.backbone(point_type(batch))
                feature = point.feat if isinstance(point, point_type) else point
                acc.add(index, feature.detach().float().cpu().numpy())
                fragments[i] = None
                del point, feature, batch, fragment, index
                if ex.cfg.get('empty_cache', False):
                    torch.cuda.empty_cache()
            need(acc.fragments == len(fragments), 'missed official fragments')
            info = dict(fragments=acc.fragments, backbone_forwards=acc.fragments, representatives=reps,
                        min_point_visits=int(acc.visits.min()), max_point_visits=int(acc.visits.max()))
            if inverse is not None:
                info['inverse_sha256_le_int64'] = C.sha(inverse)
            return acc.finish(), inverse, info
        finally:
            if hasattr(ds, 'raw_coord'):
                del ds.raw_coord


def pure_labels(raw, weights, chosen, block=C.BLOCK):
    need(raw.ndim == 2 and raw.shape[1] == C.D and raw.dtype == np.float32 and len(raw) > 0,
         'invalid raw FP32 feature axis')
    out = np.empty((len(chosen), len(raw)), dtype=np.uint8)
    index = {name: [i for i, n in enumerate(chosen) if n == name] for name in set(chosen)}
    for start in range(0, len(raw), block):
        span = slice(start, start + block)
        x = np.asarray(raw[span], dtype=np.float64, order='C')
        need(np.isfinite(x).all(), 'nonfinite accumulated feature')
        for name, arms in index.items():
            z = x @ weights[name]
            need(np.isfinite(z).all(), 'nonfinite pure E6 scores')
            out[arms, span] = z.argmax(1)
    return out


def pairing_meta(doc, role, route):
    return dict(encoder_role=role, e6_pairing_key_sha256=doc['pairing']['matched_key_sha256'],
                e6_matched_support_rows=doc['pairing']['matched_rows'], e6_support=str('strict_identical_scene_point_label'),
                e6_support_sources={k: {'seal_sha256': v['seal_sha256'], 'bank_sha256': v['bound_files']['bank.npz'],
                                        'support_config_sha256': v['config_sha256'], 'checkpoint_sha256': v['checkpoint_sha256'],
                                        'model_state_sha256': v['model_state_sha256']} for k, v in doc['source_evidence'].items()},
                personalization='simulated_groups_not_buildings' if len(route) > 1 else 'disabled_or_all_global_fallback',
                branch_routes=route, score_rule=PURE, e6_candidate_npz_sha256=doc['candidate_archive']['sha256'])


def run(args, prepared):
    doc, vocab, weights, cases, rows, manifest, manifest_sha = prepared
    scope, route = cases[args.encoder]
    launch = C.check_launcher()
    need(os.environ.get('HCIS_GPU_INDEX') == {35: '5', 57: '6'}[launch['reservation_id']], 'wrong launcher GPU index')
    audit = M.ReadAudit(scope)
    sys.addaudithook(audit)
    if scope.ds == 'sc200':
        path, digest = C.EXTRACTOR, C.EXTRACTOR_SHA
    elif args.encoder == 'dual':
        path, digest = DUAL_PP / 'bundle_v1/scannetpp_raw/feature_io.py', DUAL_PP_IO_SHA
    else:
        path, digest = M.PP_EXTRACTOR, M.PP_EXTRACTOR_SHA
    assets = {**scope.assets, scope.config: scope.config_sha, scope.checkpoint: scope.checkpoint_sha,
              scope.support: scope.support_sha, manifest: manifest_sha, path: digest,
              **{C.REPO / k: v for k, v in scope.source_hashes.items()}}
    stamps = {p: C.bound_file(p, value) for p, value in assets.items()}
    fio = C.load_bound_module(path, digest, 'hcis_e6_frozen_io')
    fio._find_root = lambda _: C.REPO
    import torch
    need(torch.cuda.device_count() == 1, 'launcher must expose one GPU only')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    ex = fio.FrozenExtractor(scope.config, scope.checkpoint, device='cuda:0', seed=C.SEED)
    need(ex.data_root == scope.data_root and ex.shot == 5 and ex.regis == scope.registration and ex.num_classes == scope.classes,
         'unexpected frozen extractor identity')
    ex._ensure_model()
    from pointcept.datasets.utils import collate_fn
    from pointcept.models.default import Point, RegisTrainSegmentor
    need(type(ex.model) is RegisTrainSegmentor and ex.sha256_model() == scope.state_sha and not ex.model.training
         and all(not p.requires_grad for p in ex.model.parameters()), 'wrong locked backbone or state')
    if vocab is not None:
        need(ex.class_names == vocab['class_names'] and ex.raw_class_ids == vocab['raw_class_ids'], 'wrong native ScanNet++ taxonomy')
    ds = ex._dataset('val')
    need(set(ds.scene_to_idx) == {r['scene'] for r in rows}, 'official validation membership differs')

    def infer(row):
        t0 = time.perf_counter()
        scene = row['scene']
        paths = {scope.data_root / 'val' / scene / (k + '.npy'): v for k, v in row['geometry'].items()}
        audit.current = set(paths)
        try:
            verified = C.verify_geometry(paths)
            raw, inverse, info = fragment_features(torch, fio, ex, ds, collate_fn, Point, row)
            need(all(C.sid(p) == old and audit.opens.get(p, 0) >= 2 for p, old in verified.items()),
                 'verified geometry changed or was not used')
            group = group_for(scene, scope.ds) if len(route) > 1 else None
            chosen = tuple(v.get(group, v['global']) for v in route.values())
            rep = pure_labels(raw, weights, chosen)
            del raw
            pred = M.expand_labels(rep, inverse)
            info.update(simulated_group=group, selected_heads=list(chosen), seconds=time.perf_counter() - t0)
            return pred, info
        finally:
            audit.current.clear()

    def final_meta():
        need(len(audit.opens) == len(rows) * len(C.GEOMETRY) and ex.sha256_model() == scope.state_sha
             and not ex.model.training and all(C.sid(p) == old for p, old in stamps.items()), 'frozen state or input scope changed')
        return dict(pairing_meta(doc, args.encoder, route), e6_summary_sha256=args.e6_summary_sha256,
                    checkpoint_sha256=scope.checkpoint_sha, model_state_sha256=scope.state_sha, config_sha256=scope.config_sha,
                    registration_sha256=scope.support_sha, manifest_sha256=manifest_sha, geometry_inventory_sha256=M.DATASETS[scope.ds][-1],
                    script_sha256=C.file_sha(Path(__file__).resolve()), frozen_matrix_sha256=MATRIX_SHA,
                    class_names=ex.class_names, raw_class_ids=ex.raw_class_ids, geometry_paths_verified=len(audit.opens),
                    feature_aggregation='FP32 official fragment sum divided by visit count', backbone_only=True,
                    inverse_rule='identity' if scope.ds == 'sc200' else 'official inverse on labels only', runtime=launch)

    old_schema = M.SCHEMA
    try:
        M.SCHEMA = SCHEMA
        M.write_set(args.out, scope, rows, infer, final_meta)
    finally:
        M.SCHEMA = old_schema


def main(argv=None):
    need(sys.flags.isolated and sys.dont_write_bytecode, 'invoke with Python -I -B')
    p = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    args_inputs(p)
    p.add_argument('--encoder', choices=ROLES)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument('--check-inputs-only', action='store_true')
    mode.add_argument('--out', type=Path)
    args = p.parse_args(argv)
    if args.out is None:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    else:
        if args.encoder is None:
            p.error('--out requires one --encoder; the pair is scored independently after both seals')
        C.safe_directories(args.stage, args.frozen_stage, args.out)
        C.check_launcher()
    prepared = prepare(args)
    if args.out is not None:
        return run(args, prepared)
    doc, _, _, cases, rows, _, manifest_sha = prepared
    print(json.dumps(dict(status='checked', query_accessed=False, query_labels_read=False, support_bank_arrays_read=False,
                          e6_summary_sha256=args.e6_summary_sha256, manifest_sha256=manifest_sha, scenes=len(rows),
                          points=sum(r['points'] for r in rows), encoders={role: dict(pairing_meta(doc, role, routes),
                          query_config_sha256=scope.config_sha, branches=list(routes))
                          for role, (scope, routes) in cases.items() if args.encoder in (None, role)}), allow_nan=False))


if __name__ == '__main__':
    main()
