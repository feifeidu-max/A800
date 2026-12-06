#!/usr/bin/env python3
"""Exact ScanNet200 Phase1 union support and strictly paired multi-head query."""
import argparse
from collections import defaultdict
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import time
import types
from typing import NamedTuple
import zipfile

import numpy as np


ROOT = Path('/chencen005/users/duqifei')
FROZEN = ROOT / 'hcis_fedfold_full_20261130_run01.k27jyP'
CORE_SHA = '1edf397acec7fc9800be3951dfa31f808fcff41140cbb2c63b11422d50ef87f7'
OLD_R1 = FROZEN / 'phase1_sc200_support_gpu5/result'
OLD_R1_SHA = '0f3a135d6c64201ccac2ab00342fb79174ad01daa546bc68865e46054aa35997'
HOP = ROOT / 'work2_hop3d_readout_20261123_v3'
LEDGER_SHA = '9e2b93fc6cd96e5aa341e75e63f26626697bb442b8df06134623d679774b05d8'
QUERY_SHA = '121bd0f3809bb04d575a56afef6c0d73b0eeb6dabc69e18bd63530b402310771'
D, BASE, CLASSES, SEED = 256, 12, 57, 20261106
COLUMNS = ('scene', 'point_id', 'label', 'room')
SCENE = re.compile(r'scene[0-9]{4}_[0-9]{2}')
HEX = re.compile(r'[0-9a-f]{64}')
MAX_BYTES = 64 * 1024**2


class Pin(NamedTuple):
    seal: str
    keys: str
    registration: str
    entries: str
    rows: int
    scenes: int
    rooms: int


HOPS = {
    1: Pin('45b8f60a43eb8aa39a4041992782bd3929142056a836c75ca6142364c5c9be45',
           'd26d5f099b043328745249f546bad6fb19de3d358a5ec31747adac7ab2d6d39a',
           'b5aee2c665bac6247f84bf2964a461523a92ce99fb73c5577bd309cbfa903945',
           '6edff36ddb06a4a707e7ba79631fc05874b6fb914e2208048eaed61c8c5dbc77', 7142, 238, 194),
    2: Pin('9ab6f05e2eb74112732d3dbd33931caeb1ad69cc72c1c9e19afb554b546c17a3',
           'bbfa010334b7192ee61708ea23c45049af2df58455a7d4de9df43b6919bc8fe3',
           'c85537b9fbfd0fb833d46f4cce4705463ea90b7dc3cd9915026129893f776ced',
           'c958f190364e014736976e4926285490ea44278b86ad62a3971619b95b39bea7', 7183, 237, 194),
    3: Pin('b792972228aad464963a8547e3c5fd40b57ded6f6fee08ab70cdc75dcb1cd249',
           '8d7c9dcaa331be61a683bfb8041b49687c77baea9a020fa92bb71b916406b694',
           '4a0875787e2d9c694faa2990c64847dd3d946f224f62495855c8318e352af15d',
           '885c6484c80a8109f0a5b08f7f07be03b5079d0a46f8547fb4e21a99a4cf4248', 7202, 235, 193),
    4: Pin('7d08e9e2f2a47bb607f6a769ccd08694e73159062594eee1ec09af8ef27ca86b',
           '61b1ee5a69d9fca6c7b42cd2c5c806d6d66e1df1b0da35f504cc496649dbf912',
           'b510b2af255e97a67af1a7c116651c08055be882f65ec618bd072b6b0ac4bd3a',
           '2dd6acb33bbcb15aef8e7cbeaa71e624441852747b55b2ebae8f248befedae6c', 7116, 237, 193),
    5: Pin('855d6ec507ba8fa92a2c8cfe10ba69129a172a977365563d0bf0afdc80e45494',
           '78779ade446049541f7f81a3ccdb6e49a0a47eb152e93443bdc11fdbae6d8fec',
           '67ad47f71c464ca4020a6614cf879f3ce2915fe755e7ced2da0fdd09961a43ed',
           '8997824468afae9aadde9799509a8b5581a1fe682e60c5f93a8a56995a559fc6', 7161, 237, 185),
}
DUALS = {
    2: ('923faa4176cae35d4dd54b3696897873333b0445af26b095f097a367f6151ac5', 7177),
    3: ('674d96014ecd2dd0eef43272827a2bba3b99ff23de97ba0baad33f673f1e9e8d', 7200),
    4: ('f60c9785cc8fb87dcfa9cece5075d7f3cf1b78c54248100c919ff58805e68570', 7109),
    5: ('a496532bcad0ad73c8dff8ec472e4c0eb7eb062f41ae0ccbd7c28f323c6b4bf9', 7155),
}


def need(ok, reason):
    if not ok:
        raise ValueError(reason)


def key(r):
    return f'sc200_k5_r{r}'


def sha(blob):
    return hashlib.sha256(blob).hexdigest()


def canonical_sha(value):
    return sha(json.dumps(value, sort_keys=True, ensure_ascii=True, separators=(',', ':'),
                          allow_nan=False).encode('ascii'))


def bound(path, expected=None):
    need(path.is_absolute() and path.resolve(strict=True) == path and path.is_file(), 'unsafe asset path')
    with path.open('rb') as f:
        raw = f.read(MAX_BYTES + 1)
    need(len(raw) <= MAX_BYTES and (expected is None or (HEX.fullmatch(expected) and sha(raw) == expected)),
         'asset digest/size mismatch: ' + path.name)
    return raw


def sealed(root, seal, name):
    return bound(root / name, seal['files'][name])


def load_core():
    local = Path(__file__).resolve().with_name('phase1_sc200.py')
    path = local if local.is_file() else FROZEN / 'phase1_sc200.py'
    mod = types.ModuleType('_hcis_immutable_sc200_phase1')
    mod.__file__ = str(path)
    exec(compile(bound(path, CORE_SHA), str(path), 'exec'), mod.__dict__)
    return mod


def keys(bank):
    return list(zip(*(bank[k].tolist() for k in COLUMNS[:3])))


def arrays(blob, columns):
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        members = archive.infolist()
        need(len(members) == len(set(z.filename for z in members)) and
             sum(z.file_size for z in members) <= MAX_BYTES, 'invalid sealed archive')
    with np.load(io.BytesIO(blob), allow_pickle=False, max_header_size=4096) as z:
        return {k: z[k] for k in columns}


def validated_keys(b, n):
    s, p, y, rooms = (b[k] for k in COLUMNS)
    need(all(x.shape == (n,) for x in (s, p, y, rooms)) and s.dtype.kind == rooms.dtype.kind == 'U' and
         p.dtype.kind in 'iu' and y.dtype.kind in 'iu' and np.all(p >= 0) and
         np.array_equal(np.unique(y), np.arange(CLASSES)) and
         all(SCENE.fullmatch(x) and r == x[:9] for x, r in zip(s, rooms)), 'bad authorized support columns')
    pairs = keys(b)
    need(len({(s, p) for s, p, _ in pairs}) == n, 'ambiguous raw point in a support bank')
    return pairs


def header(seal, r):
    a = seal['inputs']
    need((seal['schema_version'], seal['status'], seal['stage'], seal['key'], seal['seed']) ==
         (1, 'complete', 'support', key(r), SEED) and
         (a['dataset'], a['key'], a['shot'], a['regis'], a['support_sha256']) ==
         ('sc200', key(r), 5, r, HOPS[r].registration), 'wrong registered support seal')


def reference(core, r):
    p = HOPS[r]
    d = HOP / 'runs' / f'{key(r)}_support_s{SEED}_a1'
    seal = json.loads(bound(d / 'seal.json', p.seal))
    header(seal, r)
    need(seal['inputs']['query_inventory_sha256'] == QUERY_SHA, 'HOP geometry manifest changed')
    plan = json.loads(sealed(d, seal, 'plan.json'))
    m = json.loads(sealed(d, seal, 'support_manifest.json'))
    need((plan['split'], plan['shot'], plan['regis'], plan['seed'], plan['num_base'], plan['num_classes'],
          plan['registration_sha256'], plan['registration_entries_sha256']) ==
         ('train', 5, r, SEED, BASE, CLASSES, p.registration, p.entries) and
         m['mode'] == 'full' and m['same_pass_checked'] is True and
         m['plan_sha256'] == plan['plan_sha256'] == canonical_sha(
             {k: v for k, v in plan.items() if k != 'plan_sha256'}), 'bad HOP training support plan')
    b = arrays(sealed(d, seal, 'bank.npz'), (*COLUMNS, 'coord'))
    order = validated_keys(b, p.rows)
    need(canonical_sha(sorted(order)) == p.keys and b['coord'].shape == (p.rows, 3) and
         b['coord'].dtype == np.float32 and np.isfinite(b['coord']).all() and
         len(np.unique(b['room'])) == p.rooms, 'HOP selected rows not the exact known whitelist')
    ix = sorted(range(len(order)), key=order.__getitem__)
    b = {k: v[ix] for k, v in b.items()}
    sites = {row['scene']: row for row in m['scenes']}
    need(len(sites) == len(m['scenes']) == len(plan['scenes']) == p.scenes and
         set(sites) == set(plan['scenes']) == set(plan['allowed_by_scene']) == set(b['scene']), 'bad support scene inventory')
    for scene, row in sites.items():
        c = row['checks']
        need(row['room'] == plan['scene_parents'][scene] == scene[:9] and row['same_pass_checked'] is True and
             row['allowed_classes'] == plan['allowed_by_scene'][scene] and row['raw_points'] == c['raw_points'] > 0 and
             c['query_gt_loaded'] is False and c['point_id_is_raw_row'] is True and c['same_forward'] is True and
             c['dataset'] == 'ScanNet200' and c['class_order'] == 'base_first' and c['original_mapping'] == 'identity' and
             c['scene_seed'] == core.stable_seed('train', scene), 'invalid official HOP raw-row provenance')
    need(all(i < sites[s]['raw_points'] and y in sites[s]['allowed_classes'] for s, i, y in order),
         'row outside the HOP scene and class whitelist')
    return b, sites, dict(hop_seal_sha256=p.seal, hop_bank_sha256=seal['files']['bank.npz'],
                          hop_plan_sha256=seal['files']['plan.json'], selected_key_sha256=p.keys)


def under_root(path):
    need(path.is_absolute() and ROOT in path.parents and path.resolve(strict=True) == path,
         'input must be on the authorized work disk')
    return path


def dual_reference(core, r, path=None):
    if r == 1:
        need(path is None, 'r1 uses the established paired anchor support')
        b, _, _ = core.load_reference(core.DUAL, core.DUAL_SEAL)
        return b, core.DUAL_SEAL
    need(path is not None, f'r{r} requires its pinned dual-teacher support archive (--dual-dir {r}=ABS_PATH)')
    d = under_root(path)
    digest, n = DUALS[r]
    seal = json.loads(bound(d / 'support_seal.json', digest))
    ident = json.loads(sealed(d, seal, 'input_identity.json'))
    m = json.loads(sealed(d, seal, 'manifest.json'))
    need((seal['status'], seal['stage'], seal['query_labels_read'], seal['same_pass']) == ('sealed', 'full', False, True)
         and (ident['regis'], ident['shot'], ident['seed'], ident['support_labels_authorized'],
              ident['query_labels_read'], ident['source_model_update_count']) == (r, 5, SEED, True, False, 0)
         and ident['inputs'] == seal['inputs'] and seal['inputs']['registration'] == HOPS[r].registration
         and (m['status'], m['stage'], m['dataset'], m['regis'], m['shot'], m['seed'], m['num_base'],
              m['num_classes'], m['control_nodes'], m['query_gt_used']) ==
             ('completed', 'full', 'ScanNet200', r, 5, SEED, BASE, CLASSES, n, False)
         and m['same_pass'] and m['full_class_room_check_passed'] and not m['support_validation_physical_room_overlap']
         and not m['train_validation_physical_room_overlap'] and m['registration_sha256'] == HOPS[r].registration and
         m['source_model_state_sha256'] == ident['model_state_sha256'], 'legacy dual support lineage mismatch')
    b = arrays(sealed(d, seal, 'control_memory.npz'), ('scene', 'point_id', 'coord', 'label'))
    source = arrays(sealed(d, seal, 'source_support.npz'), ('scene', 'point_id', 'coord', 'row_index'))
    need(all(core.same_bytes(b[k], source[k]) for k in ('scene', 'point_id', 'coord')) and
         np.array_equal(source['row_index'], np.arange(n)), 'dual label rows are not aligned to the frozen source')
    b['room'] = np.array([s[:9] for s in b['scene']])
    k = validated_keys(b, n)
    sites = {row['scene']: row for row in m['scene_records']}
    need(len(sites) == len(m['scene_records']) and set(sites) == set(m['allowed_labels_by_scene']), 'bad dual scene whitelist')
    need(all(s in sites and sites[s]['physical_room'] == s[:9] and i < sites[s]['checks']['raw_points'] and
             sites[s]['checks']['point_id_is_raw_row'] is True and sites[s]['checks']['class_order'] == 'base_first' and
             sites[s]['checks']['query_gt_loaded'] is False and y in m['allowed_labels_by_scene'][s]
             for s, i, y in k), 'legacy dual row outside the authorized training mask')
    return b, digest


def strict_pair(left, dual):
    a, b = ({k: i for i, k in enumerate(keys(bank))} for bank in (left, dual))
    common = sorted(a.keys() & b.keys())
    ia, ib = (np.asarray([x[k] for k in common], dtype=np.int64) for x in (a, b))
    need(np.array_equal(left['room'][ia], dual['room'][ib]), 'matched points disagree on physical room')
    if 'coord' in left and 'coord' in dual:
        need(np.array_equal(left['coord'][ia], dual['coord'][ib]), 'matched points disagree on original coordinates')
    pa, pb = ({(s, p): c for s, p, c in d} for d in (a, b))
    return ia, dict(hop_phase1_rows=len(a), dual_rows=len(b), matched_rows=len(common),
                    hop_phase1_only=len(a) - len(common), dual_only=len(b) - len(common),
                    matched_classes=len({k[2] for k in common}), matched_key_sha256=canonical_sha(common),
                    same_raw_id_label_disagreements=sum(pa[k] != pb[k] for k in pa.keys() & pb.keys()),
                    identical_selected_key_sets=a.keys() == b.keys())


def scene_jobs(refs):
    jobs = defaultdict(dict)
    for r, (b, sites, _) in refs.items():
        for s in sites:
            jobs[s][r] = np.flatnonzero(b['scene'] == s)
    return dict(sorted(jobs.items()))


def prepare_scene(core, refs, scene, members):
    n = refs[next(iter(members))][1][scene]['raw_points']
    xyz = core.geometry('train', scene, n)
    seen = {}
    for r, loc in members.items():
        b, sites, _ = refs[r]
        p, y = b['point_id'][loc], b['label'][loc]
        need(sites[scene]['raw_points'] == n and core.same_bytes(xyz['coord'][p], b['coord'][loc]),
             'raw training coordinates differ from the sealed authorization')
        need(all(seen.setdefault(i, c) == c for i, c in zip(p.tolist(), y.tolist())),
             'registrations disagree on the label of one raw row')
    return xyz, np.array(sorted(seen), dtype=np.int64)


def support_tags(core, r):
    return dict(dataset='sc200', key=key(r), shot=5, regis=r, support_sha256=HOPS[r].registration,
                checkpoint_sha256=core.CHECKPOINT_SHA, config_sha256=core.CONFIG_SHA, source_sha256=core.SOURCE_SHA,
                teacher_control='frozen_exact_phase1_backbone_only', extractor_worker_sha256=CORE_SHA)


def complete(core, out, r, stage, tags, files, extra):
    seal = dict(schema_version=1, status='complete', stage=stage, key=key(r), seed=SEED,
                inputs=tags, files={n: core.file_sha(out / n) for n in files}, extra=extra)
    core.save_json(out, 'seal.json', seal)
    return core.file_sha(out / 'seal.json')


def write_support(core, out, r, bank, rows, extra, runtime):
    pin = HOPS[r]
    plan = dict(version=1, split='train', shot=5, regis=r, seed=SEED, num_base=BASE, num_classes=CLASSES,
                scenes=sorted(rows), allowed_by_scene={s: rows[s]['allowed_classes'] for s in rows},
                scene_parents={s: rows[s]['room'] for s in rows}, registration_sha256=pin.registration,
                registration_entries_sha256=pin.entries, hop_plan_sha256=extra['hop_plan_sha256'])
    plan['plan_sha256'] = canonical_sha(plan)
    tags = dict(**support_tags(core, r), **extra)
    docs = dict(plan=plan, support_manifest=dict(mode='full', same_pass_checked=True, plan_sha256=plan['plan_sha256'],
                scenes=[dict(scene=s, **rows[s]) for s in plan['scenes']]), runtime=runtime,
                identity=dict(inputs=tags, model_state_sha256=core.BACKBONE_SHA, seed=SEED))
    out.mkdir(mode=0o700)
    for n, doc in docs.items():
        core.save_json(out, n + '.json', doc)
    core.save_npz(out, 'bank.npz', bank)
    saved = arrays(bound(out / 'bank.npz'), (*COLUMNS, 'feat'))
    need(all(core.same_bytes(saved[k], bank[k]) for k in bank), 'support bank roundtrip changed')
    return complete(core, out, r, 'support', tags, ['bank.npz', *(k + '.json' for k in docs)],
                    dict(model_state_sha256=core.BACKBONE_SHA, hop_selected_rows=pin.rows,
                         support_scope='HOP3D selected rows; no cross-teacher count equality asserted',
                         source_head_used=False, train_segment_loaded=False, query_gt_loaded=False))


def extract_support(core, out, ex, refs, jobs, runtime):
    banks = {r: dict({k: b[k] for k in COLUMNS}, feat=np.empty((len(b['label']), D), dtype=np.float32))
             for r, (b, _, _) in refs.items()}
    rows = {r: {} for r in refs}
    fragments = selected_total = raw_total = 0
    for i, (scene, member) in enumerate(jobs.items(), 1):
        xyz, selected = prepare_scene(core, refs, scene, member)
        raw_total += len(xyz['coord'])
        xx, checks = ex.scene(xyz, core.stable_seed('train', scene), selected)
        fragments += checks['fragments']
        selected_total += len(selected)
        for r, loc in member.items():
            b, ref = banks[r], refs[r][1][scene]
            ix = np.searchsorted(selected, b['point_id'][loc])
            b['feat'][loc] = xx[ix]
            rows[r][scene] = dict(room=ref['room'], raw_points=ref['raw_points'], allowed_classes=ref['allowed_classes'],
                                  same_pass_checked=True, selected_points=len(loc),
                                  checks=dict(**checks, point_id_is_raw_row=True, same_forward=True,
                                              raw_coordinate_pair_checked=True, class_order='base_first',
                                              query_gt_loaded=False, train_segment_loaded=False, dataset='ScanNet200',
                                              feature_dim=D, support_train_exposure='phase1_base_training_not_disjoint'))
        if i % 25 == 0 or i == len(jobs):
            print(f'SUPPORT {i}/{len(jobs)} union scenes', flush=True)
    need(core.backbone_sha(ex.torch, ex.model) == core.BACKBONE_SHA, 'frozen backbone changed')
    summary = dict(status='complete', phase='support', scene_passes=len(jobs), feature_fragments=fragments,
                   unique_selected_original_rows=selected_total, total_geometry_original_rows=raw_total, seals={})
    for r, (_, _, provenance) in refs.items():
        summary['seals'][key(r)] = write_support(core, out / key(r), r, banks[r], rows[r], provenance, runtime)
    return summary


def phase1_support(core, base, r):
    child = base / key(r) if base is not None else None
    if r == 1 and (child is None or not os.path.lexists(child)):
        b, digest, seal = core.load_phase1_support(OLD_R1)
        need(digest == core.BACKBONE_SHA and seal == OLD_R1_SHA, 'old r1 seal changed')
        return b, seal
    need(child is not None, f'r{r} Phase1 support directory required')
    child = under_root(child)
    raw = bound(child / 'seal.json')
    seal = json.loads(raw)
    header(seal, r)
    tags = seal['inputs']
    ident = json.loads(sealed(child, seal, 'identity.json'))
    need(all(tags[k] == v for k, v in support_tags(core, r).items()) and tags['hop_seal_sha256'] == HOPS[r].seal and
         tags['selected_key_sha256'] == HOPS[r].keys and seal['extra']['source_head_used'] is False and
         ident == dict(inputs=tags, seed=SEED, model_state_sha256=core.BACKBONE_SHA) and
         seal['extra']['model_state_sha256'] == core.BACKBONE_SHA, 'wrong Phase1 union support lineage')
    b = arrays(sealed(child, seal, 'bank.npz'), (*COLUMNS, 'feat'))
    pin = HOPS[r]
    k = validated_keys(b, pin.rows)
    need(k == sorted(k) and canonical_sha(k) == pin.keys and b['feat'].shape == (pin.rows, D) and
         b['feat'].dtype == np.float32 and np.isfinite(b['feat']).all(), 'wrong Phase1 support rows or features')
    return b, sha(raw)


def query_inventory(core, regs):
    rows = core.query_rows(core.QUERY_MANIFEST, [])
    ledger = json.loads(bound(HOP / 'plans_v1/source_ledger.json', LEDGER_SHA))
    need(ledger['query_gt_read'] is False, 'invalid geometry-only ledger')
    expected = {s: {k: {f: v[f] for f in ('bytes', 'sha256')} for k, v in row['geometry'].items()}
                for s, row in rows.items()}
    for r in regs:
        e = ledger['entries'][key(r)]
        need(e['support_sha256'] == HOPS[r].registration and e['query_inventory_sha256'] == QUERY_SHA and
             len(e['query_scenes']) == len(rows) and set(e['query_scenes']) == set(rows) and
             e['query_geometry'] == expected and canonical_sha(expected) == QUERY_SHA,
             'registrations do not share the validated query geometry')
    return rows


def prepare_heads(core, base, regs, dual_paths):
    weights, lineage = {}, {}
    for r in regs:
        dual, dual_sha = dual_reference(core, r, dual_paths.get(r))
        p1, p1_sha = phase1_support(core, base, r)
        ix, match = strict_pair(p1, dual)
        need(match['matched_classes'] == CLASSES, f'r{r} strict support intersection does not cover every class')
        w, fit = core.fit_raw_sgca({k: p1[k][ix] for k in ('feat', 'label', 'room')})
        weights[r] = w
        lineage[r] = dict(strict_pairing=match, raw_sgca=fit, phase1_support_seal_sha256=p1_sha,
                          hop3d_support_seal_sha256=HOPS[r].seal, dual_support_seal_sha256=dual_sha)
    return weights, lineage


def shared_labels(features, weights, block=8192):
    out = {r: np.empty(len(features), dtype=np.uint8) for r in weights}
    for i in range(0, len(features), block):
        part = slice(i, i + block)
        x = features[part].astype(np.float64)
        for r, w in weights.items():
            score = x @ w
            need(np.isfinite(score).all(), 'invalid raw SGCA score')
            out[r][part] = score.argmax(axis=1)
    return out


def infer_query(core, out, ex, inv, weights, lineage, runtime):
    dirs, files = {}, {r: [] for r in weights}
    for r in weights:
        dirs[r] = out / key(r) / 'predictions'
        dirs[r].mkdir(mode=0o700, parents=True)
    records = []
    fragments = 0
    for i, (s, row) in enumerate(inv.items(), 1):
        seed = core.stable_seed('val', s)
        raw, checks = ex.scene(core.geometry('val', s, row['points'], row['geometry']), seed)
        pred = shared_labels(raw, weights)
        for r, values in pred.items():
            path = dirs[r] / (s + '.npy')
            with path.open('xb') as f:
                np.save(f, values, allow_pickle=False)
            files[r].append('predictions/' + path.name)
        records.append(dict(scene=s, points=len(raw), scene_seed=seed, **checks))
        fragments += checks['fragments']
        if i % 25 == 0 or i == len(inv):
            print(f'QUERY {i}/{len(inv)} shared scenes', flush=True)
        del raw, pred
    need(core.backbone_sha(ex.torch, ex.model) == core.BACKBONE_SHA, 'frozen backbone changed')
    result = dict(status='complete', phase='query', scene_passes=len(inv), feature_fragments=fragments,
                  head_count=len(weights), seals={})
    for r, w in weights.items():
        dst = dirs[r].parent
        core.save_npz(dst, 'raw_sgca.npz', {'W': w})
        core.save_json(dst, 'runtime.json', runtime)
        tags = dict(**support_tags(core, r), query_manifest_sha256=core.QUERY_MANIFEST_SHA,
                    query_inventory_sha256=QUERY_SHA, **lineage[r])
        extra = dict(model_state_sha256=core.BACKBONE_SHA, source_head_used=False, query_gt_loaded=False,
                     train_segment_loaded=False, full_query_inventory=True, class_order='base_first',
                     label_dtype='uint8', scenes=records, shared_backbone_head_count=len(weights),
                     strict_pairing=lineage[r]['strict_pairing'])
        result['seals'][key(r)] = complete(core, dst, r, 'query', tags, ['raw_sgca.npz', 'runtime.json', *files[r]], extra)
    return result


def validate_launch(core, out):
    entry = Path(__file__).resolve(strict=True)
    stage = entry.parent
    need(out is not None and out.is_absolute() and out.resolve() == out and not os.path.lexists(out) and
         stage.parent == ROOT and stage.name.startswith('hcis_fedfold_full_') and
         out.name == 'result' and out.parent.parent == stage and
         all(p.stat().st_uid == os.getuid() and p.stat().st_mode & 0o077 == 0 for p in (stage, out.parent)),
         'launch_pool must supply a fresh private output under the work disk')
    stamp = json.loads(bound(out.parent / 'launch_identity.json'))
    worker = core.file_sha(entry)
    rid = os.environ.get('HCIS_GPU_RESERVATION_ID')
    need(rid in core.GPUS and stamp['worker_sha256'] == worker and
         (str(stamp['book']['id']), str(stamp['book']['gpu']), stamp['book']['uuid']) == (rid, *core.GPUS[rid]),
         'worker is not bound to the approved launcher receipt')
    return worker


def geometry_only(core, split, scenes):
    core.geometry_audit(split, scenes)

    def audit(event, args):
        if event == 'open' and isinstance(args[0], (str, bytes)):
            prohibited = {'segment.npy', 'segment100.npy', 'segment200.npy', 'instance.npy', 'semantic.npy',
                          'labels.npy', 'label.npy', 'label_ids.npy'}
            need(os.path.basename(os.fsdecode(args[0])) not in prohibited, 'dataset label access is prohibited')

    sys.addaudithook(audit)


def selftest(core):
    scenes = np.array(['scene0001_00'] * 3)
    rooms = np.array(['scene0001'] * 3)
    a = dict(scene=scenes, room=rooms, point_id=np.array([4, 1, 9]), label=np.array([2, 1, 0]))
    b = dict(scene=scenes, room=rooms, point_id=np.array([1, 2, 4]), label=np.array([1, 0, 1]))
    idx, p = strict_pair(a, b)
    need(idx.tolist() == [1] and p['matched_rows'] == p['same_raw_id_label_disagreements'] == 1 and
         p['hop_phase1_only'] == p['dual_only'] == 2 and not p['identical_selected_key_sets'],
         'must match label and physical point without superset inference')
    xyz = np.eye(3, D, dtype=np.float32)
    w = {r: np.roll(np.eye(D, CLASSES), r, axis=1) for r in HOPS}
    got = shared_labels(xyz, w, block=2)
    need(all(np.array_equal(got[r], core.raw_labels(xyz, w[r], batch_size=2)) for r in w),
         'shared prediction changes independent SGCA outputs')
    sites = {scenes[0]: {'raw_points': 10}}
    refs = {1: (a, sites, {}), 2: (b, sites, {})}
    jobs = scene_jobs(refs)
    need(len(jobs) == 1 and len(jobs[scenes[0]]) == 2, 'shared scene would be forwarded more than once')
    print('SC200 union, strict triple intersection and multi-head SGCA selftest: passed')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--phase', required=True, choices=('support', 'query', 'verify', 'match', 'selftest'))
    ap.add_argument('--regis', default='all', help='all or comma-separated subset of 1,2,3,4,5')
    ap.add_argument('--out', type=Path, help='fresh result supplied by launch_pool.py')
    ap.add_argument('--support', type=Path, help='Phase1 union support result containing sc200_k5_r* subdirectories')
    ap.add_argument('--dual-dir', action='append', default=[], metavar='REGIS=ABS_PATH',
                    help='pinned legacy dual-teacher support archive for r2-r5 (repeatable)')
    ap.add_argument('--check-geometry', action='store_true', help='verify also opens the authorized train geometry')
    a = ap.parse_args()
    need(sys.flags.isolated and sys.flags.dont_write_bytecode, 'requires python -I -B')
    need(a.regis == 'all' or re.fullmatch('[1-5](,[1-5])*', a.regis), 'invalid registration subset')
    regs = tuple(HOPS) if a.regis == 'all' else tuple(sorted(map(int, a.regis.split(','))))
    need(len(regs) == len(set(regs)), 'repeated registration')
    dual = {}
    for v in a.dual_dir:
        r, div, p = v.partition('=')
        need(div and r in ('2', '3', '4', '5') and int(r) in regs and int(r) not in dual and p,
             'unexpected or repeated dual support argument')
        dual[int(r)] = Path(p)
    need(not a.check_geometry or a.phase == 'verify', '--check-geometry is for CPU preflight only')
    need(not dual or a.phase in ('match', 'query'), '--dual-dir is only used for strict pairing')
    need(a.support is None or a.phase == 'query', '--support is only used to fit query heads')
    core = load_core()
    if a.phase == 'selftest':
        need(a.out is None, 'selftest does not write files')
        selftest(core)
        return
    if a.phase in ('support', 'verify', 'match'):
        refs = {r: reference(core, r) for r in regs}
        jobs = scene_jobs(refs)
    if a.phase == 'match':
        need(a.out is None, 'match exports only aggregate counts to stdout')
        report = {}
        for r in regs:
            if r > 1 and r not in dual:
                report[key(r)] = dict(status='dual_archive_not_supplied', hop_rows=HOPS[r].rows, dual_rows=DUALS[r][1])
                continue
            b, _ = dual_reference(core, r, dual.get(r))
            _, report[key(r)] = strict_pair(refs[r][0], b)
        print(json.dumps(report, sort_keys=True), flush=True)
        return
    cfg, test = core.checked_recipe()
    if a.phase == 'verify':
        need(a.out is None and core.file_sha(core.CHECKPOINT) == core.CHECKPOINT_SHA, 'CPU preflight or checkpoint mismatch')
        inv = query_inventory(core, regs)
        total = None
        if a.check_geometry:
            geometry_only(core, 'train', jobs)
            total = sum(len(prepare_scene(core, refs, s, member)[1]) for s, member in jobs.items())
        print(json.dumps(dict(status='verified', union_scenes=len(jobs), coordinate_rows_reverified=total,
                              query_inventory_metadata_scenes=len(inv), checkpoint_sha256=core.CHECKPOINT_SHA,
                              registrations={key(r): HOPS[r].rows for r in regs})), flush=True)
        return
    worker = validate_launch(core, a.out)
    if a.phase == 'query':
        need(all(r == 1 or r in dual for r in regs), 'strict query requires every selected dual archive before GPU setup')
        weights, lineage = prepare_heads(core, a.support, regs, dual)
        inv = query_inventory(core, regs)
        geometry_only(core, 'val', inv)
    else:
        geometry_only(core, 'train', jobs)
    torch, runtime = core.gpu_guard()
    backbone = core.load_backbone(torch, cfg)
    need(core.backbone_sha(torch, backbone) == core.BACKBONE_SHA, 'wrong frozen Phase1 model')
    runtime.update(worker_sha256=worker, exact_extractor_sha256=CORE_SHA, source_classes=BASE,
                   target_classes=CLASSES, source_head_used=False, query_gt_loaded=False,
                   train_segment_loaded=False, feature_union=True)
    ex = core.Extractor(torch, backbone, test)
    a.out.mkdir(mode=0o700)
    if a.phase == 'support':
        result = extract_support(core, a.out, ex, refs, jobs, runtime)
    else:
        result = infer_query(core, a.out, ex, inv, weights, lineage, runtime)
    core.save_json(a.out, 'summary.json', result)
    print(json.dumps(result, sort_keys=True), flush=True)


if __name__ == '__main__':
    main()
