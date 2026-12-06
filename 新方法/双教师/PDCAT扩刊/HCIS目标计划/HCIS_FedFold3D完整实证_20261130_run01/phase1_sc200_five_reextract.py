#!/usr/bin/env python3
"""Shared exact Phase1 query, paired with same-server E6 re-extraction support."""
import argparse
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import re
import sys
import types
import zipfile

import numpy as np


ROOT = Path('/chencen005/users/duqifei')
FROZEN = ROOT / 'hcis_fedfold_full_20261130_run01.k27jyP'
PRODUCER_STAGE = ROOT / 'hcis_fedfold_full_e6_sc200_gemini.t5pNi17o'
UNION_SHA = '21583db58f43969c225b1a4b25f7c8570f846a8f65db7b518319be016eb8f74d'
PRODUCER_SHA = 'e08db94d1cf934e692be19717e7e6a37975b6f0891e7329111ecc0e1ca75a243'
MEMBERS = {'bank.npz', 'identity.json', 'plan.json', 'support_manifest.json', 'runtime.json'}
COORD_POLICY = 'HOP-pinned rows rechecked against raw train coord.npy; dual bank omits coordinates'


def load_fixed(filename, fallback, digest):
    path = Path(__file__).resolve().with_name(filename)
    if not path.is_file():
        path = fallback / filename
    if path.resolve(strict=True) != path:
        raise ValueError('immutable helper path redirected: ' + filename)
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ValueError('immutable helper digest changed: ' + filename)
    mod = types.ModuleType('_hcis_reextract_' + path.stem)
    mod.__file__ = str(path)
    exec(compile(raw, str(path), 'exec'), mod.__dict__)
    return mod


def private_result(five, path):
    path = five.under_root(path)
    job, stage = path.parent, path.parent.parent
    five.need(path.name == 'result' and stage.parent == ROOT and stage.name.startswith('hcis_fedfold_full_') and
              all(d.is_dir() and d.stat().st_uid == os.getuid() and d.stat().st_mode & 0o077 == 0
                  for d in (path, job, stage)), 'dual support must be a completed private launch_pool result')
    return job


def verify_origin(core, five, prod, r, seal, runtime, launch):
    five.header(seal, r)
    pin, state = five.HOPS[r], prod.MODEL_PINS[r]
    ex = seal['extra']
    five.need(set(seal['files']) == MEMBERS and ex['model_state_sha256'] == state and
              ex['paired_key_sha256'] == pin.keys and ex['rows'] == pin.rows and
              ex['support_scope'] == runtime['support_scope'] == prod.SCOPE and
              type(ex['model_state_update_count']) is int and ex['model_state_update_count'] == 0 and
              all(ex[k] is False for k in ('source_head_used', 'train_segment_loaded', 'query_gt_loaded',
                                            'query_data_read')), 'not a frozen E6 re-extraction support result')
    gpu, rid, uuid = runtime['gpu'], runtime['reservation_id'], runtime['uuid']
    five.need(str(rid) in core.GPUS and (str(gpu), uuid) == core.GPUS[str(rid)] and
              (launch['book']['id'], launch['book']['gpu'], launch['book']['uuid']) == (rid, gpu, uuid) and
              runtime['worker_sha256'] == launch['worker_sha256'] == PRODUCER_SHA and
              runtime['launch_pool_sha256'] == prod.GUARD_SHA and runtime['scene_passes'] == pin.scenes and
              type(runtime['fragments']) is int and runtime['fragments'] >= pin.scenes and
              runtime['amp'] is False and runtime['tf32'] is False, 'dual producer or launch receipt mismatch')


def verify_inventory(core, five, prod, r, ref, asset, seal, identity, plan, manifest):
    _, sites, ancestry = ref
    pin = five.HOPS[r]
    expected = dict(dataset='sc200', key=five.key(r), regis=r, shot=5, support_sha256=pin.registration,
                    config_sha256=asset['config_sha256'], checkpoint_sha256=asset['checkpoint_sha256'],
                    source_sha256=asset['source'], ledger_sha256=prod.LEDGER_SHA, teacher_control='frozen_dualteacher_backbone_only',
                    support_policy='e6_fixed_hop3d_whitelist_not_legacy_sampling', **ancestry)
    five.need(seal['inputs'] == expected and asset['model_state_sha256'] == prod.MODEL_PINS[r] and
              identity == dict(inputs=expected, seed=core.SEED, model_state_sha256=prod.MODEL_PINS[r]),
              'dual checkpoint, frozen state, HOP plan or support role differs')
    proper = dict(version=1, split='train', shot=5, regis=r, seed=core.SEED, num_base=core.BASE,
                  num_classes=core.CLASSES, scenes=sorted(sites),
                  allowed_by_scene={s: rec['allowed_classes'] for s, rec in sites.items()},
                  scene_parents={s: rec['room'] for s, rec in sites.items()}, registration_sha256=pin.registration,
                  registration_entries_sha256=pin.entries, hop_plan_sha256=ancestry['hop_plan_sha256'])
    proper['plan_sha256'] = five.canonical_sha(proper)
    five.need(plan == proper and manifest['plan_sha256'] == plan['plan_sha256'] and
              manifest['mode'] == 'full' and manifest['same_pass_checked'] is True and
              [row['scene'] for row in manifest['scenes']] == plan['scenes'], 'wrong train whitelist in dual support')
    counts = Counter(ref[0]['scene'].tolist())
    for row in manifest['scenes']:
        s, c = row['scene'], row['checks']
        old = sites[s]
        five.need(all(row[k] == old[k] for k in ('room', 'raw_points', 'allowed_classes')) and
                  row['same_pass_checked'] is True and row['selected_points'] == counts[s] and
                  (c['dataset'], c['class_order'], c['feature_dim']) == ('ScanNet200', 'base_first', core.D) and
                  all(c[k] is True for k in ('point_id_is_raw_row', 'same_forward', 'official_test_recipe',
                                             'raw_coordinate_pair_checked', 'support_train_exposure')) and
                  all(c[k] is False for k in ('query_gt_loaded', 'train_segment_loaded', 'support_loo_is_encoder_unseen')) and
                  type(c['fragments']) is int and c['fragments'] > 0, 'missing exact raw-row or geometry-only evidence')
        prod.verify_coverage(c, old)


def dual_bank(core, five, prod, r, result, digest, ref, asset):
    job = private_result(five, result)
    five.need(isinstance(digest, str) and five.HEX.fullmatch(digest), 'expected producer seal SHA-256')
    seal = json.loads(five.bound(result / 'seal.json', digest))
    runtime = json.loads(five.sealed(result, seal, 'runtime.json'))
    launch = json.loads(five.bound(job / 'launch_identity.json'))
    verify_origin(core, five, prod, r, seal, runtime, launch)
    identity, plan, manifest = (json.loads(five.sealed(result, seal, name)) for name in
                                ('identity.json', 'plan.json', 'support_manifest.json'))
    verify_inventory(core, five, prod, r, ref, asset, seal, identity, plan, manifest)
    five.need(sum(x['checks']['fragments'] for x in manifest['scenes']) == runtime['fragments'],
              'dual fragment receipt does not cover its declared scenes')
    raw = five.sealed(result, seal, 'bank.npz')
    with zipfile.ZipFile(io.BytesIO(raw)) as archive:
        fields = (*core.COLUMNS, 'feat')
        five.need(len(archive.infolist()) == len(fields) and set(archive.namelist()) == {k + '.npy' for k in fields},
                  'unexpected arrays in dual support archive')
    bank = five.arrays(raw, core.COLUMNS)
    pin = five.HOPS[r]
    pairs = five.validated_keys(bank, pin.rows)
    five.need(pairs == five.keys(ref[0]) and five.canonical_sha(pairs) == pin.keys and
              all(core.same_bytes(bank[k], ref[0][k]) for k in core.COLUMNS),
              'dual re-extraction is not byte-aligned with the HOP train rows')
    return bank


def verify_coordinates(core, five, refs):
    jobs = five.scene_jobs(refs)
    seen = {r: 0 for r in refs}
    distinct = 0
    for s, requests in jobs.items():
        path = core.regular(core.DATA / 'train' / s / 'coord.npy')
        with path.open('rb') as f:
            xyz = np.load(f, allow_pickle=False, max_header_size=4096)
        raw_ids = set()
        for r, loc in requests.items():
            ref, sites, _ = refs[r]
            p = ref['point_id'][loc]
            five.need(xyz.dtype == np.float32 and xyz.shape == (sites[s]['raw_points'], 3) and
                      core.same_bytes(xyz[p], ref['coord'][loc]), 'original coordinate bytes differ from HOP support')
            raw_ids.update(p.tolist())
            seen[r] += len(loc)
        distinct += len(raw_ids)
    five.need(all(n == five.HOPS[r].rows for r, n in seen.items()), 'incomplete coordinate audit')
    return seen, dict(coordinate_scenes=len(jobs), unique_coordinate_rows=distinct, coordinate_policy=COORD_POLICY)


def paired_heads(core, five, prod, regs, refs, assets, dirs, seals, base, checked_pts, fit):
    weights, evidence = {}, {}
    for r in regs:
        ref = refs[r]
        if r == 1:
            bank, seal = five.dual_reference(core, r)
            five.need(core.same_bytes(bank['coord'], ref[0]['coord']), 'old r1 dual coordinates differ from HOP3D')
            producer_sha = None
        else:
            bank = dual_bank(core, five, prod, r, dirs[r], seals[r], ref, assets[r])
            seal, producer_sha = seals[r], PRODUCER_SHA
        left, phase_seal = five.phase1_support(core, base, r) if fit else (ref[0], None)
        ix, paired = five.strict_pair(left, bank)
        pin = five.HOPS[r]
        five.need(paired['identical_selected_key_sets'] and paired['matched_rows'] == checked_pts[r] == pin.rows and
                  paired['matched_classes'] == core.CLASSES and paired['matched_key_sha256'] == pin.keys and
                  all(core.same_bytes(left[k], ref[0][k]) for k in core.COLUMNS), 'strict pair is not the full authorized set')
        record = dict(strict_pairing=paired, phase1_support_seal_sha256=phase_seal,
                      hop3d_support_seal_sha256=pin.seal, dual_support_seal_sha256=seal,
                      dual_support_worker_sha256=producer_sha, coordinate_rows_checked=checked_pts[r])
        if fit:
            weights[r], record['raw_sgca'] = core.fit_raw_sgca({k: left[k][ix] for k in ('feat', 'label', 'room')})
        evidence[r] = record
    return weights, evidence


def indexed(five, values, regs, arg):
    result = {}
    for item in values:
        r, div, value = item.partition('=')
        if not div:
            five.need(len(regs) == 1, arg + ' requires REGIS=VALUE for multiple registrations')
            r, value = str(regs[0]), item
        five.need(r in {'2', '3', '4', '5'} and int(r) in regs and int(r) not in result and value,
                  'invalid or duplicate ' + arg + ' for r2 through r5')
        result[int(r)] = value
    return result


def run_query(core, five, out, ex, inventory, weights, evidence, runtime):
    dst, rows, files = {}, {r: [] for r in weights}, {r: {} for r in weights}
    for r in weights:
        dst[r] = out / five.key(r)
        dst[r].mkdir(mode=0o700)
        (dst[r] / 'predictions').mkdir(mode=0o700)
    fragments = 0
    for i, (s, spec) in enumerate(inventory.items(), 1):
        seed = core.stable_seed('val', s)
        x, check = ex.scene(core.geometry('val', s, spec['points'], spec['geometry']), seed)
        five.need(x.shape == (spec['points'], core.D) and x.dtype == np.float32 and
                  check['original_mapping'] == 'identity', 'invalid Phase1 original-point feature axis')
        for r, pred in five.shared_labels(x, weights).items():
            name = 'predictions/' + s + '.npy'
            file = dst[r] / name
            with file.open('xb') as f:
                np.save(f, pred, allow_pickle=False)
            h = core.file_sha(file)
            files[r][name] = h
            rows[r].append(dict(scene=s, points=len(pred), scene_seed=seed, sha256=h,
                                argmax_sha256=five.sha(pred.tobytes()), **check))
        fragments += check['fragments']
        if i % 25 == 0 or i == len(inventory):
            print(f'QUERY {i}/{len(inventory)} shared scenes', flush=True)
        del x
    five.need(core.backbone_sha(ex.torch, ex.model) == core.BACKBONE_SHA and not ex.model.training,
              'Phase1 model state changed during shared query')
    result = dict(status='complete', scene_passes=len(inventory), feature_fragments=fragments,
                  head_count=len(weights), seals={})
    for r, w in weights.items():
        folder, record = dst[r], evidence[r]
        core.save_json(folder, 'runtime.json', runtime)
        core.save_npz(folder, 'raw_sgca.npz', {'W': w})
        files[r].update({name: core.file_sha(folder / name) for name in ('runtime.json', 'raw_sgca.npz')})
        tags = dict(**five.support_tags(core, r), query_manifest_sha256=core.QUERY_MANIFEST_SHA,
                    query_inventory_sha256=five.QUERY_SHA, support_seal_sha256=record['phase1_support_seal_sha256'],
                    paired_key_sha256=record['strict_pairing']['matched_key_sha256'],
                    hop3d_support_seal_sha256=record['hop3d_support_seal_sha256'],
                    dual_support_seal_sha256=record['dual_support_seal_sha256'],
                    dual_support_worker_sha256=record['dual_support_worker_sha256'])
        extra = dict(model_state_sha256=core.BACKBONE_SHA, source_head_used=False, train_segment_loaded=False,
                     query_gt_loaded=False, full_query_inventory=len(inventory) == core.N_QUERY,
                     class_order='base_first', label_dtype='uint8', label_shape='one local index per original point',
                     raw_sgca=record['raw_sgca'], scenes=rows[r], shared_backbone_head_count=len(weights),
                     strict_pairing=record['strict_pairing'], coordinate_rows_checked=record['coordinate_rows_checked'],
                     coordinate_policy=COORD_POLICY)
        seal = dict(schema_version=1, status='complete', stage='query', key=five.key(r), seed=core.SEED,
                    inputs=tags, extra=extra, files=files[r])
        core.save_json(folder, 'seal.json.tmp', seal)
        (folder / 'seal.json.tmp').rename(folder / 'seal.json')
        result['seals'][five.key(r)] = core.file_sha(folder / 'seal.json')
    return result


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--phase', required=True, choices=('query', 'verify', 'selftest'))
    ap.add_argument('--regis', default='all', help='all or comma-separated registrations')
    ap.add_argument('--dual-dir', action='append', default=[], metavar='[REGIS=]ABS_RESULT')
    ap.add_argument('--dual-seal', action='append', default=[], metavar='[REGIS=]SHA256')
    ap.add_argument('--support', type=Path, help='Phase1 union result containing sc200_k5_r*')
    ap.add_argument('--out', type=Path, help='fresh launch_pool result (query only)')
    ap.add_argument('--assets-only', action='store_true', help='verify sources and coordinates before new sealed results exist')
    a = ap.parse_args()
    five = load_fixed('phase1_sc200_five.py', FROZEN, UNION_SHA)
    prod = load_fixed('support_dual_sc200_e6.py', PRODUCER_STAGE, PRODUCER_SHA)
    core = five.load_core()
    five.need(sys.flags.isolated and sys.dont_write_bytecode, 'requires python -I -B')
    five.need((a.out is not None) == (a.phase == 'query') and (not a.assets_only or a.phase == 'verify'),
              'verify is read-only; only query may have a launch result')
    if a.phase == 'selftest':
        five.need(not (a.dual_dir or a.dual_seal or a.support), 'selftest accepts no real inputs')
        return selftest(core, five, prod)
    five.need(a.regis == 'all' or re.fullmatch('[1-5](,[1-5])*', a.regis), 'invalid registration subset')
    regs = tuple(five.HOPS) if a.regis == 'all' else tuple(sorted(map(int, a.regis.split(','))))
    five.need(len(set(regs)) == len(regs), 'duplicate registration')
    dirs = {r: Path(p) for r, p in indexed(five, a.dual_dir, regs, '--dual-dir').items()}
    seals = indexed(five, a.dual_seal, regs, '--dual-seal')
    required = set(regs) - {1}
    five.need((not dirs and not seals and a.support is None) if a.assets_only else set(dirs) == set(seals) == required,
              'each selected r2-r5 requires both its private re-extraction directory and expected seal SHA')
    five.need(a.phase != 'query' or not required or a.support is not None, 'query requires the existing Phase1 support batch')
    cfg, recipe = core.checked_recipe()
    refs = {r: five.reference(core, r) for r in regs}
    assets = {r: prod.frozen_assets(core, five, r) for r in required}
    points, coordinates = verify_coordinates(core, five, refs)
    if a.assets_only:
        five.need(core.file_sha(core.CHECKPOINT) == core.CHECKPOINT_SHA, 'exact Phase1 checkpoint changed')
        print(json.dumps(dict(status='assets_verified', dual_results_checked=0, **coordinates)), flush=True)
        return
    head, evidence = paired_heads(core, five, prod, regs, refs, assets, dirs, seals, a.support, points,
                                  fit=a.phase == 'query' or a.support is not None)
    if a.phase == 'verify':
        print(json.dumps(dict(status='verified', heads_checked=len(head), **coordinates,
                              pairs={five.key(r): x['strict_pairing'] for r, x in evidence.items()})), flush=True)
        return
    inventory = five.query_inventory(core, regs)
    five.__file__ = str(Path(__file__).resolve(strict=True))
    worker = five.validate_launch(core, a.out)
    five.geometry_only(core, 'val', inventory)
    torch, runtime = core.gpu_guard()
    backbone = core.load_backbone(torch, cfg)
    five.need(core.backbone_sha(torch, backbone) == core.BACKBONE_SHA, 'exact Phase1 backbone changed')
    runtime.update(worker_sha256=worker, exact_extractor_sha256=five.CORE_SHA, union_worker_sha256=UNION_SHA,
                   dual_reextract_producer_sha256=PRODUCER_SHA, backbone_state_sha256=core.BACKBONE_SHA,
                   only_geometry_files=list(core.GEOMETRY), source_head_executed=False, query_gt_loaded=False,
                   train_segment_loaded=False, voxel_size_m=0.02, phase1_test_crop=None,
                   source_classes=core.BASE, readout_task_classes=core.CLASSES, **coordinates)
    ex = core.Extractor(torch, backbone, recipe)
    a.out.mkdir(mode=0o700)
    result = run_query(core, five, a.out, ex, inventory, head, evidence, runtime)
    core.save_json(a.out, 'summary.json', result)
    print(json.dumps(result, sort_keys=True), flush=True)


def selftest(core, five, prod):
    import tempfile
    from unittest.mock import patch

    def rejected(fn, reason):
        try:
            fn()
        except ValueError as exc:
            five.need(reason in str(exc), 'unexpected rejection: ' + str(exc))
        else:
            raise AssertionError('invalid synthetic receipt was accepted')

    r, s = 2, 'scene0001_00'
    y = np.arange(core.CLASSES, dtype=np.int64)
    n = len(y)
    bank = dict(scene=np.repeat(s, n), label=y, point_id=y.copy(), room=np.repeat(s[:9], n),
                feat=np.eye(n, core.D, dtype=np.float32))
    coord = np.arange(n * 3, dtype=np.float32).reshape(n, 3)
    ref_bank = dict({k: bank[k] for k in core.COLUMNS}, coord=coord)
    original = dict(raw_points=n, room=s[:9], allowed_classes=y.tolist())
    coverage = dict(original_mapping='identity', min_point_visits=1, max_point_visits=1)
    pin = five.HOPS[r]._replace(keys=five.canonical_sha(five.keys(bank)), rows=n, scenes=1, rooms=1)
    ref = (ref_bank, {s: dict(**original, checks=coverage)}, dict(hop_plan_sha256='a' * 64))
    asset = dict(config_sha256='b' * 64, checkpoint_sha256='c' * 64, source={}, model_state_sha256=prod.MODEL_PINS[r])
    checks = dict(**coverage, query_gt_loaded=False, train_segment_loaded=False, support_loo_is_encoder_unseen=False,
                  point_id_is_raw_row=True, same_forward=True, official_test_recipe=True, dataset='ScanNet200',
                  raw_coordinate_pair_checked=True, support_train_exposure=True, class_order='base_first',
                  feature_dim=core.D, fragments=1)
    records = {s: dict(**original, selected_points=n, same_pass_checked=True, checks=checks)}
    gpu, uuid = core.GPUS['35']
    runtime = dict(gpu=int(gpu), uuid=uuid, reservation_id=35, worker_sha256=PRODUCER_SHA,
                   launch_pool_sha256=prod.GUARD_SHA, support_scope=prod.SCOPE, scene_passes=1,
                   fragments=1, amp=False, tf32=False)
    with tempfile.TemporaryDirectory() as tmp, patch.dict(five.HOPS, {r: pin}):
        root = Path(tmp).resolve()
        launch = dict(worker_sha256=PRODUCER_SHA, book=dict(gpu=int(gpu), uuid=uuid, id=35))
        core.save_json(root, 'launch_identity.json', launch)
        output = root / 'result'
        seal = prod.write_result(core, five, output, r, asset, ref, bank, records, runtime)
        with patch.dict(globals(), {'private_result': lambda _f, path: path.parent}):
            valid = dual_bank(core, five, prod, r, output, seal, ref, asset)
            ix, report = five.strict_pair(ref_bank, valid)
            five.need(len(ix) == n == report['matched_rows'] and 'feat' not in valid, 'synthetic point alignment failed')
            rejected(lambda: dual_bank(core, five, prod, r, output, 'f' * 64, ref, asset), 'digest')
            wrong = dict(asset, checkpoint_sha256='d' * 64)
            rejected(lambda: dual_bank(core, five, prod, r, output, seal, ref, wrong), 'checkpoint')
            checks['raw_coordinate_pair_checked'] = False
            bad = root / 'bad'
            bad_seal = prod.write_result(core, five, bad, r, asset, ref, bank, records, runtime)
            rejected(lambda: dual_bank(core, five, prod, r, bad, bad_seal, ref, asset), 'raw-row')
        xyz = root / 'train' / s / 'coord.npy'
        xyz.parent.mkdir(parents=True)
        np.save(xyz, coord, allow_pickle=False)
        with patch.object(core, 'DATA', root):
            five.need(verify_coordinates(core, five, {r: ref})[0] == {r: n}, 'synthetic coord check failed')
            np.save(xyz, coord + 1, allow_pickle=False)
            rejected(lambda: verify_coordinates(core, five, {r: ref}), 'coordinate bytes')
    five.selftest(core)
    print('Dual E6 producer seal, whitelist, coordinate audit and rejection cases: passed')


if __name__ == '__main__':
    main()
