#!/usr/bin/env python3
"""SC200 E6 support on the sealed HOP3D points, not the historical dual sample.

--phase verify is CPU-only, --phase support is one r2..r5 via launch_pool.py,
and --phase selftest uses synthetic arrays. Phase1 support already has its
own launch_pool worker (phase1_sc200_five.py --phase support --regis all).
"""
import argparse
import ast
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import types

ROOT = Path('/chencen005/users/duqifei')
FROZEN = ROOT / 'hcis_fedfold_full_20261130_run01.k27jyP'
SOURCE = ROOT / 'work2_recovery_20261118_v1/repo'
PACK = SOURCE / 'dual_teacher_v4/work2_raw_four_settings_20261109'
LEDGER = PACK / 'plans_v1/source_ledger.json'
LEDGER_SHA = 'bae05dafa62dbb7d277896c86f48583182da48274c7a620de64904a7c039d471'
GUARD_SHA = '4ee57f495d662995bb68758dfac369fa6e853e6afe5e448e3a11173b9e199559'
HELPERS = {
    'phase1_sc200.py': '1edf397acec7fc9800be3951dfa31f808fcff41140cbb2c63b11422d50ef87f7',
    'phase1_sc200_five.py': '21583db58f43969c225b1a4b25f7c8570f846a8f65db7b518319be016eb8f74d',
}
# Whole frozen model-state hashes from the exact historical support identity.
MODEL_PINS = {
    2: 'a2be4865d7eecd3770709d672979b0ded7d29b366257be61d3a808eeb99b22c3',
    3: 'e76220b3b10cd2a012a0333cfef49e18ec9f1e7beecb876d6d41127f1ec7444d',
    4: '2da7141a2ff4db5018f3577a0b36241bb9976a7d9205ab106cb17a66dfc3c76a',
    5: '2330454cba5a174b18c061fd69331c52c48a75195848d5fb2ace2f70d49a9908',
}
THREADS = ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'BLIS_NUM_THREADS',
           'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS')
SCOPE = 'E6 fixed HOP3D authorized train rows; not a replay of the historical dual support sampling'
BATCH_KEYS = {'coord', 'grid_coord', 'index', 'color', 'feat', 'offset'}


def need(ok, message):
    if not ok:
        raise ValueError(message)


def sha(payload):
    return hashlib.sha256(payload).hexdigest()


def load_helpers(local):
    modules = []
    for filename, digest in HELPERS.items():
        path = (Path(__file__).resolve().parent if local else FROZEN) / filename
        blob = path.read_bytes()
        need(sha(blob) == digest, 'pinned support helper changed: ' + filename)
        module = types.ModuleType(filename[:-3])
        module.__file__ = str(path)
        exec(compile(blob, str(path), 'exec'), module.__dict__)
        modules.append(module)
    return modules


def assert_recipe(core, test):
    need(test['type'] == 'ScanNet200Dataset_TEST' and test['test_mode'] is True
         and test['data_root'] == 'data/ScanNet200'
         and test['transform'] == [dict(type='CenterShift', apply_z=True), dict(type='NormalizeColor')]
         and test['test_cfg'] == dict(
             voxelize=dict(type='GridSample', grid_size=0.02, hash_type='fnv', mode='test',
                           keys=core.GEOMETRY, return_grid_coord=True),
             crop=dict(type='SphereCrop', point_max=102400, mode='all'),
             post_transform=[dict(type='CenterShift', apply_z=False), dict(type='ToTensor'),
                             dict(type='Collect', keys=('coord', 'grid_coord', 'index', 'color'),
                                  feat_keys=('color', 'normal'))],
             aug_transform=[[dict(type='RandomRotateTargetAngle', angle=[0], axis='z', center=[0, 0, 0], p=1)]]),
         'unexpected original dual geometry recipe')


def frozen_assets(core, five, r):
    key, pin = five.key(r), five.HOPS[r]
    ledger = json.loads(core.checked_blob(LEDGER, LEDGER_SHA))
    e = ledger['entries'][key]
    need(ledger['query_gt_read'] is False and ledger['checkpoint_tensors_loaded'] is False
         and (e['dataset'], e['shot'], e['regis'], e['support_sha256'], e['num_base'], e['num_classes']) ==
         ('sc200', 5, r, pin.registration, 12, 57) and e['dual_teacher_strict'] is True
         and e['training_type'] == 'ScanNet200Dataset_DualTeacherAnchorTrain', 'dual ledger registration or identity mismatch')
    cfg = PACK / 'source_v1' / (key + '_config.py')
    ckpt = Path(e['checkpoint_path'])
    need(ROOT in ckpt.parents and cfg.name == Path(e['config_path']).name
         and ckpt.name == 'regis%d_model_last.pth' % r and core.regular(ckpt).stat().st_size == e['checkpoint_bytes'],
         'exact dual config or checkpoint missing')
    raw = core.checked_blob(cfg, e['config_sha256'])
    top = {a.targets[0].id: a.value for a in ast.parse(raw).body
           if isinstance(a, ast.Assign) and len(a.targets) == 1 and isinstance(a.targets[0], ast.Name)}
    model, data, shot, selected = (core.config_value(top[k]) for k in ('model', 'data', 'k_shot', 'regis_train_list'))
    tag = 'regis%d' % r
    need(shot == 5 and tuple(selected) == (tag,) and (data[tag]['seed'], data[tag]['k_shot']) == (r * 10, 5)
         and (model['type'], model['num_base_classes'], model['num_novel_classes'], model['backbone_out_channels'],
              model['backbone']['type'], model['backbone']['in_channels']) == ('RegisTrainSegmentor', 12, 45, 256, 'PT-v3m1', 6),
         'wrong original frozen dual architecture or registration')
    assert_recipe(core, data['test'])
    expected = dict(e['source_sha256'])
    for rel, digest in core.SOURCE_SHA.items():
        if rel.startswith('pointcept/models/'):
            need(expected.setdefault(rel, digest) == digest, 'conflicting model source pin')
    for rel, digest in expected.items():
        need(rel.startswith('pointcept/') and '..' not in Path(rel).parts
             and core.file_sha(SOURCE / rel) == digest, 'source bytes mismatch: ' + rel)
    return dict(config=cfg, ckpt=ckpt, model=model, test=data['test'], seed=e['regis'], source=expected,
                config_sha256=e['config_sha256'], checkpoint_sha256=e['checkpoint_sha256'], model_state_sha256=MODEL_PINS[r])


def state_sha(core, torch, state):
    digest = hashlib.sha256()
    for name, value in sorted(state.items()):
        need(isinstance(name, str) and isinstance(value, torch.Tensor), 'unexpected checkpoint state type')
        v = value.detach().cpu().contiguous()
        digest.update(core.json_sha([name, str(v.dtype), list(v.shape)]).encode('ascii'))
        digest.update(v.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def checked_state(core, torch, asset):
    need(torch.__version__ == '2.1.0+cu118', 'use the pinned recovery torch runtime for tensor checks')
    from torch import _weights_only_unpickler as restricted

    # The exact checkpoints store a built-in Counter next to the tensors.
    allowed = restricted._get_allowed_globals()
    prior = allowed.get('collections.Counter')
    need(prior is None or prior is Counter, 'unexpected checkpoint allowlist')
    with core.regular(asset['ckpt']).open('rb') as stream:
        need(core.stream_sha(stream) == asset['checkpoint_sha256'], 'dual checkpoint bytes changed')
        stream.seek(0)
        allowed['collections.Counter'] = Counter
        try:
            src = torch.load(stream, map_location='cpu', weights_only=True)['state_dict']
        finally:
            if prior is None:
                del allowed['collections.Counter']
    state = {k[7:] if k.startswith('module.') else k: v for k, v in src.items()}
    need(len(state) == len(src) and tuple(state['base_proto'].shape) == (12, 256)
         and tuple(state['novel_proto'].shape) == (45, 256)
         and state_sha(core, torch, state) == asset['model_state_sha256'], 'historical dual state mismatch')
    return state


def load_model(core, torch, asset):
    state = checked_state(core, torch, asset)
    sys.path.insert(0, str(SOURCE))
    from pointcept.models import build_model

    with core.scene_rng(torch, core.SEED, False):
        model = build_model(asset['model'])
    model.load_state_dict(state, strict=True)
    model.requires_grad_(False).eval()
    need(core.backbone_sha(torch, model) == asset['model_state_sha256'], 'full initialized model differs from checkpoint')
    return model


class GeometryRecipe:
    """Supply only authorized geometry to the original Pointcept fragment pipeline."""

    def __init__(self, test):
        from pointcept.datasets.defaults import DefaultDataset
        from pointcept.datasets.transform import Compose, TRANSFORMS

        cfg = test['test_cfg']
        self.prepare = DefaultDataset.prepare_test_data
        self.transform = Compose(test['transform'])
        self.test_voxelize = TRANSFORMS.build(cfg['voxelize'])
        self.test_crop = TRANSFORMS.build(cfg['crop'])
        self.post_transform = Compose(cfg['post_transform'])
        self.aug_transform = [Compose(a) for a in cfg['aug_transform']]
        self.raw = None

    def get_data(self, index):
        need(index == 0 and self.raw is not None, 'no authorized geometry is active')
        return self.raw

    def fragments(self, np, xyz):
        n = len(xyz['coord'])
        self.raw = dict(xyz, name='authorized_train_geometry', segment=np.full(n, -1, dtype=np.int32))
        try:
            result = self.prepare(self, 0)
        finally:
            self.raw = None
        need(result['segment'].shape == (n,) and np.all(result['segment'] == -1)
             and 'inverse' not in result and 'origin_segment' not in result, 'non-identity or label-aware preparation')
        return result['fragment_list']


def verify_coverage(checks, reference):
    need(checks['original_mapping'] == 'identity' and all(checks[k] == reference['checks'][k]
         for k in ('min_point_visits', 'max_point_visits')), 'fragment coverage differs from the pinned HOP3D pass')


def extract_scene(core, torch, backbone, recipe, xyz, selected, seed):
    from pointcept.datasets.utils import collate_fn
    from pointcept.models.utils.structure import Point

    acc = core.FragmentMean(len(xyz['coord']), selected)
    need(not backbone.training, 'backbone left eval mode')
    with core.scene_rng(torch, seed, True), torch.no_grad(), torch.autocast(device_type='cuda', enabled=False):
        fragments = recipe.fragments(core.np, xyz)
        for i, fragment in enumerate(fragments):
            batch = collate_fn([fragment])
            need(set(batch) == BATCH_KEYS and 0 < batch['index'].numel() <= 102400,
                 'invalid native fragment model fields')
            index = batch['index'].numpy()
            pick, slots = acc.map(index)
            batch = {k: v.to('cuda:0', non_blocking=True) for k, v in batch.items()}
            point = backbone(Point(batch))
            need(isinstance(point, Point) and point.feat.shape == (len(index), 256)
                 and point.feat.dtype == torch.float32 and torch.equal(point.index, batch['index']),
                 'backbone did not preserve the original raw index axis')
            feat = point.feat.index_select(0, torch.as_tensor(pick, device='cuda:0'))
            acc.add(index, slots, feat.cpu().numpy())
            fragments[i] = None
            del batch, point, feat, fragment
    return acc.finish()


def verify_guard_receipt(core, out):
    entry = Path(__file__).resolve(strict=True)
    stage = entry.parent
    need(stage.parent == ROOT and stage.name.startswith('hcis_fedfold_full_')
         and out is not None and out.is_absolute() and out.resolve() == out and not os.path.lexists(out)
         and out.name == 'result' and out.parent.parent == stage and
         all(p.stat().st_uid == os.getuid() and p.stat().st_mode & 0o077 == 0 for p in (stage, out.parent)),
         'launch_pool must provide the fresh private result path')
    worker = core.file_sha(entry)
    stamp = json.loads(core.checked_blob(out.parent / 'launch_identity.json'))
    rid = os.environ.get('HCIS_GPU_RESERVATION_ID')
    need(rid in core.GPUS and stamp['worker_sha256'] == worker
         and (str(stamp['book']['id']), str(stamp['book']['gpu']), stamp['book']['uuid']) == (rid, *core.GPUS[rid]),
         'missing approved launch_pool receipt')
    return worker


def write_result(core, five, out, r, asset, reference, bank, records, runtime):
    pin = five.HOPS[r]
    keys = five.validated_keys(bank, pin.rows)
    need(keys == five.keys(reference[0]) and pin.keys == five.canonical_sha(keys)
         and bank['feat'].shape == (pin.rows, core.D) and bank['feat'].dtype == core.np.float32
         and core.np.isfinite(bank['feat']).all() and set(records) == set(reference[1]), 'output is not the exact HOP whitelist')
    plan = dict(version=1, split='train', shot=5, regis=r, seed=core.SEED, num_base=core.BASE, num_classes=core.CLASSES,
                scenes=sorted(records), allowed_by_scene={s: x['allowed_classes'] for s, x in records.items()},
                scene_parents={s: x['room'] for s, x in records.items()}, registration_sha256=pin.registration,
                registration_entries_sha256=pin.entries, hop_plan_sha256=reference[2]['hop_plan_sha256'])
    plan['plan_sha256'] = five.canonical_sha(plan)
    inputs = dict(dataset='sc200', key=five.key(r), regis=r, shot=5, support_sha256=pin.registration,
                  config_sha256=asset['config_sha256'], checkpoint_sha256=asset['checkpoint_sha256'],
                  source_sha256=asset['source'], ledger_sha256=LEDGER_SHA, teacher_control='frozen_dualteacher_backbone_only',
                  support_policy='e6_fixed_hop3d_whitelist_not_legacy_sampling', **reference[2])
    docs = {'plan.json': plan, 'identity.json': dict(inputs=inputs, seed=core.SEED, model_state_sha256=MODEL_PINS[r]),
            'support_manifest.json': dict(mode='full', same_pass_checked=True, plan_sha256=plan['plan_sha256'],
                                          scenes=[dict(scene=s, **records[s]) for s in plan['scenes']]),
            'runtime.json': runtime}
    out.mkdir(mode=0o700)
    for filename, obj in docs.items():
        core.save_json(out, filename, obj)
    core.save_npz(out, 'bank.npz', bank)
    saved = five.arrays(five.bound(out / 'bank.npz'), (*core.COLUMNS, 'feat'))
    need(all(core.same_bytes(v, saved[k]) for k, v in bank.items()), 'support write roundtrip mismatch')
    seal = dict(schema_version=1, status='complete', stage='support', key=five.key(r), seed=core.SEED, inputs=inputs,
                files={f: core.file_sha(out / f) for f in ('bank.npz', *docs)},
                extra=dict(model_state_sha256=MODEL_PINS[r], paired_key_sha256=pin.keys, rows=pin.rows,
                           source_head_used=False, train_segment_loaded=False, query_gt_loaded=False,
                           query_data_read=False, model_state_update_count=0, support_scope=SCOPE))
    core.save_json(out, 'seal.json.tmp', seal)
    (out / 'seal.json.tmp').rename(out / 'seal.json')
    return core.file_sha(out / 'seal.json')


def run_support(core, five, out, r, asset, reference, worker):
    started = time.monotonic()
    refs = {r: reference}
    jobs = five.scene_jobs(refs)
    five.geometry_only(core, 'train', jobs)
    torch, runtime = core.gpu_guard()
    model = load_model(core, torch, asset)
    backbone = model.backbone.to('cuda:0')
    recipe = GeometryRecipe(asset['test'])
    orig, sites, _ = reference
    bank = {k: orig[k] for k in core.COLUMNS}
    bank['feat'] = core.np.empty((len(orig['label']), core.D), dtype=core.np.float32)
    records = {}
    fragments = 0
    for i, (scene, members) in enumerate(jobs.items(), 1):
        xyz, selected = five.prepare_scene(core, refs, scene, members)
        feature, check = extract_scene(core, torch, backbone, recipe, xyz, selected, core.stable_seed('train', scene))
        original, loc = sites[scene], members[r]
        verify_coverage(check, original)
        positions = core.np.searchsorted(selected, bank['point_id'][loc])
        need(core.np.array_equal(selected[positions], bank['point_id'][loc]), 'wrong selected feature scatter')
        bank['feat'][loc] = feature[positions]
        fragments += check['fragments']
        records[scene] = dict(room=original['room'], raw_points=original['raw_points'], allowed_classes=original['allowed_classes'],
                              same_pass_checked=True, selected_points=len(loc), checks=dict(**check, same_forward=True,
                                  point_id_is_raw_row=True, query_gt_loaded=False, train_segment_loaded=False,
                                  official_test_recipe=True, raw_coordinate_pair_checked=True, class_order='base_first',
                                  dataset='ScanNet200', feature_dim=core.D, support_train_exposure=True,
                                  support_loo_is_encoder_unseen=False))
        if i % 25 == 0 or i == len(jobs):
            print('%s support scenes %s/%s' % (five.key(r), i, len(jobs)), flush=True)
    need(not model.training and not any(p.requires_grad for p in model.parameters())
         and core.backbone_sha(torch, model) == MODEL_PINS[r], 'frozen model state changed during support')
    runtime.update(worker_sha256=worker, launch_pool_sha256=GUARD_SHA, support_scope=SCOPE,
                   scene_passes=len(jobs), fragments=fragments, wall_seconds=time.monotonic() - started)
    digest = write_result(core, five, out, r, asset, reference, bank, records, runtime)
    print(json.dumps(dict(status='complete', key=five.key(r), rows=len(bank['label']), seal_sha256=digest,
                          support_scope=SCOPE), sort_keys=True), flush=True)


def cpu_verify(core, five, regs, verify_state):
    refs = {r: five.reference(core, r) for r in five.HOPS}
    core.checked_recipe()
    need(core.file_sha(core.CHECKPOINT) == core.CHECKPOINT_SHA, 'Phase1 checkpoint bytes changed')
    torch = None
    if verify_state:
        import torch
        torch.set_num_threads(2)
        need(not torch.cuda.is_initialized(), 'CPU verification must not initialize CUDA')
    dual = {}
    for r in regs:
        asset = frozen_assets(core, five, r)
        if torch is None:
            need(core.file_sha(asset['ckpt']) == asset['checkpoint_sha256'], 'dual checkpoint bytes changed')
        else:
            checked_state(core, torch, asset)
            need(not torch.cuda.is_initialized(), 'CPU verification initialized CUDA')
        dual[five.key(r)] = dict(rows=five.HOPS[r].rows, rooms=five.HOPS[r].rooms,
                               checkpoint_sha256=asset['checkpoint_sha256'], model_state_sha256=MODEL_PINS[r],
                               model_state_cpu_checked=torch is not None, selected_key_sha256=five.HOPS[r].keys)
    print(json.dumps(dict(status='verified', device='cpu', dual=dual, support_scope=SCOPE, query_data_read=False,
                          phase1=dict(worker=str(FROZEN / 'phase1_sc200_five.py'), worker_sha256=HELPERS['phase1_sc200_five.py'],
                                      checkpoint_sha256=core.CHECKPOINT_SHA, union_scenes=len(five.scene_jobs(refs)),
                                      rows={five.key(r): five.HOPS[r].rows for r in refs}),
                          launch_pool=str(FROZEN / 'launch_pool.py'), launch_pool_sha256=GUARD_SHA), sort_keys=True))


def selftest(core, five):
    np = core.np
    selected = np.array([1, 3], dtype=np.int64)
    acc = core.FragmentMean(4, selected)
    for i, idx in enumerate((np.array([0, 1, 3]), np.array([1, 2, 3]))):
        loc, target = acc.map(idx)
        acc.add(idx, target, np.full((len(loc), core.D), i + 1, dtype=np.float32))
    feat, evidence = acc.finish()
    verify_coverage(evidence, dict(checks=dict(min_point_visits=1, max_point_visits=2)))
    need(np.array_equal(feat, np.full((2, core.D), 1.5, dtype=np.float32)), 'selected-only raw averaging changed')
    try:
        verify_coverage(evidence, dict(checks=dict(min_point_visits=1, max_point_visits=1)))
    except ValueError:
        pass
    else:
        raise AssertionError('unexpected fragment coverage was accepted')
    five.selftest(core)
    print('SC200 E6 dual support CPU selftest: passed')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--phase', required=True, choices=('verify', 'support', 'selftest'))
    ap.add_argument('--regis', default='all', choices=('all', '2', '3', '4', '5'))
    ap.add_argument('--verify-state', action='store_true', help='verify the historical state digest on CPU with recovered torch')
    ap.add_argument('--out', type=Path, help='fresh result path supplied only by launch_pool')
    a = ap.parse_args()
    need(sys.flags.isolated and sys.flags.dont_write_bytecode, 'requires python -I -B')
    need((a.out is not None) == (a.phase == 'support') and (not a.verify_state or a.phase == 'verify'), 'invalid CPU/guard arguments')
    if a.phase != 'support':
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
        for k in THREADS:
            os.environ[k] = '2'
    core, five = load_helpers(a.phase == 'selftest')
    if a.phase == 'selftest':
        return selftest(core, five)
    need(core.file_sha(FROZEN / 'launch_pool.py') == GUARD_SHA, 'original launch_pool.py changed')
    if a.phase == 'verify':
        regs = tuple(MODEL_PINS) if a.regis == 'all' else (int(a.regis),)
        return cpu_verify(core, five, regs, a.verify_state)
    need(a.regis != 'all', 'launch a separate bounded job per frozen dual checkpoint')
    worker = verify_guard_receipt(core, a.out)
    r = int(a.regis)
    return run_support(core, five, a.out, r, frozen_assets(core, five, r), five.reference(core, r), worker)


if __name__ == '__main__':
    main()
