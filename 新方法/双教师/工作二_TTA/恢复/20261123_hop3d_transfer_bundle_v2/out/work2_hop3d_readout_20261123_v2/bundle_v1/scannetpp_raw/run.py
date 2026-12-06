#!/usr/bin/env python3
"""Run exactly one sealed raw-ridge stage; query ground truth is never read."""
import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys
import time
import traceback

sys.dont_write_bytecode = True
import numpy as np

_HERE = Path(__file__).resolve().parent
_PARENT = _HERE.parent
for _path in (str(_PARENT), str(_HERE)):
    if _path not in sys.path:
        sys.path.insert(0, _path)


def _module(name):
    path = _HERE / (name + '.py')
    spec = importlib.util.spec_from_file_location('_raw_stage_' + name, str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def need(value, message):
    if not bool(value):
        raise ValueError(message)


def _write_progress(path, value):
    # Progress is mutable; stage artifacts and the final seal are not.
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    tmp.replace(path)


class Terminal:
    def __init__(self, ctx):
        self.ctx = ctx
        self.started = time.monotonic()
        self.runtime, self.cost, self.secondary = {}, {}, []
        self.completed, self.total, self.current = 0, 0, None

    def check(self):
        return None

    def progress(self, completed, total, current=None):
        self.completed, self.total, self.current = int(completed), int(total), current
        _write_progress(self.ctx['out'] / 'progress.json', dict(
            stage=self.ctx['stage'], complete=self.completed, total=self.total,
            current=current, elapsed=time.monotonic() - self.started))


def _extractor(ctx):
    entry = ctx['entry']
    need(entry['dataset'] in ('scpp', 'sc200'), 'unsupported dataset')
    io = _module('source_io')
    ex = io.create_extractor(ctx)
    group = lambda scene: io.physical_group(ctx, scene)
    need((ex.regis, ex.shot, ex.seed, ex.num_classes, ex.num_base) ==
         (entry['regis'], entry['shot'], ctx['seed'], entry['num_classes'], entry['num_base']),
         'extractor identity differs from input manifest')
    need(Path(ex.data_root).resolve() == Path(entry['data_root']).resolve(), 'extractor data root mismatch')
    need(ex.config_sha256 == entry['config_sha256'] and ex.checkpoint_sha256 == entry['checkpoint_sha256']
         and ex.support_manifest['sha256'] == entry['support_sha256'], 'extractor source hashes differ')
    return ex, group


def _check_frozen(ex):
    need(ex.model is not None and not ex.model.training and all(not p.requires_grad for p in ex.model.parameters()),
         'source model must remain frozen and eval')


def _model_hash(ex):
    digest = ex.sha256_model()
    need(isinstance(digest, str) and len(digest) == 64 and all(c in '0123456789abcdef' for c in digest),
         'invalid frozen model state digest')
    _check_frozen(ex)
    return digest


def _verify_input(ctx, args, common, stage):
    need(args.input_dir is not None and args.input_seal_sha256 is not None, 'input directory and seal SHA required')
    folder = Path(args.input_dir).resolve()
    out = ctx['out'].resolve()
    need(folder != out and folder not in out.parents and out not in folder.parents, 'input/output overlap')
    seal = common.verify_seal(folder, args.input_seal_sha256)
    need(seal.get('schema_version') == 1 and seal.get('status') == 'complete'
         and seal.get('stage') == stage and seal.get('key') == ctx['key'] and seal.get('seed') == 20261106
         and seal.get('inputs') == common.input_identity(ctx), 'input seal identity, seed or stage mismatch')
    return folder, seal


def _require_member(seal, name):
    need(name in seal.get('files', {}), 'missing sealed member: ' + name)


def _read_bank(folder, seal):
    _require_member(seal, 'bank.npz')
    with np.load(str(folder / 'bank.npz'), allow_pickle=False) as z:
        need(set(z.files) == {'scene', 'point_id', 'coord', 'feat', 'label', 'room', 'p0'}, 'bank schema')
        return {key: z[key] for key in z.files}


def _geometry(ctx, scene, common):
    entry = ctx['entry']
    need(isinstance(scene, str) and scene and '/' not in scene and '\\' not in scene
         and Path(scene).name == scene and scene not in ('.', '..'),
         'invalid query scene name')
    expected = entry['query_geometry'][scene]
    need(set(expected) == {'coord', 'color', 'normal'}, 'query geometry inventory')
    result = {}
    for name in ('coord', 'color', 'normal'):
        path = Path(entry['data_root']) / 'val' / scene / (name + '.npy')
        row = expected[name]
        need(path.is_file() and path.stat().st_size == row['bytes'] and common.sha(path) == row['sha256'],
             'query geometry mismatch: ' + scene + '/' + name)
        result[name] = dict(sha256=row['sha256'], bytes=row['bytes'])
    return result


def _query_arrays(extracted, classes):
    checks = extracted.get('checks', {})
    need(checks.get('same_forward') is True and checks.get('point_id_is_raw_row') is True
         and checks.get('query_gt_loaded') is False, 'extractor did not attest same-forward raw-row geometry-only query')
    ids = np.asarray(extracted['point_id'])
    feat, p0 = np.asarray(extracted['feat']), np.asarray(extracted['prob'])
    n = len(ids) if ids.ndim == 1 else 0
    need(n > 0 and ids.dtype.kind in 'iu' and np.array_equal(ids, np.arange(n, dtype=np.int64))
         and checks.get('raw_points') == n, 'query raw point axis mismatch')
    need(feat.shape == (n, 256) and feat.dtype.kind == 'f' and p0.shape == (n, classes)
         and p0.dtype == np.float32 and np.isfinite(p0).all() and np.all((p0 >= 0) & (p0 <= 1))
         and np.allclose(p0.sum(axis=1, dtype=np.float64), 1.0, rtol=0, atol=1e-5), 'invalid source probabilities or features')
    return ids.astype(np.int64, copy=False), feat, p0


def _prob_digest(arr):
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _predict(extracted, classes, selection, B, op, device):
    ids, feat, p0 = _query_arrays(extracted, classes)
    valid = np.isfinite(feat).all(axis=1)
    # Compute norms only for finite rows; invalid query rows retain source p0.
    finite_ix = np.flatnonzero(valid)
    valid[finite_ix] &= np.linalg.norm(feat[finite_ix].astype(np.float64), axis=1) > 0
    alpha = selection['alpha']
    need(isinstance(alpha, (int, float)) and not isinstance(alpha, bool) and math.isfinite(alpha) and 0 <= alpha <= 1,
         'invalid selected alpha')
    zero = p0.copy()
    raw = p0.copy()
    if alpha > 0 and np.any(valid):
        scores = op.predict_scores(feat[valid], B, device=device, batch_size=1024)
        raw[valid] = op.mix(p0[valid], scores, selection['temperature'], alpha).astype(np.float32)
    need(zero.tobytes() == p0.tobytes() and (alpha != 0 or raw.tobytes() == p0.tobytes()), 'source/zero copy changed')
    need(np.isfinite(raw).all() and np.all((raw >= 0) & (raw <= 1))
         and np.allclose(raw.sum(axis=1, dtype=np.float64), 1, rtol=0, atol=1e-5), 'invalid output probability')
    pred = np.stack((p0.argmax(1), zero.argmax(1), raw.argmax(1))).astype(np.int16)
    sample = dict(point_id=ids[:16].copy(), feat=feat[:16].copy(),
                  prob=np.stack((p0[:16], zero[:16], raw[:16])).copy(),
                  valid=valid[:16].copy(), branches=np.asarray(['source', 'zero', 'raw']))
    checks = dict(source_zero_exact=True, alpha_zero_source_exact=(raw.tobytes() == p0.tobytes()) if alpha == 0 else None,
                  invalid_feature_count=int((~valid).sum()), source_sha256=_prob_digest(p0),
                  zero_sha256=_prob_digest(zero), raw_sha256=_prob_digest(raw), query_gt_loaded=False,
                  same_forward=True, head_replaces_aggregated_prob=False, full_probability_saved=False)
    return ids, pred, sample, checks


def _support_plan(ctx, ex, group, support):
    query_parents = [group(scene) for scene in ctx['entry']['query_scenes']]
    return support.make_support_plan(ex, group, ctx['seed'], query_parents=query_parents)


def _smoke(ctx, terminal, common, op, support):
    ex, group = _extractor(ctx)
    before = _model_hash(ex)
    plan = _support_plan(ctx, ex, group, support)
    terminal.progress(0, 2, plan['scenes'][0])
    bank, manifest = support.build(ex, plan, group, ctx['seed'], check='smoke')
    terminal.progress(1, 2, ctx['entry']['query_scenes'][0])
    scene = ctx['entry']['query_scenes'][0]
    geometry = _geometry(ctx, scene, common)
    extracted = ex.extract_scene(scene, split='val')
    need(_geometry(ctx, scene, common) == geometry, 'query geometry changed during extraction')
    ids, feat, p0 = _query_arrays(extracted, ctx['entry']['num_classes'])
    valid = np.isfinite(feat).all(axis=1)
    ix = np.flatnonzero(valid)
    valid[ix] &= np.linalg.norm(feat[ix].astype(np.float64), axis=1) > 0
    # Deterministic synthetic scorer, independent of support/query labels.
    sample = np.eye(256, dtype=np.float64)[:min(256, max(1, len(ids)))]
    B = np.arange(256 * ctx['entry']['num_classes'], dtype=np.float64).reshape(256, -1) / 100000.0
    cpu = op.predict_scores(sample, B, device='cpu')
    gpu = op.predict_scores(sample, B, device='cuda:0')
    need(np.allclose(cpu, gpu, rtol=1e-10, atol=1e-10), 'CPU/GPU FP64 score mismatch')
    copied = op.mix(p0, np.zeros_like(p0), None, 0.0)
    need(copied.tobytes() == p0.tobytes() and np.array_equal(copied.argmax(1), p0.argmax(1)), 'source copy mismatch')
    after = _model_hash(ex)
    need(before == after, 'source model state changed')
    common.write_json(ctx['out'] / 'smoke.json', dict(model_state_before=before, model_state_after=after,
        support_scene=plan['scenes'][0], support_points=len(bank['label']), support_checks=manifest,
        query_scene=scene, query_points=len(ids), invalid_features=int((~valid).sum()),
        query_checks=extracted['checks'], geometry=geometry, cpu_gpu_max_abs=float(np.max(np.abs(cpu - gpu))),
        source_zero_exact=True, query_gt_loaded=False, head_replaces_aggregated_prob=False))
    terminal.progress(2, 2, scene)
    return ['smoke.json'], {'model_state_sha256': before, 'model_state_tensor_count': len(ex.model.state_dict())}


def _support(ctx, terminal, common, support):
    ex, group = _extractor(ctx)
    before = _model_hash(ex)
    plan = _support_plan(ctx, ex, group, support)
    total = len(plan['scenes'])
    terminal.progress(0, total, None)
    def scene_done(event):
        terminal.progress(terminal.completed + 1, total, event['scene'])
    bank, manifest = support.build(ex, plan, group, ctx['seed'], check=terminal.check, on_scene=scene_done)
    terminal.progress(total, total, 'verifying model')
    need(_model_hash(ex) == before, 'source model state changed')
    common.write_npz(ctx['out'] / 'bank.npz', bank)
    common.write_json(ctx['out'] / 'plan.json', plan)
    common.write_json(ctx['out'] / 'support_manifest.json', manifest)
    common.write_json(ctx['out'] / 'identity.json', dict(inputs=common.input_identity(ctx),
                      model_state_sha256=before, seed=ctx['seed']))
    return ['bank.npz', 'plan.json', 'support_manifest.json', 'identity.json'], {
        'model_state_sha256': before, 'model_state_tensor_count': len(ex.model.state_dict())}


def _select(ctx, args, terminal, common, op, support):
    folder, seal = _verify_input(ctx, args, common, 'support')
    for name in ('identity.json', 'plan.json', 'support_manifest.json'):
        _require_member(seal, name)
    identity = common.read_json(folder / 'identity.json')
    state = seal.get('extra', {}).get('model_state_sha256')
    need(isinstance(state, str) and len(state) == 64 and identity.get('model_state_sha256') == state
         and identity.get('inputs') == common.input_identity(ctx), 'support model/source identity mismatch')
    bank = _read_bank(folder, seal)
    fold_ids = support.make_fold_ids(bank, ctx['entry']['shot'])
    split_count = len(np.unique(bank['room'])) if fold_ids is None else 2
    total = split_count * 3 + 1
    terminal.progress(0, total, None)
    def solved(event):
        terminal.progress(terminal.completed + 1, total, str(event['fold_id']))
    fit = op.fit_oof(bank['feat'], bank['label'], bank['room'], ctx['entry']['num_classes'],
                     check=terminal.check, on_solve=solved, fold_ids=fold_ids)
    selected = op.select_support(bank['p0'], fit['scores_by_lambda'], bank['label'], bank['room'], ctx['entry']['num_classes'])
    if selected['alpha'] > 0:
        final = op.fit_final(bank['feat'], bank['label'], bank['room'], ctx['entry']['num_classes'], selected['lambda_rel'])
        B = final['B']
        final_info = dict(lambda_abs=final['lambda_abs'], residual=final['residual'], fit_count=1)
    else:
        B = np.zeros((256, ctx['entry']['num_classes']), dtype=np.float64)
        final_info = dict(lambda_abs=None, residual=None, fit_count=0)
    oof_prob = selected.pop('oof_prob')
    selection = dict(selected, fold_strategy=fit['fold_strategy'], fold_groups=fit['fold_groups'],
                     fold_count=fit['fold_count'], folds=fit['folds'], fit_count=fit['fit_count'],
                     final=final_info, support_seal_sha256=args.input_seal_sha256,
                     model_state_sha256=state)
    arrays = dict(bank)
    arrays.update(score_001=fit['scores_by_lambda'][0.01], score_01=fit['scores_by_lambda'][0.1],
                  score_1=fit['scores_by_lambda'][1.0], oof_prob=oof_prob,
                  weights=op.training_weights(bank['label'], bank['room'], ctx['entry']['num_classes']),
                  fold_ids=fold_ids if fold_ids is not None else bank['room'])
    common.write_json(ctx['out'] / 'selection.json', selection)
    common.write_npz(ctx['out'] / 'models.npz', dict(B=B))
    common.write_npz(ctx['out'] / 'oof.npz', arrays)
    terminal.progress(total, total, None)
    return ['selection.json', 'models.npz', 'oof.npz'], {'model_state_sha256': state,
            'support_seal_sha256': args.input_seal_sha256, 'fold_strategy': fit['fold_strategy']}


def _query(ctx, args, terminal, common, op):
    folder, seal = _verify_input(ctx, args, common, 'select')
    for name in ('selection.json', 'models.npz', 'oof.npz'):
        _require_member(seal, name)
    selected = common.read_json(folder / 'selection.json')
    state = seal.get('extra', {}).get('model_state_sha256')
    need(isinstance(state, str) and len(state) == 64 and selected.get('model_state_sha256') == state,
         'selection model state mismatch')
    with np.load(str(folder / 'models.npz'), allow_pickle=False) as z:
        need(z.files == ['B'], 'invalid model inventory')
        B = z['B']
    need(B.dtype == np.float64 and B.shape == (256, ctx['entry']['num_classes']) and np.isfinite(B).all(), 'invalid B')
    ex, _ = _extractor(ctx)
    need(_model_hash(ex) == state, 'source model state differs from support')
    scenes = ctx['entry']['query_scenes']
    need(isinstance(scenes, list) and len(scenes) > 0 and len(set(scenes)) == len(scenes)
         and set(ctx['entry']['query_geometry']) == set(scenes), 'invalid query inventory')
    files, records = {}, []
    for index, scene in enumerate(scenes):
        terminal.progress(index, len(scenes), scene)
        geometry = _geometry(ctx, scene, common)
        _check_frozen(ex)
        extracted = ex.extract_scene(scene, split='val')
        _check_frozen(ex)
        need(_geometry(ctx, scene, common) == geometry, 'geometry changed during query')
        ids, pred, sample, checks = _predict(extracted, ctx['entry']['num_classes'], selected, B, op, 'cuda:0')
        paths = ['predictions/%s.npz' % scene, 'samples/%s.npz' % scene, 'checks/%s.json' % scene]
        for name in paths:
            (ctx['out'] / name).parent.mkdir(parents=True, exist_ok=True)
        common.write_npz(ctx['out'] / paths[0], dict(pred=pred, point_id=ids))
        common.write_npz(ctx['out'] / paths[1], sample)
        checks.update(scene=scene, geometry=geometry, extractor_checks=extracted['checks'], model_state_sha256=state)
        common.write_json(ctx['out'] / paths[2], checks)
        hashes = {name: common.sha(ctx['out'] / name) for name in paths}
        records.append(dict(scene=scene, points=len(ids), files=hashes, invalid_feature_count=checks['invalid_feature_count']))
        files.update(hashes)
        terminal.progress(index + 1, len(scenes), scene)
    need(_model_hash(ex) == state, 'source model state changed after query')
    return files, {'model_state_sha256': state, 'selection_seal_sha256': args.input_seal_sha256,
                   'scenes': records, 'query_gt_loaded': False, 'full_probability_saved': False}


def parser():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--manifest', required=True)
    p.add_argument('--manifest-sha256', required=True)
    p.add_argument('--key', required=True)
    p.add_argument('--out-dir', required=True)
    p.add_argument('--stage', required=True, choices=('smoke', 'support', 'select', 'query'))
    p.add_argument('--gpu', type=lambda value: None if value == 'none' else int(value), default=None, choices=(1, 7, None))
    p.add_argument('--seed', required=True, type=int, choices=(20261106, 20261107))
    p.add_argument('--input-dir')
    p.add_argument('--input-seal-sha256')
    return p


def execute(args, common):
    ctx = common.load_context(args)
    terminal = Terminal(ctx)
    try:
        terminal.progress(0, 0, 'initializing')
        need(ctx['stage'] == args.stage and ctx['seed'] == args.seed, 'context stage or seed mismatch')
        need((ctx['physical_gpu'] is None) == (args.stage == 'select'), 'select requires CPU; other stages require a GPU')
        runtime = _module('runtime')
        import torch
        with runtime.runtime_scope(torch, terminal, physical_gpu=ctx['physical_gpu']):
            op = _module('operators')
            if args.stage == 'select':
                files, extra = _select(ctx, args, terminal, common, op, _module('support'))
            elif args.stage == 'query':
                files, extra = _query(ctx, args, terminal, common, op)
            elif args.stage == 'support':
                files, extra = _support(ctx, terminal, common, _module('support'))
            else:
                files, extra = _smoke(ctx, terminal, common, op, _module('support'))
        need(not terminal.secondary, 'runtime restoration failure')
        if args.stage in ('select', 'query'):
            _verify_input(ctx, args, common, 'support' if args.stage == 'select' else 'select')
        common.write_json(ctx['out'] / 'runtime.json', terminal.runtime)
        common.write_json(ctx['out'] / 'cost.json', dict(terminal.cost, elapsed=time.monotonic() - terminal.started))
        if isinstance(files, dict):
            files.update({name: common.sha(ctx['out'] / name) for name in ('runtime.json', 'cost.json')})
        else:
            files.extend(['runtime.json', 'cost.json'])
        seal = common.seal_result(ctx, files, extra)
        _write_progress(ctx['out'] / 'terminal.json', dict(status='complete', stage=args.stage,
            elapsed=time.monotonic() - terminal.started, automatic_next_stage=False))
        return seal
    except BaseException as error:
        try:
            if (ctx['out'] / 'seal.json').exists():
                (ctx['out'] / 'seal.json').unlink()
            _write_progress(ctx['out'] / 'terminal.json', dict(status='failed', stage=args.stage,
                elapsed=time.monotonic() - terminal.started, error_type=type(error).__name__,
                error=str(error), traceback=traceback.format_exc(), secondary=terminal.secondary,
                automatic_next_stage=False))
        except BaseException:
            pass
        raise


def main(argv=None):
    args = parser().parse_args(argv)
    common = _module('common')
    execute(args, common)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
