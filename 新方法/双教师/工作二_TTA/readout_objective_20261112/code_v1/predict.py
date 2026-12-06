"""Stage predict: FP64 CE readouts plus the four sealed legacy controls.

The fit is inference-RNG independent, so one sealed fit directory is reused by
both prediction seeds of the same key. Every dump member is hash-checked by
common.verify_seal before any query feature is read; query labels are never
opened here. Only int16 hard labels, point ids, per-scene SHAs and a 16-point
probability head are written.
"""
import hashlib
import importlib.util
import math
import sys
import time
import traceback
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402
import core  # noqa: E402

BUNDLE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/'
              'work2_raw_four_settings_20261109/bundle_v1')
RAW = BUNDLE / 'scannetpp_raw'
LEGACY_CODE = Path('/chencen005/users/duqifei/work2_decision_repair_20261111_v2/code_v2/branches2.py')
LEGACY_NAMES = ('raw13', 'raw22', 'uniform22', 'class22')
NEW_NAMES = ('source_ce_room', 'plain_ce_room', 'source_bias_room', 'source_ce_uniform')
BRANCHES = ('source', 'zero_increment') + LEGACY_NAMES + NEW_NAMES
CHUNK = 32768
HEAD_POINTS = 16


def _legacy_branches(ctx):
    dependencies = ctx['manifest'].get('upstream_inference_dependencies', {})
    matches = [(Path(path), digest) for path, digest in dependencies.items()
               if Path(path).name == 'branches2.py'
               and 'work2_decision_repair_20261111_v2' in str(path)]
    common.need(len(matches) == 1, 'legacy branches2.py not frozen in the manifest')
    path, digest = matches[0]
    common.need(path == LEGACY_CODE, 'unexpected legacy branches2.py path')
    common.bind(path, digest)
    return common.load_module(path, '_new_predict_branches2')


def _row_sha(row):
    return hashlib.sha256(np.ascontiguousarray(row, dtype='<i2').tobytes()).hexdigest()


def _pick_dump(asset, scope, seed):
    matches = [d for d in asset['dumps']
               if d.get('scope') == scope and int(d.get('seed')) == int(seed)]
    common.need(len(matches) == 1, 'expected exactly one declared dump for scope/seed')
    return matches[0]


def _sealed(ctx, folder, expected, stage):
    common.need(folder is not None and expected is not None, 'sealed input required')
    folder = Path(folder).resolve()
    seal = common.verify_seal(folder, expected)
    common.need(seal.get('stage') == stage and seal.get('key') == ctx['key'],
                '%s seal identity' % stage)
    common.need(seal.get('inputs', {}).get('checkpoint_sha256')
                == ctx['entry']['checkpoint_sha256'], '%s checkpoint identity' % stage)
    return folder, seal


def _check_fit(ctx, folder, expected):
    folder, seal = _sealed(ctx, folder, expected, 'fit')
    common.need(seal.get('manifest_sha256') == ctx['manifest_sha256'], 'fit manifest SHA')
    common.need(seal.get('inputs', {}).get('support_seal_sha256')
                == ctx['asset']['support_seal_sha256'], 'fit support seal')
    return folder, seal


def _check_dump(ctx, folder, expected, scope, seed):
    folder, seal = _sealed(ctx, folder, expected, 'dump')
    declared = seal['extra'].get('scope') if isinstance(seal.get('extra'), dict) else None
    if declared is None:
        relative = 'dump_manifest.json'
        common.need(relative in seal['files'], 'dump scope cannot be established')
        common.need(common.sha(folder / relative) == seal['files'][relative],
                    'dump manifest changed after seal')
        declared = common.read_json(folder / relative).get('scope')
    common.need(declared == scope, 'dump scope identity')
    if 'seed' in seal:
        common.need(int(seal['seed']) == int(seed), 'dump seed identity')
    return folder, seal


def _legacy_fit(asset, seed, key, checkpoint):
    matches = []
    for item in asset['fits']:
        folder = Path(item['path']).resolve()
        seal = common.verify_seal(folder, item['seal_sha256'])
        common.need(seal.get('stage') == 'fit' and seal.get('key') == key,
                    'legacy fit identity')
        common.need(seal.get('inputs', {}).get('checkpoint_sha256') == checkpoint,
                    'legacy fit checkpoint')
        if seal.get('seed') == int(seed):
            matches.append((folder, seal, item['seal_sha256']))
    common.need(len(matches) == 1, 'expected exactly one legacy fit for seed')
    return matches[0]


def _new_prob(torch, device, entry, theta, scale, inverse, alpha, feat, p0):
    p = torch.as_tensor(np.asarray(p0), dtype=torch.float64, device=device)
    if alpha <= 0:
        return (p / p.sum(1, keepdim=True)).cpu().numpy()
    x = torch.as_tensor(np.asarray(feat), dtype=torch.float64, device=device) / float(scale)
    if bool(entry['variant']['bias_only']):
        common.need(theta.shape[0] == 1, 'bias-only theta shape')
        residual = theta[0].expand(len(x), theta.shape[1])
    else:
        common.need(theta.shape[0] == x.shape[1] + 1, 'theta shape')
        residual = x @ theta[:-1] + theta[-1]
    if entry['variant']['offset'] == 'source':
        mass = p.sum(1, keepdim=True)
        offset = torch.log(torch.clamp(p / mass, min=core.FLOOR))
    else:
        common.need(entry['variant']['offset'] == 'zero', 'unknown offset')
        offset = torch.zeros_like(p)
    q = torch.softmax(offset + float(inverse) * residual, dim=1)
    mixed = (1.0 - float(alpha)) * p + float(alpha) * q
    mixed = mixed / mixed.sum(1, keepdim=True)
    return mixed.cpu().numpy()


def _apply_new(torch, device, entry, theta, scale, inverse, alpha, feat, p0, source, valid):
    pred = source.copy()
    if alpha <= 0 or not np.any(valid):
        return pred
    rows = np.flatnonzero(valid)
    for start in range(0, len(rows), CHUNK):
        index = rows[start:start + CHUNK]
        prob = _new_prob(torch, device, entry, theta, scale, inverse, alpha,
                         feat[index], p0[index])
        pred[index] = prob.argmax(1).astype(np.int16)
    return pred


def _apply_legacy(br, entry, models, feat, p0, source, valid):
    pred = source.copy()
    selection, final = entry['selection'], entry['final']
    alpha = float(selection['alpha'])
    if alpha <= 0 or not np.any(valid):
        return pred
    common.need(final.get('kind') == 'ridge' and 'matrix' in final, 'legacy ridge final')
    matrix = final['matrix']
    common.need(matrix in models, 'legacy matrix missing')
    b = np.asarray(models[matrix], dtype=np.float64)
    common.need(b.ndim == 2, 'legacy matrix shape')
    temperature = final.get('temperature_override', selection['temperature'])
    common.need(temperature is not None and math.isfinite(float(temperature))
                and float(temperature) > 0, 'legacy temperature')
    rows = np.flatnonzero(valid)
    for start in range(0, len(rows), CHUNK):
        index = rows[start:start + CHUNK]
        scores = np.asarray(feat[index], dtype=np.float64) @ b
        prob = br.mix(p0[index], scores, temperature, alpha)
        pred[index] = prob.argmax(1).astype(np.int16)
    return pred


def _head_probs(torch, device, entry, theta, scale, inverse, alpha, feat, p0, head, valid):
    p = np.asarray(p0[head], dtype=np.float64)
    out = p / p.sum(1, keepdims=True, dtype=np.float64)
    local = valid[head]
    if alpha > 0 and np.any(local):
        out[local] = _new_prob(torch, device, entry, theta, scale, inverse, alpha,
                               feat[head][local], p0[head][local])
    return out


def run(ctx, device):
    import torch
    asset, entry = ctx['asset'], ctx['entry']
    classes, dim = int(entry['num_classes']), 256
    out = ctx['out']
    fit_dir, fit_seal = _check_fit(ctx, ctx['fit_dir'], ctx['fit_seal'])
    dump = _pick_dump(asset, ctx['scope'], ctx['seed'])
    dump_dir, dump_seal = _check_dump(ctx, dump['path'], dump['seal_sha256'],
                                      ctx['scope'], ctx['seed'])

    selection = common.read_json(fit_dir / 'selection.json')
    common.need(selection.get('query_gt_read') is False, 'fit claims query GT was read')
    results = selection['results']
    common.need(set(results) == set(NEW_NAMES), 'new branch inventory')
    with np.load(str(fit_dir / 'models.npz'), allow_pickle=False) as z:
        models = {key: np.asarray(z[key]) for key in z.files}

    br = _legacy_branches(ctx)
    legacy_dir, legacy_seal, legacy_fit_seal = _legacy_fit(
        asset, ctx['seed'], ctx['key'], entry['checkpoint_sha256'])
    variants = common.read_json(legacy_dir / 'variants.json')
    common.need(variants.get('support_seal_sha256') == asset['support_seal_sha256'],
                'legacy fit support identity')
    for name in LEGACY_NAMES:
        common.need(name in variants['results'], 'legacy variant missing: ' + name)
    with np.load(str(legacy_dir / 'models.npz'), allow_pickle=False) as z:
        legacy_models = {key: np.asarray(z[key]) for key in z.files}

    scene_records, parity = [], {}
    for index, scene in enumerate(ctx['scenes'], start=1):
        rel = 'dump/' + scene + '.npz'
        common.need(rel in dump_seal['files'], 'dump member missing: ' + scene)
        with np.load(str(dump_dir / rel), allow_pickle=False) as z:
            for key in ('feat', 'p0', 'point_id'):
                common.need(key in z.files, 'dump field missing: ' + key)
            feat = z['feat']
            p0 = z['p0']
            ids = np.asarray(z['point_id'])
        common.need(ids.dtype == np.int64
                    and np.array_equal(ids, np.arange(len(ids), dtype=np.int64)),
                    'raw point axis mismatch')
        common.need(feat.shape == (len(ids), dim) and p0.shape == (len(ids), classes),
                    'dump shape')
        valid = np.isfinite(feat).all(axis=1)
        rows = np.flatnonzero(valid)
        if len(rows):
            valid[rows] &= np.linalg.norm(np.asarray(feat[rows], dtype=np.float64),
                                          axis=1) > 0
        source = p0.argmax(1).astype(np.int16)
        pred_rows = [source, source.copy()]

        for name in LEGACY_NAMES:
            pred_rows.append(_apply_legacy(br, variants['results'][name], legacy_models,
                                           feat, p0, source, valid))
        for name in NEW_NAMES:
            entry_result = results[name]
            winner, final = entry_result['selection']['winner'], entry_result['final']
            alpha = float(winner['alpha'])
            if alpha <= 0:
                pred_rows.append(source.copy())
                continue
            common.need(name in models, 'fitted matrix missing: ' + name)
            theta = models[name]
            common.need(theta.dtype == np.float64, 'new coefficients must be FP64')
            common.need(final.get('fitted') is True and final.get('matrix') == name,
                        'final fit identity: ' + name)
            scale = float(final['scale'])
            inverse = float(winner['inverse'])
            common.need(math.isfinite(scale) and scale > 0, 'feature scale')
            common.need(math.isfinite(inverse) and inverse >= 0, 'inverse temperature')
            common.need(winner['lambda'] in core.LAMBDAS, 'selected lambda')
            expected = (1 if entry_result['variant']['bias_only'] else dim + 1)
            common.need(theta.shape == (expected, classes), 'new theta shape')
            theta_gpu = torch.as_tensor(theta, dtype=torch.float64, device=device)
            pred_rows.append(_apply_new(torch, device, entry_result, theta_gpu, scale,
                                        inverse, alpha, feat, p0, source, valid))
        pred = np.stack(pred_rows).astype(np.int16, copy=False)
        common.need(pred.shape == (len(BRANCHES), len(ids)), 'branch stack')
        common.need(np.array_equal(pred[0], pred[1]), 'source/zero increment mismatch')

        head = np.arange(min(HEAD_POINTS, len(ids)), dtype=np.int64)
        debug = np.empty((len(NEW_NAMES), len(head), classes), dtype=np.float64)
        for slot, name in enumerate(NEW_NAMES):
            record = results[name]
            winner, final = record['selection']['winner'], record['final']
            alpha = float(winner['alpha'])
            if alpha <= 0:
                p = np.asarray(p0[head], dtype=np.float64)
                debug[slot] = p / p.sum(1, keepdims=True, dtype=np.float64)
                continue
            common.need(name in models, 'fitted matrix missing: ' + name)
            theta = torch.as_tensor(models[name], dtype=torch.float64, device=device)
            scale = float(final['scale'])
            debug[slot] = _head_probs(torch, device, record, theta, scale,
                                      float(winner['inverse']), alpha, feat, p0, head, valid)

        (out / 'predictions').mkdir(parents=True, exist_ok=True)
        (out / 'debug').mkdir(parents=True, exist_ok=True)
        prediction_path = out / 'predictions' / (scene + '.npz')
        common.write_npz(prediction_path, pred=pred, point_id=ids)
        common.write_npz(out / 'debug' / (scene + '.npz'), probs=debug, rows=head,
                         branches=np.asarray(NEW_NAMES))
        legacy_rows = {name: _row_sha(pred[2 + i])
                       for i, name in enumerate(LEGACY_NAMES)}
        parity[scene] = legacy_rows
        scene_records.append(dict(scene=scene, points=int(len(ids)),
                                  invalid=int((~valid).sum()),
                                  branch_predictions=int(pred.shape[0]),
                                  sha256=common.sha(prediction_path),
                                  debug_sha256=common.sha(out / 'debug' / (scene + '.npz')),
                                  legacy_row_sha256=legacy_rows))
        common.progress(ctx, index, len(ctx['scenes']),
                        'predicted %s points=%d' % (scene, len(ids)))
        print('predicted %s points=%d invalid=%d' % (scene, len(ids), (~valid).sum()), flush=True)

    common.write_json(out / 'branches.json', dict(
        branches=list(BRANCHES), legacy_branches=list(LEGACY_NAMES),
        new_branches=list(NEW_NAMES),
        fit_seal_sha256=ctx['fit_seal'], fit_seed=fit_seal.get('seed'),
        fit_manifest_sha256=fit_seal.get('manifest_sha256'),
        legacy_fit_seal_sha256=legacy_fit_seal,
        dump_seal_sha256=dump['seal_sha256'], dump_scope=ctx['scope'],
        dump_seed=ctx['seed'], support_seal_sha256=asset['support_seal_sha256'],
        chunk_rows=CHUNK, fp64=True, head_debug_points=HEAD_POINTS,
        fit_reused_across_inference_seeds=True,
        scenes=scene_records, query_gt_loaded=False,
        full_probability_saved=False))
    common.write_json(out / 'legacy_parity.json', dict(
        note='per-scene int16 row SHA for the four sealed legacy branches; '
             'compare later against the original legacy prediction files',
        legacy_branches=list(LEGACY_NAMES), row_dtype='little-endian int16',
        legacy_fit_seal_sha256=legacy_fit_seal, scenes=parity))
    elapsed = time.time() - ctx['started']
    common.write_json(out / 'cost.json', dict(
        elapsed_seconds=elapsed, device=device, branches=len(BRANCHES),
        scenes=[dict(scene=row['scene'], sha256=row['sha256']) for row in scene_records]))
    files = ['branches.json', 'legacy_parity.json', 'cost.json']
    files += ['predictions/%s.npz' % scene for scene in ctx['scenes']]
    files += ['debug/%s.npz' % scene for scene in ctx['scenes']]
    common.seal(ctx, files, dict(
        fit_seal_sha256=ctx['fit_seal'], fit_manifest_sha256=fit_seal.get('manifest_sha256'),
        legacy_fit_seal_sha256=legacy_fit_seal,
        dump_seal_sha256=dump['seal_sha256'],
        support_seal_sha256=asset['support_seal_sha256'],
        checkpoint_sha256=entry['checkpoint_sha256'],
        query_gt_loaded=False))
    print('predict complete branches=%d scenes=%d seconds=%.1f'
          % (len(BRANCHES), len(scene_records), elapsed), flush=True)


def main():
    parser = common.parser('predict')
    parser.add_argument('--fit-dir', required=True)
    parser.add_argument('--fit-seal', required=True)
    args = parser.parse_args()
    ctx = common.build(args)
    ctx.update(fit_dir=args.fit_dir, fit_seal=args.fit_seal)
    try:
        device = common.setup_gpu()
        run(ctx, device)
    except BaseException as error:
        common.failure(ctx, error)
        raise


if __name__ == '__main__':
    main()
