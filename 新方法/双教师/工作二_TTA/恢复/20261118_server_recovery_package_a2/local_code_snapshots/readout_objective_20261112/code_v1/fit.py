"""Fit source-offset and matched CE control heads with physical-parent LOO."""
import sys
import time
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import numpy as np
import common
import core

VARIANTS = (
    {'name': 'source_ce_room', 'offset': 'source', 'bias_only': False, 'weight': 'class_room'},
    {'name': 'plain_ce_room', 'offset': 'zero', 'bias_only': False, 'weight': 'class_room'},
    {'name': 'source_bias_room', 'offset': 'source', 'bias_only': True, 'weight': 'class_room'},
    {'name': 'source_ce_uniform', 'offset': 'source', 'bias_only': False, 'weight': 'uniform'},
)


def run(ctx, device):
    asset = ctx['asset']
    folder = Path(asset['support_dir'])
    support_seal = common.verify_seal(folder, asset['support_seal_sha256'])
    common.need(support_seal['key'] == ctx['key'] and support_seal['stage'] == 'support', 'support identity')
    common.need(support_seal['inputs']['checkpoint_sha256'] == ctx['entry']['checkpoint_sha256'], 'checkpoint identity')
    with np.load(str(folder / 'bank.npz'), allow_pickle=False) as bank:
        x = np.asarray(bank['feat'], dtype=np.float64)
        y = np.asarray(bank['label'], dtype=np.int64)
        groups = np.asarray(bank['room'])
        p0 = np.asarray(bank['p0'], dtype=np.float64)
    classes = ctx['entry']['num_classes']
    common.need(x.shape == (len(y), 256) and p0.shape == (len(y), classes), 'support shape')
    common.need(ctx['entry']['shot'] == 5, 'this first protocol is fixed 5-shot')
    folds = np.unique(groups)
    protocol = common.read_json(common.ROOT / 'plans_v1/protocol.json')
    common.need(protocol['variants'] == list(VARIANTS) and tuple(protocol['lambdas']) == core.LAMBDAS
                and tuple(protocol['alpha_grid']) == core.ALPHAS, 'protocol/code mismatch')
    for fold in folds:
        common.need(len(np.unique(y[groups != fold])) == classes, 'held-out parent removes a class')
    evaluations = core.weights(y, groups, classes, 'class_room')
    logp = core.source_offset(p0)
    need_total = len(VARIANTS) * (len(folds) * len(core.LAMBDAS) + 1)
    done = 0
    all_models, all_scores, results, optimization = {}, {}, {}, {}
    common.progress(ctx, done, need_total, 'support loaded; start physical-parent LOO')
    for variant in VARIANTS:
        name = variant['name']
        offset = logp if variant['offset'] == 'source' else np.zeros_like(logp)
        scores = {lam: np.empty_like(p0) for lam in core.LAMBDAS}
        records = []
        for fold_index, fold in enumerate(folds):
            keep = groups != fold
            held = np.flatnonzero(~keep)
            w = core.weights(y[keep], groups[keep], classes, variant['weight'])
            z, scale = core.design(x[keep], w, variant['bias_only'])
            zh, _ = core.design(x[held], w, variant['bias_only'], scale=scale)
            initial = None
            for lam in sorted(core.LAMBDAS, reverse=True):
                theta, info = core.fit(z, offset[keep], y[keep], w, lam, initial=initial, device=device)
                initial = theta
                scores[lam][held] = zh @ theta
                info.update({'fold': str(fold), 'scale': scale, 'train': int(keep.sum()), 'held': len(held)})
                records.append(info)
                done += 1
                common.progress(ctx, done, need_total, '%s fold %d/%d lambda %.3g' % (name, fold_index + 1, len(folds), lam))
                print('fit %s fold=%d/%d lambda=%.3g grad=%.2e sec=%.2f' % (
                    name, fold_index + 1, len(folds), lam, info['gradient_inf'], info['elapsed_seconds']), flush=True)
        selection = core.select(p0, offset, scores, y, evaluations)
        winner = selection['winner']
        final = {'fitted': False, 'scale': None, 'matrix': None}
        if winner['alpha'] > 0:
            w = core.weights(y, groups, classes, variant['weight'])
            z, scale = core.design(x, w, variant['bias_only'])
            theta, info = core.fit(z, offset, y, w, winner['lambda'], device=device)
            all_models[name] = theta
            final = {'fitted': True, 'scale': scale, 'matrix': name, 'optimization': info}
        for lam in core.LAMBDAS:
            all_scores[name + '_lambda_' + str(lam)] = scores[lam]
        optimization[name] = records
        results[name] = {'variant': variant, 'selection': selection, 'final': final}
        done += 1
        common.progress(ctx, done, need_total, name + ' selected and full-support refit complete')
    elapsed = time.time() - ctx['started']
    common.write_npz(ctx['out'] / 'models.npz', **all_models)
    common.write_npz(ctx['out'] / 'oof_scores.npz', **all_scores, labels=y, groups=groups)
    common.write_json(ctx['out'] / 'selection.json', {'results': results, 'folds': len(folds),
                      'support_points': len(y), 'query_gt_read': False,
                      'p0_floor_count': int(np.sum(p0 / p0.sum(1, keepdims=True) < core.FLOOR)),
                      'fitting_is_inference_rng_independent': True})
    common.write_json(ctx['out'] / 'optimization.json', optimization)
    common.write_json(ctx['out'] / 'cost.json', {'seconds': elapsed, 'device': device, 'fits': done,
                       'source_model_loaded': False})
    common.seal(ctx, ['models.npz', 'oof_scores.npz', 'selection.json', 'optimization.json', 'cost.json'],
                {'support_seal_sha256': asset['support_seal_sha256'],
                 'checkpoint_sha256': ctx['entry']['checkpoint_sha256']})
    print('fit complete %s seconds=%.1f' % (ctx['key'], elapsed), flush=True)


def main():
    args = common.parser('fit').parse_args()
    ctx = common.build(args)
    try:
        device = common.setup_gpu()
        run(ctx, device)
    except BaseException as error:
        common.failure(ctx, error)
        raise


if __name__ == '__main__':
    main()
