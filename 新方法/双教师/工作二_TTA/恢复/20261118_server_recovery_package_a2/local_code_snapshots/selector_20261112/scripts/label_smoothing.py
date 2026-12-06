"""Ridge readout with smoothed targets: Y_eps = (1-eps) onehot + eps/C.

Same closed form, same folds, same candidate grid; only the regression target
changes. Tests whether the one-hot target is over-confident for HM.
"""
import importlib.util
import io
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / 'code_v1'))
import numpy as np
import core

BUNDLE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/'
              'work2_raw_four_settings_20261109/bundle_v1')
RAW = BUNDLE / 'scannetpp_raw'
EPS = (0.0, 0.05, 0.1, 0.2, 0.3)


def feature_io(dataset):
    base = BUNDLE / 'joint_inference' if dataset == 'sc200' else RAW
    spec = importlib.util.spec_from_file_location('_ls_fio_' + dataset,
                                                  str(base / 'feature_io.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def summarize(cm, num_base):
    tp = np.diag(cm).astype(np.float64)
    union = cm.sum(0, dtype=np.float64) + cm.sum(1, dtype=np.float64) - tp
    iou = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0)
    base = float(iou[:num_base].mean() * 100)
    novel = float(iou[num_base:].mean() * 100)
    hm = 2 * base * novel / (base + novel) if base + novel else 0.0
    return base, novel, hm


def targets(y, classes, eps):
    out = np.full((len(y), classes), eps / classes, dtype=np.float64)
    out[np.arange(len(y)), y] += (1.0 - eps)
    return out


def oof_smoothed(x, y, groups, classes, folds, eps, lambdas=core.LAMBDAS):
    split = np.asarray(folds)
    scores = {lam: np.empty((len(x), classes), dtype=np.float64) for lam in lambdas}
    for fold in np.unique(split):
        keep = split != fold
        w = core.weights(y[keep], groups[keep], classes, 'class_room')
        gram = x[keep].T @ (x[keep] * w[:, None])
        rhs = x[keep].T @ (targets(y[keep], classes, eps) * w[:, None])
        trace = float(np.trace(gram))
        held = np.flatnonzero(~keep)
        for lam in lambdas:
            b, _, _ = core.solve(gram, rhs, trace, lam)
            scores[lam][held] = x[held] @ b
    return scores


def main():
    key, bank_dir, dump_dir, lists, output = (sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]),
                                              Path(sys.argv[4]), Path(sys.argv[5]))
    scope = sys.argv[6] if len(sys.argv) > 6 else 'd12'
    if output.exists():
        raise RuntimeError('refuse existing output')
    dataset = key.split('_')[0]
    fio = feature_io(dataset)
    ledger = json.loads(Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/'
                             'work2_raw_four_settings_20261109/plans_v1/source_ledger.json').read_text())
    entry = ledger['entries'][key]
    classes, num_base = entry['num_classes'], entry['num_base']
    with np.load(str(bank_dir / 'bank.npz'), allow_pickle=False) as bank:
        x = np.asarray(bank['feat'], dtype=np.float64)
        y = np.asarray(bank['label'], dtype=np.int64)
        groups = np.asarray(bank['room'])
        p0 = np.asarray(bank['p0'], dtype=np.float64)
    w_eval = core.weights(y, groups, classes, 'class_room')
    query_scenes = json.loads(lists.read_text(encoding='utf-8'))['datasets'][dataset][scope]
    label_name = 'segment200.npy' if dataset == 'sc200' else 'segment.npy'
    report = {'key': key, 'scope': scope, 'epsilons': list(EPS), 'branches': {}}
    for eps in EPS:
        scores = oof_smoothed(x, y, groups, classes, groups, eps)
        candidates = []
        for lam in core.LAMBDAS:
            temp = core.fit_temperature(scores[lam], y, w_eval)['temperature']
            for alpha in core.A22:
                prob = p0 if alpha == 0 else core.mix(p0, scores[lam], temp, alpha)
                candidates.append({'lambda': lam, 'temperature': temp, 'alpha': alpha,
                                   'nll': core.nll(prob, y, w_eval)})
        best = min(candidates, key=lambda r: (r['nll'], r['alpha']))
        cm = np.zeros((classes, classes), dtype=np.int64)
        if best['alpha'] > 0:
            w = core.weights(y, groups, classes, 'class_room')
            gram = x.T @ (x * w[:, None])
            rhs = x.T @ (targets(y, classes, eps) * w[:, None])
            trace = float(np.trace(gram))
            matrix = core.solve(gram, rhs, trace, best['lambda'])[0]
            for scene in query_scenes:
                with np.load(str(dump_dir / 'dump' / (scene + '.npz')), allow_pickle=False) as z:
                    feat = np.asarray(z['feat'], dtype=np.float64)
                    p0q = np.asarray(z['p0'], dtype=np.float64)
                gt_path = Path(entry['data_root']) / 'val' / scene / label_name
                labels = fio.mask_raw_labels(np.load(io.BytesIO(gt_path.read_bytes()),
                                                     allow_pickle=False),
                                             range(classes), fio.RAW_CLASS_IDS)
                valid = labels >= 0
                prob = core.mix(p0q, feat @ matrix, best['temperature'], best['alpha'])
                pred = prob.argmax(1)
                flat = labels[valid].astype(np.int64) * classes + pred[valid].astype(np.int64)
                cm += np.bincount(flat, minlength=classes * classes).reshape(classes, classes)
                del feat, p0q, labels
        base, novel, hm = summarize(cm, num_base) if cm.sum() else (0.0, 0.0, 0.0)
        report['branches'][str(eps)] = {'selected': best, 'base': base, 'novel': novel, 'hm': hm}
        print('eps=%.2f lam=%-5s a=%-4.2f  B=%7.3f N=%7.3f HM=%7.3f'
              % (eps, best['lambda'], best['alpha'], base, novel, hm), flush=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write(bytes([10]).decode())


if __name__ == '__main__':
    main()
