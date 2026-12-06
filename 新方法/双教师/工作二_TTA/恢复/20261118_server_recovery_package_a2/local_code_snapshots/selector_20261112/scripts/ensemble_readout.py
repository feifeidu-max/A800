"""Readout ensembling instead of selection.

We proved that selecting (weight rule, lambda, alpha) from support evidence is
unreliable. This script tests the opposite extreme: average the readout
distributions over several pre-declared systems, then choose only the fusion
weight alpha from the support out-of-fold NLL. Query GT is used only for the
final scoring of each fixed branch.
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
ENSEMBLES = {
    'ens_all9': tuple((rule, lam) for rule in ('uniform', 'class', 'class_room')
                      for lam in (0.01, 0.1, 1.0)),
    'ens_balanced4': tuple((rule, lam) for rule in ('class', 'class_room')
                           for lam in (0.01, 0.1)),
}


def feature_io(dataset):
    base = BUNDLE / 'joint_inference' if dataset == 'sc200' else RAW
    spec = importlib.util.spec_from_file_location('_ens_fio_' + dataset,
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


def rms(x, w):
    return float(np.sqrt(np.sum(w * np.sum(x * x, axis=1)) / x.shape[1]))


def main():
    key, bank_dir, feat_dir, lists, dump_dir, output = (sys.argv[1], Path(sys.argv[2]),
                                                        Path(sys.argv[3]), Path(sys.argv[4]),
                                                        Path(sys.argv[5]), Path(sys.argv[6]))
    scope = sys.argv[7] if len(sys.argv) > 7 else 'd12'
    if output.exists():
        raise RuntimeError('refuse existing output')
    dataset = key.split('_')[0]
    fio = feature_io(dataset)
    ledger = json.loads(Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/'
                             'work2_raw_four_settings_20261109/plans_v1/source_ledger.json').read_text())
    entry = ledger['entries'][key]
    classes, num_base = entry['num_classes'], entry['num_base']
    with np.load(str(bank_dir / 'bank.npz'), allow_pickle=False) as bank:
        bank_scene = np.asarray(bank['scene']).astype(str)
        bank_pid = np.asarray(bank['point_id'])
        y = np.asarray(bank['label'], dtype=np.int64)
        groups = np.asarray(bank['room'])
        p0_support = np.asarray(bank['p0'], dtype=np.float64)
        feat_support = np.asarray(bank['feat'], dtype=np.float64)
    w_eval = core.weights(y, groups, classes, 'class_room')
    w_rule = {rule: core.weights(y, groups, classes, rule)
              for rule in ('uniform', 'class', 'class_room')}
    scaled, oof, temp = {}, {}, {}
    for rule in w_rule:
        scaled[rule] = feat_support / rms(feat_support, w_rule[rule])
        oof[rule] = core.oof(scaled[rule], y, groups, classes, rule, groups)
        for lam in core.LAMBDAS:
            temp[(rule, lam)] = core.fit_temperature(oof[rule][lam], y, w_eval)['temperature']
    query_scenes = json.loads(lists.read_text(encoding='utf-8'))['datasets'][dataset][scope]
    label_name = 'segment200.npy' if dataset == 'sc200' else 'segment.npy'
    report = {'key': key, 'scope': scope, 'branches': {}, 'members': {}}
    prepared = {}
    for name, members in list(ENSEMBLES.items()) + [('single_best', None)]:
        if members is None:
            candidates = []
            for rule in w_rule:
                for lam in core.LAMBDAS:
                    for alpha in core.A22:
                        prob = (p0_support if alpha == 0 else
                                core.mix(p0_support, oof[rule][lam], temp[(rule, lam)], alpha))
                        candidates.append({'rule': rule, 'lambda': lam, 'alpha': alpha,
                                           'nll': core.nll(prob, y, w_eval),
                                           'temperature': temp[(rule, lam)]})
            best = min(candidates, key=lambda r: (r['nll'], r['alpha']))
            prepared[name] = {'kind': 'single', 'rule': best['rule'], 'lambda': best['lambda'],
                              'alpha': best['alpha'], 'temperature': best['temperature']}
        else:
            dists = [core.distribution(oof[rule][lam], temp[(rule, lam)]) for (rule, lam) in members]
            mean_dist = np.mean(dists, axis=0)
            best_alpha, best_nll = 0.0, core.nll(p0_support, y, w_eval)
            for alpha in core.A22[1:]:
                prob = core.mix(p0_support, np.log(np.maximum(mean_dist, 1e-300)), 1.0, alpha)
                value = core.nll(prob, y, w_eval)
                if value < best_nll - 1e-12:
                    best_alpha, best_nll = alpha, value
            member_matrices = []
            for (rule, lam) in members:
                gram, rhs, trace = core.system(scaled[rule], y, groups, classes, rule)
                member_matrices.append(core.solve(gram, rhs, trace, lam)[0])
            prepared[name] = {'kind': 'ensemble',
                              'members': [[r, l] for r, l in members],
                              'temperatures': [temp[(r, l)] for (r, l) in members],
                              'rules': [r for (r, l) in members],
                              'matrices': member_matrices,
                              'alpha': best_alpha, 'nll': best_nll}
        report['members'][name] = prepared[name]
        print('%s prepared: %s' % (name, prepared[name]), flush=True)
    matrices = {}
    for name, info in prepared.items():
        if info['alpha'] <= 0:
            matrices[name] = None
            continue
        matrices[name] = np.zeros((classes, classes), dtype=np.int64)
        if info['kind'] == 'single':
            gram, rhs, trace = core.system(scaled[info['rule']], y, groups, classes, info['rule'])
            info['matrix'] = core.solve(gram, rhs, trace, info['lambda'])[0]
    for scene in query_scenes:
        with np.load(str(dump_dir / 'dump' / (scene + '.npz')), allow_pickle=False) as z:
            p0 = np.asarray(z['p0'], dtype=np.float64)
            feat = np.asarray(z['feat'], dtype=np.float64)
        gt_path = Path(entry['data_root']) / 'val' / scene / label_name
        labels = fio.mask_raw_labels(np.load(io.BytesIO(gt_path.read_bytes()), allow_pickle=False),
                                     range(classes), fio.RAW_CLASS_IDS)
        valid = labels >= 0
        query_scaled = {rule: feat / rms(feat_support, w_rule[rule]) for rule in w_rule}
        for name, info in prepared.items():
            if info['alpha'] <= 0:
                continue
            if info['kind'] == 'single':
                prob = core.mix(p0, query_scaled[info['rule']] @ info['matrix'],
                                info['temperature'], info['alpha'])
            else:
                dists = [core.distribution(query_scaled[rule] @ matrix, temperature)
                         for rule, matrix, temperature in zip(info['rules'],
                                                              info['matrices'],
                                                              info['temperatures'])]
                mean_dist = np.mean(dists, axis=0)
                prob = core.mix(p0, np.log(np.maximum(mean_dist, 1e-300)), 1.0, info['alpha'])
            pred = prob.argmax(1)
            flat = labels[valid].astype(np.int64) * classes + pred[valid].astype(np.int64)
            matrices[name] += np.bincount(flat, minlength=classes * classes).reshape(classes, classes)
        del p0, feat, labels
        print('scored', scene, flush=True)
    for name in prepared:
        cm = matrices.get(name)
        if cm is None or not cm.sum():
            report['branches'][name] = {'hm': 0.0, 'note': 'alpha=0'}
            print('RESULT %-16s (alpha=0)' % name, flush=True)
            continue
        base, novel, hm = summarize(cm, num_base)
        report['branches'][name] = {'base': base, 'novel': novel, 'hm': hm}
        print('RESULT %-16s B=%7.3f N=%7.3f HM=%7.3f' % (name, base, novel, hm), flush=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write(bytes([10]).decode())


if __name__ == '__main__':
    main()
