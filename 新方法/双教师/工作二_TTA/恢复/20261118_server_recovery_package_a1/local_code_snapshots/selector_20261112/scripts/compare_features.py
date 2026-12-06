"""Compare readout on final-256 features vs final+early multi-scale features.

Same support rows, same physical-parent LOO, same candidate grid (3 weight rules x
3 lambda x 7 alpha), same temperature rule and same source-probability mixing.
Only the feature block differs. Query GT is opened once, after each branch is fixed.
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
RULES = ('uniform', 'class', 'class_room')


def feature_io(dataset):
    base = BUNDLE / 'joint_inference' if dataset == 'sc200' else RAW
    spec = importlib.util.spec_from_file_location('_ms_fio_eval_' + dataset,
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
    key, bank_dir, feat_dir, lists, dump_dir, output = (
        sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]),
        Path(sys.argv[5]), Path(sys.argv[6]))
    query_feat_dir = Path(sys.argv[7]) if len(sys.argv) > 7 else feat_dir
    scope = sys.argv[8] if len(sys.argv) > 8 else 'd12'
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

    def load(split, scene):
        root = feat_dir if split == 'train' else query_feat_dir
        with np.load(str(root / (split + '_' + scene + '.npz')), allow_pickle=False) as z:
            return (np.asarray(z['final'], dtype=np.float64),
                    np.asarray(z['early'], dtype=np.float64))

    early_dim = None
    support_final = np.zeros((len(y), 256), dtype=np.float64)
    for scene in np.unique(bank_scene):
        rows = np.flatnonzero(bank_scene == scene)
        final, early = load('train', scene)
        support_final[rows] = final[bank_pid[rows]]
        if early_dim is None:
            early_dim = early.shape[1]
            support_early = np.zeros((len(y), early_dim), dtype=np.float64)
        support_early[rows] = early[bank_pid[rows]]
    x_all = np.concatenate([support_final, support_early], axis=1)
    del support_final, support_early

    query_scenes = json.loads(lists.read_text(encoding='utf-8'))['datasets'][dataset][scope]
    label_name = 'segment200.npy' if dataset == 'sc200' else 'segment.npy'
    w_eval = core.weights(y, groups, classes, 'class_room')
    blocks_all = {'final_only': [(0, 256)],
                  'final_plus_early': [(0, 256), (256, 256 + early_dim)],
                  'early_only': [(256, 256 + early_dim)]}
    report = {'key': key, 'scope': scope, 'classes': classes, 'num_base': num_base,
              'support_points': int(len(y)), 'folds': int(len(np.unique(groups))),
              'early_dim': int(early_dim), 'query_scenes': query_scenes, 'branches': {}}
    w_rule = {rule: core.weights(y, groups, classes, rule) for rule in RULES}
    prepared = {}
    for name, blocks in blocks_all.items():
        scaled = {}
        for rule in RULES:
            scaled[rule] = np.concatenate([x_all[:, a:b] / rms(x_all[:, a:b], w_rule[rule])
                                           for (a, b) in blocks], axis=1)
        candidates = []
        for rule in RULES:
            oof = core.oof(scaled[rule], y, groups, classes, rule, groups)
            for lam in core.LAMBDAS:
                temp = core.fit_temperature(oof[lam], y, w_eval)['temperature']
                for alpha in core.A22:
                    prob = p0_support if alpha == 0 else core.mix(p0_support, oof[lam], temp, alpha)
                    candidates.append({'rule': rule, 'lambda': lam, 'temperature': temp,
                                       'alpha': alpha, 'nll': core.nll(prob, y, w_eval)})
        best = min(candidates, key=lambda r: (r['nll'], r['alpha']))
        matrix = None
        if best['alpha'] > 0:
            rule = best['rule']
            gram, rhs, trace = core.system(scaled[rule], y, groups, classes, rule)
            matrix, _, _ = core.solve(gram, rhs, trace, best['lambda'])
        prepared[name] = {'blocks': blocks, 'selection': best, 'matrix': matrix}
        report['branches'][name] = {'selected': best, 'base': 0.0, 'novel': 0.0, 'hm': 0.0}
        print('selected %-18s rule=%-10s lam=%-5s a=%-4.2f'
              % (name, best['rule'], best['lambda'], best['alpha']), flush=True)
    counts = {name: np.zeros((classes, classes), dtype=np.int64) for name in prepared}
    for scene in query_scenes:
        final, early = load('val', scene)
        q_all = np.concatenate([final, early], axis=1)
        del final, early
        with np.load(str(dump_dir / 'dump' / (scene + '.npz')), allow_pickle=False) as z:
            p0 = np.asarray(z['p0'], dtype=np.float64)
        gt_path = Path(entry['data_root']) / 'val' / scene / label_name
        labels = fio.mask_raw_labels(np.load(io.BytesIO(gt_path.read_bytes()), allow_pickle=False),
                                     range(classes), fio.RAW_CLASS_IDS)
        valid = labels >= 0
        for name, info in prepared.items():
            if info['matrix'] is None:
                continue
            rule = info['selection']['rule']
            feat = np.concatenate([q_all[:, a:b] / rms(x_all[:, a:b], w_rule[rule])
                                   for (a, b) in info['blocks']], axis=1)
            prob = core.mix(p0, feat @ info['matrix'], info['selection']['temperature'],
                            info['selection']['alpha'])
            pred = prob.argmax(1)
            flat = labels[valid].astype(np.int64) * classes + pred[valid].astype(np.int64)
            counts[name] += np.bincount(flat, minlength=classes * classes).reshape(classes, classes)
        del q_all, p0, labels
        print('scored', scene, flush=True)
    for name in prepared:
        cm = counts[name]
        base, novel, hm = summarize(cm, num_base) if cm.sum() else (0.0, 0.0, 0.0)
        report['branches'][name].update({'base': base, 'novel': novel, 'hm': hm})
        print('RESULT %-18s B=%7.3f N=%7.3f HM=%7.3f' % (name, base, novel, hm), flush=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write(bytes([10]).decode())


if __name__ == '__main__':
    main()
