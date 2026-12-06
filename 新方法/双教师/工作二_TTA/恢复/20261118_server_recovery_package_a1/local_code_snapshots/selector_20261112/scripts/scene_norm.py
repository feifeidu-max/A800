"""Per-scene score normalisation before fusion.

Every variant below uses only unlabelled query-side score statistics of the scene
being predicted (transductive, but no query labels and no cross-scene information).
The support-side temperatures are fitted after applying the same operator to each
held-out parent, so the calibration matches the deployed transform.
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
    spec = importlib.util.spec_from_file_location('_sn_fio_' + dataset,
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


def zscore(scores, eps=1e-8):
    mean = scores.mean(axis=0, keepdims=True)
    std = scores.std(axis=0, keepdims=True)
    return (scores - mean) / np.maximum(std, eps)


def rank_norm(scores):
    order = np.argsort(np.argsort(scores, axis=0), axis=0).astype(np.float64)
    return order / max(len(scores) - 1, 1)


def centered(scores):
    return scores - scores.mean(axis=0, keepdims=True)


TRANSFORMS = {'none': lambda s: s, 'zscore': zscore, 'rank': rank_norm,
              'centered': centered}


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
    oof = core.oof(x, y, groups, classes, 'class_room', groups)
    lam, alpha = 0.1 if dataset == 'scpp' else 0.01, 0.8 if dataset == 'scpp' else 0.4
    raw_scores = oof[lam]
    query_scenes = json.loads(lists.read_text(encoding='utf-8'))['datasets'][dataset][scope]
    label_name = 'segment200.npy' if dataset == 'sc200' else 'segment.npy'
    report = {'key': key, 'scope': scope, 'lambda': lam, 'alpha': alpha, 'branches': {}}
    temps = {}
    for name, fn in TRANSFORMS.items():
        normalized = fn(raw_scores)
        temps[name] = core.fit_temperature(normalized, y, w_eval)['temperature']
        report['branches'][name] = {'temperature': temps[name],
                                    'matrix': None,
                                    'confusion': np.zeros((classes, classes), dtype=np.int64)}
    gram, rhs, trace = core.system(x, y, groups, classes, 'class_room')
    matrix = core.solve(gram, rhs, trace, lam)[0]
    for scene in query_scenes:
        with np.load(str(dump_dir / 'dump' / (scene + '.npz')), allow_pickle=False) as z:
            feat = np.asarray(z['feat'], dtype=np.float64)
            p0q = np.asarray(z['p0'], dtype=np.float64)
        gt_path = Path(entry['data_root']) / 'val' / scene / label_name
        labels = fio.mask_raw_labels(np.load(io.BytesIO(gt_path.read_bytes()), allow_pickle=False),
                                     range(classes), fio.RAW_CLASS_IDS)
        valid = labels >= 0
        scores = feat @ matrix
        for name, fn in TRANSFORMS.items():
            prob = core.mix(p0q, fn(scores), temps[name], alpha)
            pred = prob.argmax(1)
            flat = labels[valid].astype(np.int64) * classes + pred[valid].astype(np.int64)
            report['branches'][name]['confusion'] += np.bincount(
                flat, minlength=classes * classes).reshape(classes, classes)
        del feat, p0q, labels
        print('scored', scene, flush=True)
    for name in TRANSFORMS:
        cm = report['branches'][name].pop('confusion')
        base, novel, hm = summarize(cm, num_base)
        report['branches'][name].update({'base': base, 'novel': novel, 'hm': hm})
        print('RESULT %-9s B=%7.3f N=%7.3f HM=%7.3f' % (name, base, novel, hm), flush=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write(bytes([10]).decode())


if __name__ == '__main__':
    main()
