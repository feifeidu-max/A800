"""Compose the three representation blocks on reg1 and test additivity.

Blocks: frozen final features (256), early-stage features (32, full resolution),
source log-probabilities (C). Every combination is fitted with the same ridge /
temperature / fusion rule and scored on the same scenes. Query GT is only used for
the final scoring of each fixed variant.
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
VARIANTS = {
    'F': ('f',),
    'F+E': ('f', 'e'),
    'F+L': ('f', 'l'),
    'F+E+L': ('f', 'e', 'l'),
}


def feature_io(dataset):
    base = BUNDLE / 'joint_inference' if dataset == 'sc200' else RAW
    spec = importlib.util.spec_from_file_location('_cb_fio_' + dataset,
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


def logp(prob, floor=1e-12):
    p = np.asarray(prob, dtype=np.float64)
    p = p / p.sum(1, keepdims=True)
    return np.log(np.maximum(p, floor))


def rms(x, w):
    return float(np.sqrt(np.sum(w * np.sum(x * x, axis=1)) / x.shape[1]))


def main():
    bank_dir, feat_dir = Path(sys.argv[1]), Path(sys.argv[2])
    val_feat_dir, dump_dir = Path(sys.argv[3]), Path(sys.argv[4])
    lists, output = Path(sys.argv[5]), Path(sys.argv[6])
    scope = sys.argv[7] if len(sys.argv) > 7 else 'c24'
    if output.exists():
        raise RuntimeError('refuse existing output')
    dataset, key = 'scpp', 'scpp_k5_r1'
    fio = feature_io(dataset)
    ledger = json.loads(Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/'
                             'work2_raw_four_settings_20261109/plans_v1/source_ledger.json').read_text())
    entry = ledger['entries'][key]
    classes, num_base = entry['num_classes'], entry['num_base']
    with np.load(str(bank_dir / 'bank.npz'), allow_pickle=False) as bank:
        bank_scene = np.asarray(bank['scene']).astype(str)
        bank_pid = np.asarray(bank['point_id'])
        x = np.asarray(bank['feat'], dtype=np.float64)
        y = np.asarray(bank['label'], dtype=np.int64)
        groups = np.asarray(bank['room'])
        p0 = np.asarray(bank['p0'], dtype=np.float64)
    early = np.zeros((len(y), 32), dtype=np.float64)
    for scene in np.unique(bank_scene):
        rows = np.flatnonzero(bank_scene == scene)
        with np.load(str(feat_dir / ('train_' + scene + '.npz')), allow_pickle=False) as z:
            block = np.asarray(z['early'], dtype=np.float64)
        early[rows] = block[bank_pid[rows]]
    w_eval = core.weights(y, groups, classes, 'class_room')
    query_scenes = json.loads(lists.read_text(encoding='utf-8'))['datasets'][dataset][scope]
    report = {'scope': scope, 'variants': list(VARIANTS), 'results': {}}
    for name, blocks in VARIANTS.items():
        w = core.weights(y, groups, classes, 'class_room')
        pieces, scales = [], {}
        for token in blocks:
            source = {'f': x, 'e': early, 'l': logp(p0)}[token]
            scale = rms(source, w)
            scales[token] = scale
            pieces.append(source / scale)
        xs = np.concatenate(pieces, axis=1)
        oof = core.oof(xs, y, groups, classes, 'class_room', groups,
                      lambdas=(0.01, 0.1, 1.0, 10.0))
        candidates = []
        for lam in (0.01, 0.1, 1.0, 10.0):
            temp = core.fit_temperature(oof[lam], y, w_eval)['temperature']
            for alpha in core.A22:
                prob = p0 if alpha == 0 else core.mix(p0, oof[lam], temp, alpha)
                candidates.append({'lambda': lam, 'temperature': temp, 'alpha': alpha,
                                   'nll': core.nll(prob, y, w_eval)})
        best = min(candidates, key=lambda r: (r['nll'], r['alpha']))
        cm = np.zeros((classes, classes), dtype=np.int64)
        if best['alpha'] > 0:
            gram, rhs, trace = core.system(xs, y, groups, classes, 'class_room')
            matrix = core.solve(gram, rhs, trace, best['lambda'])[0]
            for scene in query_scenes:
                with np.load(str(val_feat_dir / ('val_' + scene + '.npz')), allow_pickle=False) as z:
                    fv = np.asarray(z['final'], dtype=np.float64)
                    ev = np.asarray(z['early'], dtype=np.float64)
                with np.load(str(dump_dir / (scene + '.npz')), allow_pickle=False) as z:
                    p0q = np.asarray(z['p0'], dtype=np.float64)
                pieces = []
                for token in blocks:
                    source = {'f': fv, 'e': ev, 'l': logp(p0q)}[token]
                    pieces.append(source / scales[token])
                qs = np.concatenate(pieces, axis=1) if len(pieces) > 1 else pieces[0]
                prob = core.mix(p0q, qs @ matrix, best['temperature'], best['alpha'])
                pred = prob.argmax(1)
                gt_path = Path(entry['data_root']) / 'val' / scene / 'segment.npy'
                labels = fio.mask_raw_labels(np.load(io.BytesIO(gt_path.read_bytes()),
                                                     allow_pickle=False),
                                             range(classes), fio.RAW_CLASS_IDS)
                valid = labels >= 0
                flat = labels[valid].astype(np.int64) * classes + pred[valid].astype(np.int64)
                cm += np.bincount(flat, minlength=classes * classes).reshape(classes, classes)
                del fv, ev, p0q, labels
        base, novel, hm = summarize(cm, num_base)
        report['results'][name] = {'dim': int(xs.shape[1]), 'selected': best,
                                   'base': base, 'novel': novel, 'hm': hm}
        print('%-8s dim=%3d lam=%-6s a=%-4.2f  B=%7.3f N=%7.3f HM=%7.3f'
              % (name, xs.shape[1], best['lambda'], best['alpha'], base, novel, hm), flush=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write(bytes([10]).decode())


if __name__ == '__main__':
    main()
