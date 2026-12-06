"""Score full-validation reconstruction variants against the sealed raw branch."""
import argparse
import importlib.util
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
import numpy as np

BUNDLE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/'
              'work2_raw_four_settings_20261109/bundle_v1')
LEDGER = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/'
              'work2_raw_four_settings_20261109/plans_v1/source_ledger.json')
SEALED = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/'
              'work2_raw_four_settings_20261109/runs/scpp_k{shot}_r%s_query_s20261106_a1/predictions')
CLASSES, NUM_BASE = 30, 12


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pred-dir', required=True)
    parser.add_argument('--registration', default='1')
    parser.add_argument('--shot', default='5', choices=('1', '5'))
    parser.add_argument('--out', required=True)
    parser.add_argument('--exclude', default='')
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise RuntimeError('refuse existing output')
    spec = importlib.util.spec_from_file_location(
        '_fv_fio', str(BUNDLE / 'scannetpp_raw' / 'feature_io.py'))
    fio = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fio)
    ledger = json.loads(LEDGER.read_text(encoding='utf-8'))
    root = Path(ledger['entries']['scpp_k%s_r%s' % (args.shot, args.registration)]['data_root'])
    sealed_dir = Path(str(SEALED).format(shot=args.shot) % args.registration)
    files = sorted(Path(args.pred_dir).glob('*.npz'))
    excluded = {s.strip() for s in args.exclude.split(',') if s.strip()}
    if excluded:
        files = [f for f in files if f.stem not in excluded]
    cms, agree, keys = {}, {}, None
    for path in files:
        scene = path.stem
        with np.load(str(path), allow_pickle=False) as z:
            arrays = {k: np.asarray(z[k]) for k in z.files}
        with np.load(str(sealed_dir / (scene + '.npz')), allow_pickle=False) as z:
            sealed = np.asarray(z['pred'])[2]
        if keys is None:
            keys = sorted(arrays)
            cms = {k: np.zeros((CLASSES, CLASSES), dtype=np.int64) for k in keys}
            cms['sealed_raw'] = np.zeros((CLASSES, CLASSES), dtype=np.int64)
            agree = {k: [] for k in keys}
        raw = np.load(root / 'val' / scene / 'segment.npy', allow_pickle=False)
        labels = fio.mask_raw_labels(raw, range(CLASSES), fio.RAW_CLASS_IDS)
        valid = labels >= 0
        if len(sealed) != len(labels):
            raise RuntimeError('sealed length mismatch %s' % scene)
        flat = labels[valid].astype(np.int64) * CLASSES + sealed[valid].astype(np.int64)
        cms['sealed_raw'] += np.bincount(flat, minlength=CLASSES ** 2).reshape(CLASSES, CLASSES)
        for k in keys:
            pred = arrays[k]
            if len(pred) != len(labels):
                raise RuntimeError('length mismatch %s %s' % (scene, k))
            flat = labels[valid].astype(np.int64) * CLASSES + pred[valid].astype(np.int64)
            cms[k] += np.bincount(flat, minlength=CLASSES ** 2).reshape(CLASSES, CLASSES)
            agree[k].append(float((pred[valid] == sealed[valid]).mean()))
        del raw, labels
    report = {'registration': args.registration, 'scenes': len(files), 'metrics': {}}
    for k, cm in cms.items():
        tp = np.diag(cm).astype(np.float64)
        union = cm.sum(0, dtype=np.float64) + cm.sum(1, dtype=np.float64) - tp
        iou = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0)
        base = float(iou[:NUM_BASE].mean() * 100)
        novel = float(iou[NUM_BASE:].mean() * 100)
        hm = 2 * base * novel / (base + novel) if base + novel else 0.0
        report['metrics'][k] = {'base': base, 'novel': novel, 'hm': hm,
                                'mioU': float(iou.mean() * 100),
                                'agreement_vs_sealed': float(np.mean(agree[k])) if agree.get(k) else None}
    ref = report['metrics']['sealed_raw']['hm']
    for k in report['metrics']:
        report['metrics'][k]['delta_vs_sealed'] = report['metrics'][k]['hm'] - ref
    for k, v in report['metrics'].items():
        print('[fullval] %-8s HM=%.3f B=%.3f N=%.3f delta=%+.3f agree=%s'
              % (k, v['hm'], v['base'], v['novel'], v['delta_vs_sealed'],
                 'n/a' if v['agreement_vs_sealed'] is None else '%.6f' % v['agreement_vs_sealed']),
              flush=True)
    with out.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
