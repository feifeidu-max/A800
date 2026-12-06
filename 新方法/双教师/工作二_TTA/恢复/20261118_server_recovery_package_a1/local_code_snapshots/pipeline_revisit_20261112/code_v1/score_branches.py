"""Score arbitrary fixed prediction branches stored as per-scene npz files."""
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
CLASSES, NUM_BASE = 30, 12


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pred-dir', required=True)
    parser.add_argument('--registration', default='1')
    parser.add_argument('--reference-key', default='')
    parser.add_argument('--reference-predictions', default='')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise RuntimeError('refuse existing output')
    spec = importlib.util.spec_from_file_location(
        '_sb_fio', str(BUNDLE / 'scannetpp_raw' / 'feature_io.py'))
    fio = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fio)
    ledger = json.loads(LEDGER.read_text(encoding='utf-8'))
    root = Path(ledger['entries']['scpp_k5_r%s' % args.registration]['data_root'])
    files = sorted(Path(args.pred_dir).glob('*.npz'))
    files = [f for f in files if f.name != 'report.npz']
    keys = None
    cms = {}
    flips = {}
    agree = {}
    sealed = None
    if args.reference_predictions:
        with np.load(args.reference_predictions, allow_pickle=False) as rz:
            sealed = {s: np.asarray(rz[s]) for s in rz.files}
    for path in files:
        scene = path.stem
        with np.load(str(path), allow_pickle=False) as z:
            arrays = {k: np.asarray(z[k]) for k in z.files}
        if keys is None:
            keys = sorted(arrays)
            cms = {k: np.zeros((CLASSES, CLASSES), dtype=np.int64) for k in keys}
            flips = {k: [] for k in keys}
            agree = {k: [] for k in keys}
        raw = np.load(root / 'val' / scene / 'segment.npy', allow_pickle=False)
        labels = fio.mask_raw_labels(raw, range(CLASSES), fio.RAW_CLASS_IDS)
        valid = labels >= 0
        ref = arrays[args.reference_key] if args.reference_key else None
        for k in keys:
            pred = arrays[k]
            if len(pred) != len(labels):
                raise RuntimeError('length mismatch %s %s' % (scene, k))
            flat = labels[valid].astype(np.int64) * CLASSES + pred[valid].astype(np.int64)
            cms[k] += np.bincount(flat, minlength=CLASSES * CLASSES).reshape(CLASSES, CLASSES)
            if ref is not None:
                flips[k].append(float((pred[valid] != ref[valid]).mean()))
            if sealed is not None and scene in sealed:
                agree[k].append(float((pred[valid] == sealed[scene][valid]).mean()))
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
                                'mean_flip_vs_reference': float(np.mean(flips[k]))
                                if flips[k] else None,
                                'agreement_vs_sealed': float(np.mean(agree[k]))
                                if agree[k] else None}
        print('[score] %-9s HM=%.3f B=%.3f N=%.3f' % (k, hm, base, novel), flush=True)
    if args.reference_key and args.reference_key in report['metrics']:
        ref_hm = report['metrics'][args.reference_key]['hm']
        for k in report['metrics']:
            report['metrics'][k]['delta_vs_reference'] = report['metrics'][k]['hm'] - ref_hm
            print('[score] %-9s delta %+.3f' % (k, report['metrics'][k]['delta_vs_reference']),
                  flush=True)
    with out.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
