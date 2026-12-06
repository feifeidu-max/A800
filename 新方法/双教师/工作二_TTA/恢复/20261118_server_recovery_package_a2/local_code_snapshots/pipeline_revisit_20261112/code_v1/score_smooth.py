"""Score smoothed raw predictions for either dataset against labels."""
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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--pred-dir', required=True)
    parser.add_argument('--dataset', default='sc200', choices=('sc200', 'scpp'))
    parser.add_argument('--registration', default='1')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise RuntimeError('refuse existing output')
    base = BUNDLE / 'joint_inference' if args.dataset == 'sc200' else BUNDLE / 'scannetpp_raw'
    spec = importlib.util.spec_from_file_location('_ss_fio_' + args.dataset,
                                                  str(base / 'feature_io.py'))
    fio = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fio)
    ledger = json.loads(LEDGER.read_text(encoding='utf-8'))
    entry = ledger['entries']['%s_k5_r%s' % (args.dataset, args.registration)]
    root = Path(entry['data_root'])
    classes, num_base = int(entry['num_classes']), int(entry['num_base'])
    label_name = 'segment200.npy' if args.dataset == 'sc200' else 'segment.npy'
    files = sorted(Path(args.pred_dir).glob('*.npz'))
    cms, keys = {}, None
    for path in files:
        scene = path.stem
        with np.load(str(path), allow_pickle=False) as z:
            arrays = {k: np.asarray(z[k]) for k in z.files}
        if keys is None:
            keys = sorted(arrays)
            cms = {k: np.zeros((classes, classes), dtype=np.int64) for k in keys}
        raw = np.load(root / 'val' / scene / label_name, allow_pickle=False)
        labels = fio.mask_raw_labels(raw, range(classes), fio.RAW_CLASS_IDS)
        valid = labels >= 0
        for k in keys:
            pred = arrays[k]
            if len(pred) != len(labels):
                raise RuntimeError('length mismatch %s %s' % (scene, k))
            flat = labels[valid].astype(np.int64) * classes + pred[valid].astype(np.int64)
            cms[k] += np.bincount(flat, minlength=classes ** 2).reshape(classes, classes)
        del raw, labels
    report = {'dataset': args.dataset, 'registration': args.registration,
              'scenes': len(files), 'metrics': {}}
    for k, cm in cms.items():
        tp = np.diag(cm).astype(np.float64)
        union = cm.sum(0, dtype=np.float64) + cm.sum(1, dtype=np.float64) - tp
        iou = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0)
        base_iou = float(iou[:num_base].mean() * 100)
        novel = float(iou[num_base:].mean() * 100)
        hm = 2 * base_iou * novel / (base_iou + novel) if base_iou + novel else 0.0
        report['metrics'][k] = {'base': base_iou, 'novel': novel, 'hm': hm,
                                'mioU': float(iou.mean() * 100)}
    ref = report['metrics']['b0']['hm']
    for k in report['metrics']:
        v = report['metrics'][k]
        v['delta_vs_b0'] = v['hm'] - ref
        print('[score] %-5s HM=%.3f B=%.3f N=%.3f delta=%+.3f'
              % (k, v['hm'], v['base'], v['novel'], v['delta_vs_b0']), flush=True)
    with out.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
