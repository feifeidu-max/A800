"""Score candidate A predictions against the sealed S0 branch on the C24 set."""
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
    parser.add_argument('--a-dir', required=True)
    parser.add_argument('--s0-predictions', required=True)
    parser.add_argument('--registration', default='1')
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise RuntimeError('refuse existing output')
    spec = importlib.util.spec_from_file_location(
        '_as_fio', str(BUNDLE / 'scannetpp_raw' / 'feature_io.py'))
    fio = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(fio)
    ledger = json.loads(LEDGER.read_text(encoding='utf-8'))
    root = Path(ledger['entries']['scpp_k5_r%s' % args.registration]['data_root'])
    with np.load(args.s0_predictions, allow_pickle=False) as z:
        s0 = {s: np.asarray(z[s]) for s in z.files}
    scenes = sorted(s0)
    arms = {'S0': {}, 'A_AM': {}, 'A_AV': {}}
    cms = {k: np.zeros((CLASSES, CLASSES), dtype=np.int64) for k in arms}
    for scene in scenes:
        with np.load(Path(args.a_dir) / (scene + '.npz'), allow_pickle=False) as z:
            pred_am = np.asarray(z['pred_am'])
            pred_av = np.asarray(z['pred_av'])
        raw = np.load(root / 'val' / scene / 'segment.npy', allow_pickle=False)
        labels = fio.mask_raw_labels(raw, range(CLASSES), fio.RAW_CLASS_IDS)
        need = len(labels) == len(pred_am)
        if not need:
            raise RuntimeError('length mismatch %s' % scene)
        valid = labels >= 0
        for name, pred in (('S0', s0[scene]), ('A_AM', pred_am), ('A_AV', pred_av)):
            flat = labels[valid].astype(np.int64) * CLASSES + pred[valid].astype(np.int64)
            cms[name] += np.bincount(flat, minlength=CLASSES * CLASSES).reshape(CLASSES, CLASSES)
        arms['S0'][scene] = float((s0[scene][valid] != pred_am[valid]).mean())
        arms['A_AM'][scene] = float((pred_am[valid] != pred_av[valid]).mean())
        del raw, labels
    report = {'registration': args.registration, 'scenes': len(scenes), 'metrics': {}}
    for name, cm in cms.items():
        tp = np.diag(cm).astype(np.float64)
        union = cm.sum(0, dtype=np.float64) + cm.sum(1, dtype=np.float64) - tp
        iou = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0)
        base = float(iou[:NUM_BASE].mean() * 100)
        novel = float(iou[NUM_BASE:].mean() * 100)
        hm = 2 * base * novel / (base + novel) if base + novel else 0.0
        report['metrics'][name] = {'base': base, 'novel': novel, 'hm': hm,
                                   'mioU': float(iou.mean() * 100)}
        print('[score] %-5s HM=%.3f B=%.3f N=%.3f' % (name, hm, base, novel), flush=True)
    report['delta_av_vs_s0'] = report['metrics']['A_AV']['hm'] - report['metrics']['S0']['hm']
    report['delta_am_vs_s0'] = report['metrics']['A_AM']['hm'] - report['metrics']['S0']['hm']
    print('[score] AV-S0 %+.3f  AM-S0 %+.3f'
          % (report['delta_av_vs_s0'], report['delta_am_vs_s0']), flush=True)
    with out.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')


if __name__ == '__main__':
    main()
