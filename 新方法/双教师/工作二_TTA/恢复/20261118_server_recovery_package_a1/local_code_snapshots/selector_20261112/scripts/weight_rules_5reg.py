"""Five-registration weight-rule audit on the C24 confirmation set.

For each registration and each fixed evidence-weight rule, select alpha by the
support out-of-fold NLL (the deployed rule), then score the confirmation scenes.
This quantifies how much the deployed rule leaves on the table versus the best
fixed rule, without selecting anything on query results.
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
UP = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/'
          'work2_raw_four_settings_20261109/runs')
RULES = ('uniform', 'class', 'class_room')


def feature_io(dataset):
    base = BUNDLE / 'joint_inference' if dataset == 'sc200' else RAW
    spec = importlib.util.spec_from_file_location('_wr_fio_' + dataset,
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


def main():
    output = Path(sys.argv[1])
    scope = sys.argv[2] if len(sys.argv) > 2 else 'c24'
    if output.exists():
        raise RuntimeError('refuse existing output')
    dataset = 'scpp'
    fio = feature_io(dataset)
    ledger = json.loads(Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/'
                             'work2_raw_four_settings_20261109/plans_v1/source_ledger.json').read_text())
    lists = json.loads(Path('/chencen005/users/duqifei/work2_decision_repair_20261111_v2/'
                            'plans_v3/dev_scene_lists.json').read_text())
    scenes = lists['datasets'][dataset][scope]
    dump_root = {'1': Path('/chencen005/users/duqifei/work2_anchor_readout_20261111_v1/runs/'
                           'scpp_k5_r1_c24_dump_s20261106_a1/dump')}
    for reg in ('2', '3', '4', '5'):
        dump_root[reg] = Path('/chencen005/users/duqifei/work2_selector_20261112_v1/dumps/'
                              'scpp_k5_r%s_c24_s20261106/dump' % reg)
    report = {'dataset': dataset, 'scope': scope, 'rules': list(RULES), 'registrations': {}}
    for reg in ('1', '2', '3', '4', '5'):
        key = 'scpp_k5_r%s' % reg
        entry = ledger['entries'][key]
        classes, num_base = entry['num_classes'], entry['num_base']
        label_name = 'segment.npy'
        with np.load(str(UP / ('%s_support_s20261106_a1' % key) / 'bank.npz'),
                     allow_pickle=False) as bank:
            x = np.asarray(bank['feat'], dtype=np.float64)
            y = np.asarray(bank['label'], dtype=np.int64)
            groups = np.asarray(bank['room'])
            p0 = np.asarray(bank['p0'], dtype=np.float64)
        w_eval = core.weights(y, groups, classes, 'class_room')
        rows = {}
        for rule in RULES:
            oof = core.oof(x, y, groups, classes, rule, groups)
            candidates = []
            for lam in (0.01, 0.1, 1.0):
                temp = core.fit_temperature(oof[lam], y, w_eval)['temperature']
                for alpha in core.A22:
                    prob = p0 if alpha == 0 else core.mix(p0, oof[lam], temp, alpha)
                    candidates.append({'lambda': lam, 'temperature': temp, 'alpha': alpha,
                                       'nll': core.nll(prob, y, w_eval)})
            best = min(candidates, key=lambda r: (r['nll'], r['alpha']))
            cm = np.zeros((classes, classes), dtype=np.int64)
            if best['alpha'] > 0:
                gram, rhs, trace = core.system(x, y, groups, classes, rule)
                matrix = core.solve(gram, rhs, trace, best['lambda'])[0]
                for scene in scenes:
                    with np.load(str(dump_root[reg] / (scene + '.npz')), allow_pickle=False) as z:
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
            base, novel, hm = summarize(cm, num_base)
            rows[rule] = {'lambda': best['lambda'], 'alpha': best['alpha'],
                          'base': base, 'novel': novel, 'hm': hm}
            print('reg%s %-10s lam=%-5s a=%-4.2f HM=%.3f' % (reg, rule, best['lambda'],
                                                             best['alpha'], hm), flush=True)
        report['registrations'][reg] = rows
    best_rule = {reg: max(v, key=lambda r: v[r]['hm']) for reg, v in report['registrations'].items()}
    report['best_fixed_rule'] = best_rule
    deployed = [report['registrations'][r]['class_room']['hm'] for r in ('1', '2', '3', '4', '5')]
    best = [report['registrations'][r][best_rule[r]]['hm'] for r in ('1', '2', '3', '4', '5')]
    report['summary'] = {'deployed_mean': float(np.mean(deployed)),
                         'best_fixed_mean': float(np.mean(best)),
                         'gap': float(np.mean(best) - np.mean(deployed))}
    print('deployed(class_room) mean %.3f  best-fixed mean %.3f  gap %+.3f'
          % (report['summary']['deployed_mean'], report['summary']['best_fixed_mean'],
             report['summary']['gap']), flush=True)
    with output.open('x', encoding='utf-8') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write(bytes([10]).decode())


if __name__ == '__main__':
    main()
