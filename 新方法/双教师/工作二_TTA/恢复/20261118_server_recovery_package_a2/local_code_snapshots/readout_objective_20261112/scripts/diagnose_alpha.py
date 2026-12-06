"""Post-hoc diagnostic: query HM as a function of the fusion weight alpha.

NOT a deployable protocol stage and NOT usable for selection. Every (lambda, u)
below is the support-selected one from an already sealed fit; only alpha varies.
Query ground truth is read here solely to report the diagnostic curve.

Purpose: separate "the probability-space CE objective is useless" from
"the support-side selector chose a catastrophic operating point".
"""
import importlib.util
import io
import json
import sys
from pathlib import Path

sys.dont_write_bytecode = True
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'code_v1'))
import numpy as np
import common
import core

BUNDLE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/'
              'work2_raw_four_settings_20261109/bundle_v1')
RAW = BUNDLE / 'scannetpp_raw'
ALPHAS = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0)
NEW = ('source_ce_room', 'plain_ce_room', 'source_bias_room', 'source_ce_uniform')


def feature_io(dataset):
    base = BUNDLE / 'joint_inference' if dataset == 'sc200' else RAW
    if str(base) not in sys.path:
        sys.path.insert(0, str(base))
    spec = importlib.util.spec_from_file_location('_diag_fio_' + dataset,
                                                  str(base / 'feature_io.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def summarize(cm, num_base=12):
    tp = np.diag(cm).astype(np.float64)
    union = cm.sum(0, dtype=np.float64) + cm.sum(1, dtype=np.float64) - tp
    iou = np.divide(tp, union, out=np.zeros_like(tp), where=union != 0)
    base = float(iou[:num_base].mean() * 100)
    novel = float(iou[num_base:].mean() * 100)
    hm = 2 * base * novel / (base + novel) if base + novel else 0.0
    return base, novel, hm


def main():
    manifest_path = ROOT / 'plans_v1/manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    for path, digest in manifest['code'].items():
        common.bind(ROOT / path, digest)
    for path, digest in manifest['upstream_inference_dependencies'].items():
        common.bind(path, digest)
    common.bind(ROOT / 'preflight/asset_inventory.json', manifest['inventory_sha256'])
    ledger = json.loads(Path(manifest['ledger']['path']).read_text(encoding='utf-8'))
    output = ROOT / 'analysis' / 'alpha_diagnostic.json'
    if output.exists():
        raise RuntimeError('refuse existing diagnostic')
    output.parent.mkdir(exist_ok=True)
    report = {'note': 'post-hoc diagnostic; alpha swept at fixed support-selected lambda/u; '
                      'GT used only for reporting; not usable for selection or as a result',
              'alphas': list(ALPHAS), 'datasets': {}}
    for key in ('sc200_k5_r1', 'scpp_k5_r1'):
        asset = manifest['assets'][key]
        entry = ledger['entries'][key]
        classes = entry['num_classes']
        fio = feature_io(entry['dataset'])
        label_name = 'segment200.npy' if entry['dataset'] == 'sc200' else 'segment.npy'
        fits = []
        for path in (ROOT / 'runs').glob('%s_d12_fit_s*_a*' % key):
            seal_path = path / 'seal.json'
            if seal_path.is_file():
                seal = json.loads(seal_path.read_text(encoding='utf-8'))
                if seal.get('manifest_sha256') == common.sha(manifest_path):
                    fits.append(path)
        if not fits:
            raise RuntimeError('no sealed fit for ' + key)
        fit = sorted(fits)[-1]
        selection = json.loads((fit / 'selection.json').read_text(encoding='utf-8'))
        with np.load(str(fit / 'models.npz'), allow_pickle=False) as z:
            models = {k: np.asarray(z[k]) for k in z.files}
        per_alpha = {}
        for seed in (20261106, 20261107):
            dumps = [p for p in asset['dumps'] if p['scope'] == 'd12' and int(p['seed']) == seed]
            dump = dumps[0]
            dump_dir = Path(dump['path'])
            seal = common.verify_seal(dump_dir, dump['seal_sha256'])
            scenes = sorted(path.name[:-4] for path in (dump_dir / 'dump').glob('*.npz'))
            counts = {name: {alpha: np.zeros((classes, classes), dtype=np.int64)
                             for alpha in ALPHAS} for name in NEW}
            for scene in scenes:
                with np.load(str(dump_dir / 'dump' / (scene + '.npz')), allow_pickle=False) as z:
                    feat = np.asarray(z['feat'], dtype=np.float64)
                    p0 = np.asarray(z['p0'], dtype=np.float64)
                offset_full = {}
                residual_full = {}
                for name in NEW:
                    record = selection['results'][name]
                    final = record['final']
                    if not final.get('fitted'):
                        continue
                    theta = models[name]
                    x = feat / float(final['scale'])
                    if record['variant']['bias_only']:
                        residual = np.broadcast_to(theta, (len(x), theta.shape[1])).copy()
                    else:
                        residual = x @ theta[:-1] + theta[-1]
                    mass = p0.sum(1, keepdims=True)
                    base_offset = (np.log(np.maximum(p0 / mass, core.FLOOR))
                                   if record['variant']['offset'] == 'source'
                                   else np.zeros_like(p0))
                    residual_full[name] = residual * float(record['selection']['winner']['inverse'])
                    offset_full[name] = base_offset
                gt_path = Path(entry['data_root']) / 'val' / scene / label_name
                labels = fio.mask_raw_labels(np.load(io.BytesIO(gt_path.read_bytes()), allow_pickle=False),
                                             range(classes), fio.RAW_CLASS_IDS)
                valid = labels >= 0
                for name in NEW:
                    if name not in residual_full:
                        continue
                    logits = offset_full[name] + residual_full[name]
                    q = np.exp(logits - logits.max(1, keepdims=True))
                    q /= q.sum(1, keepdims=True)
                    for alpha in ALPHAS:
                        mixed = p0 if alpha == 0 else ((1 - alpha) * p0 + alpha * q)
                        pred = mixed.argmax(1)
                        flat = (labels[valid].astype(np.int64) * classes
                                + pred[valid].astype(np.int64))
                        counts[name][alpha] += np.bincount(
                            flat, minlength=classes * classes).reshape(classes, classes)
            table = {}
            for name in NEW:
                table[name] = {}
                for alpha in ALPHAS:
                    base, novel, hm = summarize(counts[name][alpha])
                    table[name][str(alpha)] = {'base': base, 'novel': novel, 'hm': hm}
            per_alpha[str(seed)] = table
        averaged = {}
        for name in NEW:
            averaged[name] = {}
            for alpha in ALPHAS:
                rows = [per_alpha[str(s)][name][str(alpha)] for s in (20261106, 20261107)]
                averaged[name][str(alpha)] = {k: float(np.mean([r[k] for r in rows]))
                                              for k in ('base', 'novel', 'hm')}
        report['datasets'][key] = {'fit': str(fit), 'per_seed': per_alpha, 'average': averaged}
    with output.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
        stream.write('\n')
    for key, block in report['datasets'].items():
        print('==', key)
        print('%-20s %s' % ('variant', '  '.join('a=%.1f' % a for a in ALPHAS)))
        for name in NEW:
            cells = []
            for alpha in ALPHAS:
                row = block['average'][name][str(alpha)]
                cells.append('%6.2f' % row['hm'])
            print('%-20s %s' % (name, '  '.join(cells)))
        for name in NEW:
            cells = ['%6.1f' % block['average'][name][str(a)]['base'] for a in ALPHAS]
            print('%-20s %s' % (name + ' [Base]', '  '.join(cells)))
        print()


if __name__ == '__main__':
    main()
