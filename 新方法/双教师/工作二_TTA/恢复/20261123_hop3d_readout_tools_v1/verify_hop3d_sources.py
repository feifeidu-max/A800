"""Hash the twenty pre-identified HOP3D final sources; inspect historical logs."""
import datetime
import hashlib
import json
import re
from pathlib import Path

ROOT = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
EXP = Path('/chencen005/users/duqifei/from_home/fewshot/HOP3D/exp')
HISTORICAL = {'sc200_k1': [43.08, 43.23, 43.50, 42.88, 42.89],
              'sc200_k5': [44.20, 44.93, 44.26, 43.99, 45.41],
              'scpp_k1': [30.42, 31.81, 30.51, 32.23, 30.08],
              'scpp_k5': [33.06, 35.28, 34.93, 34.71, 33.42]}

def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as stream:
        for b in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()

def folder(dataset, shot, reg):
    if dataset == 'scpp':
        return EXP / 'scannetpp' / ('vanilla_pp_k%d_regis%d_bs2accum4_20260902' % (shot, reg))
    if shot == 5:
        date = '20260702' if reg <= 2 else '20260703'
        name = 'hop3d_formal_phase2_scannet200_k5_regis%d_worth0p1_bs8fallback_%s_run1' % (reg, date)
    elif reg == 1:
        name = 'hop3d_formal_phase2_scannet200_k1_regis1_worth0p1_bs2accum4_20260830_run1'
    else:
        name = 'hop3d_formal_phase2_scannet200_k1_regis%d_worth0p1_bs2accum4_vanilla_20260902' % reg
    return EXP / 'scannet200' / name

result = {'schema_version': 1, 'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'query_gt_read': False, 'checkpoint_tensors_loaded': False,
          'historical_hm_status': 'prior_report_transcription_for_identity_check_only', 'entries': {}}
for dataset in ('sc200', 'scpp'):
    for shot in (1, 5):
        for reg in range(1, 6):
            key = '%s_k%d_r%d' % (dataset, shot, reg)
            d = folder(dataset, shot, reg)
            ckpt = d / 'model' / ('regis%d_model_last.pth' % reg)
            cfg = d / 'config.py'
            if not (ckpt.is_file() and cfg.is_file()):
                raise RuntimeError('missing identified source: ' + key)
            text = cfg.read_text(errors='strict')
            cfg_lines = text.splitlines()
            tokens = ('type=', 'type =', 'dual_teacher', 'regis', 'data_root', 'num_classes',
                      'num_base', 'num_novel', 'backbone_out_channels', 'enable_flash', 'train=',
                      'train =', 'anchor', 'shot=', 'shot =', 'sc200_regis', 'scpp_regis')
            summary = [(i + 1, line) for i, line in enumerate(cfg_lines)
                       if any(t in line for t in tokens)]
            logs = []
            for name in ('train.log', 'test.log'):
                p = d / name
                if not p.is_file():
                    continue
                lines = p.read_text(errors='replace').splitlines()
                metric = [(i + 1, line) for i, line in enumerate(lines)
                          if ('Class_' not in line and any(t in line.lower() for t in
                              ('final result', 'harmonic', 'hmean', 'hm ', 'hm:', 'h_m', 'mean iou',
                               'base iou', 'novel iou', 'base result', 'novel result', 'hm=')))]
                class_rows = {}
                pattern = re.compile(r'Class_(\d+) - .*?Final Result: iou ([\d.eE+\-]+),')
                for line in lines:
                    match = pattern.search(line)
                    if match:
                        class_rows[int(match.group(1))] = float(match.group(2))
                classes = 57 if dataset == 'sc200' else 30
                derived = None
                if set(class_rows) == set(range(classes)):
                    base = sum(class_rows[i] for i in range(12)) / 12 * 100
                    novel = sum(class_rows[i] for i in range(12, classes)) / (classes - 12) * 100
                    hm = 2 * base * novel / (base + novel) if base + novel else 0
                    historical = HISTORICAL['%s_k%d' % (dataset, shot)][reg - 1]
                    derived = {'base': base, 'novel': novel, 'hm': hm,
                               'historical_hm': historical, 'hm_abs_diff': abs(hm - historical),
                               'rounded_per_class_iou_only': True}
                logs.append({'path': str(p), 'sha256': sha(p), 'line_count': len(lines),
                             'metric_lines': metric[-20:], 'last_line': lines[-1] if lines else '',
                             'class_count': len(class_rows), 'derived_final': derived})
            result['entries'][key] = {
                'dataset': dataset, 'shot': shot, 'regis': reg,
                'checkpoint_path': str(ckpt), 'checkpoint_sha256': sha(ckpt), 'checkpoint_bytes': ckpt.stat().st_size,
                'config_path': str(cfg), 'original_config_path': str(cfg), 'config_sha256': sha(cfg),
                'config_bytes': cfg.stat().st_size, 'config_summary': summary,
                'historical_hm': HISTORICAL['%s_k%d' % (dataset, shot)][reg - 1],
                'historical_identity_basis': 'pre-existing formal/vanilla final checkpoint; no lr7e3 sensitivity arm',
                'logs': logs}
result['source_root'] = str(ROOT / 'repo')
result['source_inventory'] = {}
for p in sorted((ROOT / 'repo/pointcept').rglob('*.py')):
    if p.is_file():
        result['source_inventory'][str(p.relative_to(ROOT / 'repo'))] = {'bytes': p.stat().st_size, 'sha256': sha(p)}
result['verified_checkpoint_count'] = len(result['entries'])
out = ROOT / 'reports/hop3d_source_inventory_20261123_a1.json'
with out.open('x', encoding='utf-8') as stream:
    json.dump(result, stream, ensure_ascii=False, indent=2)
print(json.dumps(result, ensure_ascii=False, indent=2))
