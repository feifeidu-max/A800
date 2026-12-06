"""Read baseline report excerpts and candidate evaluation log summaries only."""
import datetime
import json
from pathlib import Path

BASE = Path('/chencen005/users/duqifei/from_home/fewshot')
report_root = BASE / 'HOP3D/audit_verification_20260911/docs'
report = report_root / '系统full5对比_数据汇报_20260907.md'
r = {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'report': {}, 'candidates': []}
if report.is_file():
    text = report.read_text(errors='replace')
    r['report'] = {'path': str(report), 'lines': text.splitlines()[:300]}
else:
    r['report'] = {'path': str(report), 'exists': False}
roots = [BASE / 'HOP3D/exp/scannet200', BASE / 'HOP3D/exp/scannetpp',
         BASE / 'HOP3D_main_table_completion_20260714_v2_fdcompat/exp/scannetpp']
for root in roots:
    if not root.is_dir():
        continue
    for d in sorted(root.iterdir()):
        if not d.is_dir() or not ('hop3d_formal_phase2' in d.name or 'main_table_hop3d_' in d.name):
            continue
        row = {'path': str(d), 'children': sorted(p.name for p in d.iterdir())}
        row['checkpoints'] = [{'name': p.name, 'bytes': p.stat().st_size} for p in (d / 'model').glob('*.pth')
                              if p.is_file()]
        row['logs'] = []
        for log in sorted(d.glob('*.log')):
            lines = log.read_text(errors='replace').splitlines()
            selected = [(i + 1, line) for i, line in enumerate(lines)
                        if any(t in line.lower() for t in ('best novel', 'best base', 'final', 'hmean', 'harmonic',
                                                           'base_iou', 'novel_iou', 'model_last', 'weight ', 'hm:'))]
            row['logs'].append({'name': log.name, 'lines': len(lines), 'selected': selected[-20:], 'tail': lines[-16:]})
        r['candidates'].append(row)
print(json.dumps(r, ensure_ascii=False, indent=2))
