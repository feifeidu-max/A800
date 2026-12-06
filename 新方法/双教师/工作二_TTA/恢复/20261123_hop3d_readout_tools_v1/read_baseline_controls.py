"""Read exact baseline configuration bytes and teacher-control log fields."""
import hashlib
import json
from pathlib import Path
ROOT = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
sources = json.loads((ROOT / 'reports/hop3d_source_inventory_20261123_a1.json').read_text())
r = {'query_gt_read': False, 'checkpoint_tensors_loaded': False, 'entries': {}}
for key, e in sources['entries'].items():
    p = Path(e['config_path'])
    text = p.read_text()
    logs = []
    log = p.parent / 'train.log'
    for i, line in enumerate(log.read_text(errors='replace').splitlines()[:1100]):
        if any(t in line.lower() for t in ('teacher', 'lambda_', 'anchor', 'kd_', 'distill', 'model_last',
                                          'trainer', 'accum', 'optimizer', 'weight =', 'epoch =', 'regis')):
            logs.append((i + 1, line))
    r['entries'][key] = {'config_path': str(p), 'sha256': hashlib.sha256(p.read_bytes()).hexdigest(),
                         'text': text, 'initial_log_control_fields': logs}
print(json.dumps(r, ensure_ascii=False, indent=2))
