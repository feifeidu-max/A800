"""Read-only summarizer for the CPU check log."""
import json
from pathlib import Path

ROOT = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
log = ROOT / 'logs/env_cpu_check_20261123_v1_a1.log'
text = log.read_text(encoding='utf-8', errors='replace')
try:
    d = json.loads(text)
except Exception as exc:
    print(json.dumps({'parse_error': repr(exc), 'head': text[:2000],
                      'tail': text[-2000:]}, ensure_ascii=False, indent=2))
    raise SystemExit
out = {'python': d.get('python'), 'prefix': d.get('prefix'),
       'cuda_visible_devices': d.get('cuda_visible_devices'),
       'installed_count': d.get('installed_count'), 'checks': {}}
for k, v in d['checks'].items():
    out['checks'][k] = v if not v.get('ok') else {'ok': True, 'value': v.get('value')}
out['pip_freeze'] = d.get('pip_freeze')
print(json.dumps(out, ensure_ascii=False, indent=2))
