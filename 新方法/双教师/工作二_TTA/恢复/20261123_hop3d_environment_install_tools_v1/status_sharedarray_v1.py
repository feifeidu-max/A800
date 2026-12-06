"""Read-only SharedArray install status."""
import json
from pathlib import Path

ROOT = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
TAG = 'a2'
out = {}
for suffix in ('launch.json', 'progress.json', 'done.json'):
    p = ROOT / 'reports' / ('env_install_sharedarray_20261123_v1_' + TAG + '_' + suffix)
    out[suffix] = json.loads(p.read_text()) if p.is_file() else None
launch = out['launch.json']
pid = launch.get('pid') if launch else None
if pid:
    p = Path('/proc/%d' % pid)
    out['alive'] = p.is_dir()
    if out['alive']:
        out['status_state'] = [l for l in (p / 'status').read_text().splitlines()
                               if l.startswith(('State:', 'PPid:'))]
log = ROOT / 'logs' / ('env_install_sharedarray_20261123_v1_' + TAG + '.log')
if log.is_file():
    out['log_tail'] = log.read_text(encoding='utf-8', errors='replace').splitlines()[-20:]
print(json.dumps(out, ensure_ascii=False, indent=2))
