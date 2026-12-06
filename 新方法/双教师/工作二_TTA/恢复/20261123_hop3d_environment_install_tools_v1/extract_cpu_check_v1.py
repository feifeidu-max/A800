"""Read-only extractor for a CPU check log. Usage: extract_cpu_check_v1.py <tag>"""
import json
import sys
from pathlib import Path

TAG = sys.argv[1] if len(sys.argv) > 1 else 'a2'
ROOT = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
log = ROOT / ('logs/env_cpu_check_20261123_v1_' + TAG + '.log')
text = log.read_text(encoding='utf-8', errors='replace')
start = text.find('\n{\n')
if start < 0:
    start = text.find('{')
d = json.JSONDecoder().raw_decode(text[text.find('{', start):])[0]
out = {'checks': {}}
for k, v in d['checks'].items():
    if v.get('ok'):
        val = v.get('value')
        if isinstance(val, dict) and 'file' in val:
            val = {kk: val[kk] for kk in ('module', 'version') if kk in val}
        out['checks'][k] = {'ok': True, 'value': val}
    else:
        out['checks'][k] = {'ok': False, 'error': v.get('error'),
                            'traceback_tail': v.get('traceback_tail')}
out['installed_count'] = d.get('installed_count')
out['pip_freeze'] = d.get('pip_freeze')
print(json.dumps(out, ensure_ascii=False, indent=2))
