"""Write a new consolidated pip-stage evidence log from the recorded receipts.

The original pip stdout was captured by the installer in bounded tails; this
log preserves those exact recorded tails, commands, return codes and timings.
No existing file is modified.
"""
import json
from pathlib import Path

ROOT = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
OUT = ROOT / 'logs/env_pip_stage_evidence_20261123_v1_a1.log'
if OUT.exists():
    raise SystemExit('refusing to overwrite %s' % OUT)

sources = [
    ('main install a1', ROOT / 'reports/env_install_20261123_v1_a1_done.json'),
    ('SharedArray a2', ROOT / 'reports/env_install_sharedarray_20261123_v1_a2_done.json'),
]
lines = ['# Consolidated pip stage evidence (exact recorded tails)', '']
for title, path in sources:
    data = json.loads(path.read_text())
    lines.append('=' * 78)
    lines.append('%s | receipt=%s | status=%s' % (title, path, data.get('status')))
    lines.append('=' * 78)
    for stage in data.get('stages', []):
        lines.append('')
        lines.append('## stage: %s' % stage.get('name'))
        lines.append('command: %s' % json.dumps(stage.get('command')))
        pip = stage.get('pip') or {}
        lines.append('returncode=%s seconds=%s' % (pip.get('returncode'), pip.get('seconds')))
        lines.append('--- pip stdout tail ---')
        lines.append(pip.get('stdout_tail', ''))
        lines.append('--- pip stderr tail ---')
        lines.append(pip.get('stderr_tail', ''))
        imp = stage.get('import_check') or {}
        lines.append('--- import check rc=%s ---' % imp.get('returncode'))
        lines.append(imp.get('stdout_tail', ''))
        lines.append(imp.get('stderr_tail', ''))
    lines.append('')
OUT.write_text('\n'.join(lines) + '\n', encoding='utf-8')
print(json.dumps({'path': str(OUT), 'bytes': OUT.stat().st_size}, ensure_ascii=False))
