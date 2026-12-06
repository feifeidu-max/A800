"""Read-only inventory of new 2026-11-23 artifacts + pip evidence text."""
import json
from pathlib import Path

ROOT = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
out = {'scripts': [], 'reports': [], 'logs': [], 'downloads': []}
for sub in ('scripts', 'reports', 'logs'):
    d = ROOT / sub
    for p in sorted(d.iterdir()):
        if '20261123' in p.name:
            out[sub].append({'name': p.name, 'bytes': p.stat().st_size})
for d in sorted((ROOT / 'downloads').iterdir()):
    if d.is_dir() and d.name.startswith('hop3d_env_20261123_v1'):
        files = [p for p in d.rglob('*') if p.is_file()]
        out['downloads'].append({'name': d.name,
                                 'files': len(files),
                                 'bytes': sum(p.stat().st_size for p in files),
                                 'names': [p.name for p in sorted(files)]})
log = ROOT / 'logs/env_pip_stage_evidence_20261123_v1_a1.log'
out['pip_evidence_log'] = {'path': str(log), 'exists': log.is_file(),
                           'text': log.read_text(encoding='utf-8', errors='replace')
                           if log.is_file() else None}
print(json.dumps(out, ensure_ascii=False))
