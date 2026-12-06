"""Read-only check of config loader requirements and repo requirement pins."""
import json
from pathlib import Path

ROOT = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
PC = ROOT / 'repo/pointcept'
out = {}

cfg = PC / 'utils/config.py'
if cfg.is_file():
    ls = cfg.read_text(encoding='utf-8', errors='replace').splitlines()
    out['config_py_head'] = [{'line': i, 'text': t[:220]} for i, t in enumerate(ls, 1) if i <= 40]
    out['config_py_mmcv'] = [{'line': i, 'text': t.strip()[:220]}
                             for i, t in enumerate(ls, 1) if 'mmcv' in t]

for rel in ('models/builder.py', 'models/modules.py', 'models/losses/__init__.py',
            'models/utils/structure.py'):
    p = PC / rel
    if p.is_file():
        out[rel] = p.read_text(encoding='utf-8', errors='replace').splitlines()[:25]

# Entry points that HOP3D readout would use.
for rel in ('../tools/train.py', '../tools/test.py'):
    p = (PC / rel).resolve()
    if p.is_file():
        out[str(p.relative_to(ROOT))] = p.read_text(encoding='utf-8', errors='replace').splitlines()[:40]

# Requirement files and pins anywhere in repo (small, capped).
reqs = {}
for p in (ROOT / 'repo').rglob('requirements*.txt'):
    try:
        reqs[str(p.relative_to(ROOT))] = p.read_text(encoding='utf-8', errors='replace').splitlines()[:80]
    except OSError:
        pass
out['requirements'] = reqs
print(json.dumps(out, ensure_ascii=False, indent=2))
