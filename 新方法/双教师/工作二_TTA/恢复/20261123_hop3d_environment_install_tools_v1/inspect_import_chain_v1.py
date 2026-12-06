"""Read-only exact import-chain probe for HOP3D model construction."""
import json
from pathlib import Path

ROOT = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
PC = ROOT / 'repo/pointcept'
out = {}

def lines(rel, start=1, end=80):
    p = PC / rel
    if not p.is_file():
        return None
    return [{'line': i, 'text': t[:200]} for i, t in
            enumerate(p.read_text(encoding='utf-8', errors='replace').splitlines(), 1)
            if start <= i <= end]

for rel in ('utils/__init__.py', 'models/__init__.py',
            'models/point_prompt_training/__init__.py',
            'models/point_transformer_v3/__init__.py',
            'models/PLA/__init__.py'):
    out[rel] = lines(rel, 1, 120)

# Any import line of mmcv / torch_geometric / SharedArray / pccm / cumm on path.
needles = ('mmcv', 'torch_geometric', 'SharedArray', 'sharedarray', 'pccm',
           'cumm', 'spconv', 'torch_scatter', 'flash_attn', 'timm', 'yapf',
           'addict', 'h5py', 'termcolor', 'plyfile', 'easydict', 'einops')
hits = {}
for p in PC.rglob('*.py'):
    try:
        text = p.read_text(encoding='utf-8', errors='replace')
    except OSError:
        continue
    rel = str(p.relative_to(ROOT))
    for i, t in enumerate(text.splitlines(), 1):
        s = t.strip()
        if not (s.startswith('import ') or s.startswith('from ')):
            continue
        for n in needles:
            if n in s:
                hits.setdefault(rel, []).append({'line': i, 'text': s[:200], 'needle': n})
out['import_hits'] = hits

# Files under point_prompt_training and PLA top level, and their imports.
for sub in ('models/point_prompt_training', 'models/PLA'):
    d = PC / sub
    listing = []
    if d.is_dir():
        for p in sorted(d.iterdir()):
            listing.append({'name': p.name, 'dir': p.is_dir(),
                            'bytes': p.stat().st_size if p.is_file() else None})
    out[sub] = listing

# default.py model classes + which class RegisTrainSegmentor is.
p = PC / 'models/default.py'
if p.is_file():
    txt = p.read_text(encoding='utf-8', errors='replace').splitlines()
    out['default_py_defs'] = [{'line': i, 'text': t.strip()[:200]}
                              for i, t in enumerate(txt, 1)
                              if t.lstrip().startswith(('class ', 'from ', 'import '))]
out['default_py_imports_tail'] = lines('models/default.py', 1, 60)
print(json.dumps(out, ensure_ascii=False, indent=2))
