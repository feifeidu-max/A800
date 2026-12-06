"""Read-only view of PLA/PDNorm wiring in the HOP3D model path."""
import json
from pathlib import Path

ROOT = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
PC = ROOT / 'repo/pointcept'
out = {}

def head(rel, n=45, start=1):
    p = PC / rel
    if not p.is_file():
        return None
    ls = p.read_text(encoding='utf-8', errors='replace').splitlines()
    return [{'line': i, 'text': t[:220]} for i, t in enumerate(ls, 1) if start <= i <= n]

out['default_head'] = head('models/default.py', 30)
out['default_regis'] = head('models/default.py', 270, 185)
out['ptv3_head'] = head('models/point_transformer_v3/point_transformer_v3m1_base.py', 35)
out['pt_prompt_files'] = {}
for p in (PC / 'models/point_prompt_training').glob('*.py'):
    out['pt_prompt_files'][p.name] = head('models/point_prompt_training/' + p.name, 40)

# All references to PLA / pcseg in the core (non-PLA) source and configs.
refs = {}
for base in (PC / 'models', PC / 'engines', ROOT / 'repo/configs'):
    for p in base.rglob('*'):
        if not p.is_file() or p.suffix not in ('.py', '.yaml', '.yml'):
            continue
        try:
            text = p.read_text(encoding='utf-8', errors='replace')
        except OSError:
            continue
        hits = []
        for i, t in enumerate(text.splitlines(), 1):
            if 'PLA' in t or 'pcseg' in t:
                hits.append({'line': i, 'text': t.strip()[:200]})
        if hits:
            refs[str(p.relative_to(ROOT))] = hits[:20]
out['pla_refs'] = refs

# PLA package top-level and setup.py.
pla = PC / 'models/PLA'
out['pla_tree'] = [{'name': p.name, 'dir': p.is_dir()} for p in sorted(pla.iterdir())]
sp = pla / 'setup.py'
if sp.is_file():
    out['pla_setup'] = sp.read_text(encoding='utf-8', errors='replace').splitlines()
out['pcseg_tree'] = [{'name': p.name, 'dir': p.is_dir()} for p in sorted((pla / 'pcseg').iterdir())]
pcinit = pla / 'pcseg/__init__.py'
if pcinit.is_file():
    out['pcseg_init'] = pcinit.read_text(encoding='utf-8', errors='replace').splitlines()[:60]

# Which configs use model type PLA? Show model dicts of any config with PLA.
cfg_refs = []
for p in (ROOT / 'repo/configs').rglob('*.py'):
    try:
        text = p.read_text(encoding='utf-8', errors='replace')
    except OSError:
        continue
    if 'PLA' in text or 'pcseg' in text:
        cfg_refs.append(str(p.relative_to(ROOT)))
out['configs_with_PLA'] = cfg_refs
print(json.dumps(out, ensure_ascii=False, indent=2))
