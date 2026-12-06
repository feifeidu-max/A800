"""Read-only layout probe for repo/pointcept and the HOP3D model path."""
import json
from pathlib import Path

ROOT = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
REPO = ROOT / 'repo'
out = {'repo_children': [], 'pointcept_tree': [], 'model_files': [], 'config_model_blocks': []}

for p in sorted(REPO.iterdir()):
    out['repo_children'].append({'name': p.name, 'dir': p.is_dir(),
                                 'bytes': p.stat().st_size if p.is_file() else None})

pc = REPO / 'pointcept'
if pc.is_dir():
    for p in sorted(pc.iterdir()):
        out['pointcept_tree'].append({'name': p.name, 'dir': p.is_dir()})
    for sub in ('models', 'pointcept/models', 'pointcept', 'datasets', 'engines'):
        q = pc / sub
        if q.is_dir():
            out['pointcept_tree'].append({'name': 'HAS:' + sub, 'dir': True,
                                          'children': [c.name for c in sorted(q.iterdir())][:40]})

for pat in ('point_transformer_v3m1_base.py', 'point_prompt_training.py',
            'point_transformer_v3*.py', 'default.py'):
    for p in pc.rglob(pat) if pc.is_dir() else []:
        out['model_files'].append(str(p.relative_to(ROOT)))

# Grab the model dict of the main HOP3D config only (first 120 lines).
cfg = REPO / 'configs/scannet200/main_table_hop3d_s200_k5_regis1.py'
if cfg.is_file():
    text = cfg.read_text(encoding='utf-8', errors='replace').splitlines()
    out['config_model_blocks'] = text[:160]
# Also find source tree for dual_teacher_v4 main entry.
dt = REPO / 'dual_teacher_v4'
if dt.is_dir():
    out['dual_teacher_top'] = [{'name': c.name, 'dir': c.is_dir()} for c in sorted(dt.iterdir())][:60]
print(json.dumps(out, ensure_ascii=False, indent=2))
