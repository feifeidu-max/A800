"""Inventory only this user's candidate baseline checkpoint/config assets."""
import datetime
import json
import os
from pathlib import Path

BASE = Path('/chencen005/users/duqifei')
roots = [BASE / 'from_home/fewshot/HOP3D', BASE / 'from_home/fewshot',
         BASE / 'REQUIRED_CHECKPOINTS_FOR_NEW_SERVER_20260515',
         BASE / 'HOP3D_gpu_matched_6059377_20260720_v1',
         BASE / 'work2_recovery_20261118_v1/repo/exp']
result = {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'roots': [], 'files': []}
seen = set()
for root in roots:
    row = {'path': str(root), 'exists': root.is_dir()}
    if not root.is_dir():
        result['roots'].append(row)
        continue
    row['children'] = sorted(x.name for x in root.iterdir())[:120]
    result['roots'].append(row)
    for current, dirs, files in os.walk(str(root), followlinks=False):
        rel = Path(current).relative_to(root)
        if len(rel.parts) >= 7:
            dirs[:] = []
        dirs[:] = [d for d in dirs if d not in ('.git', '.cache', '__pycache__', '.ssh',
                   'site-packages', 'data', 'datasets', 'overleaf_work', 'node_modules', 'wandb')]
        for name in files:
            if not (name.endswith(('.pth', '.ckpt')) or name == 'config.py'):
                continue
            p = Path(current) / name
            resolved = str(p.resolve())
            if resolved in seen:
                continue
            seen.add(resolved)
            try:
                stat = p.stat()
                result['files'].append({'path': str(p), 'resolved': resolved, 'bytes': stat.st_size})
            except OSError as exc:
                result['files'].append({'path': str(p), 'resolved': resolved,
                                        'unavailable': type(exc).__name__})
print(json.dumps(result, ensure_ascii=False, indent=2))
