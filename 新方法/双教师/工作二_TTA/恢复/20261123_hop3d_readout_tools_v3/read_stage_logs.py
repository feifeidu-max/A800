"""Read safe tails from only the current experiment's own stage logs."""
import json
from pathlib import Path
ROOT = Path('/chencen005/users/duqifei/work2_hop3d_readout_20261123_v3')
r = {}
for job in sorted((ROOT / 'jobs').iterdir()):
    if not job.is_dir():
        continue
    r[job.name] = {}
    for p in sorted(job.glob('*.log')):
        lines = p.read_text(errors='replace').splitlines()
        r[job.name][p.name] = {'bytes': p.stat().st_size, 'last_lines': lines[-26:]}
for p in sorted((ROOT / 'reports').glob('strict_load*.json')):
    row = json.loads(p.read_text())
    r[p.name] = {k: v for k, v in row.items() if k not in ('rows',)}
    r[p.name]['states'] = [{k: v for k, v in e.items() if k in
                          ('key', 'strict_load', 'state_tensor_count', 'parameter_count', 'seconds',
                           'model_state_before_sha256', 'model_state_after_sha256')} for e in row['rows']]
print(json.dumps(r, ensure_ascii=False, indent=2))
