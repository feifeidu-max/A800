"""Inspect the bounded experiment's own status files and safe runtime metadata."""
import datetime
import json
from pathlib import Path
import subprocess

ROOT = Path('/chencen005/users/duqifei/work2_hop3d_readout_20261123_v3')
r = {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'root_exists': ROOT.is_dir(), 'jobs': []}
for job in sorted((ROOT / 'jobs').glob('*')) if (ROOT / 'jobs').is_dir() else []:
    if not job.is_dir():
        continue
    row = {'name': job.name}
    for name in ('submitted.json', 'state.json', 'done.json', 'gpu_before.json'):
        p = job / name
        if p.is_file():
            row[name] = json.loads(p.read_text())
    state = row.get('state.json', {})
    pid = state.get('child_pid')
    if isinstance(pid, int):
        p = Path('/proc') / str(pid)
        row['child_alive'] = p.is_dir()
        if p.is_dir():
            try:
                row['child_comm'] = (p / 'comm').read_text().strip()
                row['child_status'] = [v for v in (p / 'status').read_text().splitlines()
                                       if v.startswith(('Name:', 'State:', 'VmRSS:', 'Threads:'))]
            except OSError:
                pass
    if state.get('current'):
        key = state['current']
        candidates = sorted((ROOT / 'runs').glob(key + '_' + state.get('stage', '') + '_*'))
        row['run_progress'] = {}
        for d in candidates:
            for name in ('progress.json', 'terminal.json'):
                p = d / name
                if p.is_file():
                    row['run_progress'][d.name + '/' + name] = json.loads(p.read_text())
    r['jobs'].append(row)
cp = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,utilization.gpu,memory.used,memory.free',
                     '--format=csv,noheader'], capture_output=True, text=True, timeout=15)
r['gpu_snapshot'] = cp.stdout.splitlines()
print(json.dumps(r, ensure_ascii=False, indent=2))
