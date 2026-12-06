"""Read-only, three-sample physical GPU2 availability check."""
import datetime
import json
import os
import subprocess
import time
from pathlib import Path

result = {'gpu': 2, 'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'read_only': True, 'samples': []}
for i in range(3):
    cp = subprocess.run(['nvidia-smi', '-i', '2',
                         '--query-gpu=index,uuid,pci.bus_id,utilization.gpu,memory.used,memory.free,memory.total',
                         '--format=csv,noheader'], capture_output=True, text=True, timeout=15)
    result['samples'].append({'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                              'returncode': cp.returncode, 'stdout': cp.stdout, 'stderr': cp.stderr})
    if i < 2:
        time.sleep(3)
cp = subprocess.run(['nvidia-smi', '-i', '2', '--query-compute-apps=gpu_uuid,pid,used_memory',
                     '--format=csv,noheader'], capture_output=True, text=True, timeout=15)
result['compute_apps'] = {'returncode': cp.returncode, 'stdout': cp.stdout, 'stderr': cp.stderr}
result['host_pid_local_checks'] = []
for line in cp.stdout.splitlines():
    fields = [v.strip() for v in line.split(',')]
    if len(fields) != 3 or not fields[1].isdigit():
        continue
    p = Path('/proc') / fields[1]
    row = {'host_pid': int(fields[1]), 'proc_exists': p.is_dir()}
    if p.is_dir():
        try:
            row['comm'] = (p / 'comm').read_text().strip()
            row['uid'] = p.stat().st_uid
        except OSError as exc:
            row['error'] = type(exc).__name__
    result['host_pid_local_checks'].append(row)
print(json.dumps(result, ensure_ascii=False, indent=2))
