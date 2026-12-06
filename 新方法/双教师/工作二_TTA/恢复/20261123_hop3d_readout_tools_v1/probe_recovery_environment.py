"""Read-only recovery/environment probe for the public-source readout experiment."""
import datetime
import importlib.metadata
import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
ENV = ROOT / 'envs/pointcept'
result = {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'hostname': os.uname().nodename, 'read_only': True, 'query_labels_opened': False}
result['storage'] = {str(p): dict(zip(('total', 'used', 'free'), shutil.disk_usage(str(p))))
                     for p in (Path('/chencen005'), ROOT)}
result['reports'] = {}
for name in ('install_core_launch.json', 'install_core_progress.json', 'install_core_done.json',
             'extension_assets_downloaded.json', 'strict_load_students_complete.json'):
    p = ROOT / 'reports' / name
    result['reports'][name] = json.loads(p.read_text()) if p.is_file() else None
site = ENV / 'lib/python3.8/site-packages'
result['packages'] = sorted((d.metadata.get('Name', ''), d.version)
                            for d in importlib.metadata.distributions(path=[str(site)]))
result['assets'] = []
for base in (ROOT / 'downloads', ROOT / 'toolchains', ROOT / 'scripts'):
    if base.is_dir():
        for p in sorted(base.rglob('*')):
            if p.is_file() and (base.name != 'toolchains' or p.name in ('nvcc', 'libcudart.so.11.0')):
                result['assets'].append({'path': str(p), 'bytes': p.stat().st_size})
result['own_recovery_processes'] = []
for p in Path('/proc').iterdir():
    if not p.name.isdigit():
        continue
    try:
        if p.stat().st_uid != os.getuid():
            continue
        parts = (p / 'cmdline').read_bytes().split(b'\0')
        text = b' '.join(parts).decode('utf-8', errors='replace')
        if str(ROOT) not in text or not any(t in text for t in ('install', 'strict_load', 'download', 'recovery_run')):
            continue
        result['own_recovery_processes'].append({'pid': int(p.name), 'cmd': text[:1200]})
    except (OSError, PermissionError):
        continue
result['gpu_samples'] = []
for i in range(2):
    raw = subprocess.run(['nvidia-smi', '--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total',
                          '--format=csv,noheader'], capture_output=True, text=True, timeout=15)
    result['gpu_samples'].append({'rc': raw.returncode, 'stdout': raw.stdout, 'stderr': raw.stderr})
    if i == 0:
        import time
        time.sleep(3)
apps = subprocess.run(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid,used_memory',
                       '--format=csv,noheader'], capture_output=True, text=True, timeout=15)
result['gpu_processes'] = {'rc': apps.returncode, 'stdout': apps.stdout, 'stderr': apps.stderr}
print(json.dumps(result, ensure_ascii=False, indent=2))
