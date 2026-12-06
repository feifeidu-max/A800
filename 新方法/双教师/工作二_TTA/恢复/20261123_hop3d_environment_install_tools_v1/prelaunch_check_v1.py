"""Read-only pre-launch gate: no known installer, fresh dirs absent, GPU7 idle."""
import json
import os
import subprocess
from pathlib import Path

ROOT = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
out = {'utc': __import__('datetime').datetime.now(
    __import__('datetime').timezone.utc).isoformat()}
known = Path('/proc/474810')
out['known_installer_alive'] = known.is_dir()
out['install_done'] = json.loads((ROOT / 'reports/install_core_done.json').read_text()) \
    if (ROOT / 'reports/install_core_done.json').is_file() else None
out['download_dest_exists'] = (ROOT / 'downloads/hop3d_env_20261123_v1').exists()
out['download_script_exists'] = (ROOT / 'scripts/env_download_20261123_v1.py').exists()
out['download_log_exists'] = (ROOT / 'logs/env_download_20261123_v1.log').exists()
g = subprocess.run(['nvidia-smi', '-i', '7',
                    '--query-gpu=index,utilization.gpu,memory.used',
                    '--format=csv,noheader'], capture_output=True, text=True, timeout=20)
out['gpu7'] = {'rc': g.returncode, 'stdout': g.stdout.strip(), 'stderr': g.stderr.strip()[:300]}
apps = subprocess.run(['nvidia-smi', '-i', '7',
                       '--query-compute-apps=gpu_uuid,pid,used_memory',
                       '--format=csv,noheader'], capture_output=True, text=True, timeout=20)
out['gpu7_apps'] = {'rc': apps.returncode, 'stdout': apps.stdout.strip()}
own = []
for d in Path('/proc').iterdir():
    if not d.name.isdigit():
        continue
    try:
        if d.stat().st_uid != os.getuid():
            continue
        exe = os.readlink(str(d / 'exe'))
        cwd = os.readlink(str(d / 'cwd'))
        if str(ROOT) in exe or str(ROOT) in cwd:
            own.append({'pid': int(d.name), 'exe': exe, 'cwd': cwd,
                        'comm': (d / 'comm').read_text().strip()})
    except (OSError, PermissionError):
        continue
out['own_root_processes'] = own
print(json.dumps(out, ensure_ascii=False, indent=2))
