"""Read only current GPU allocation and environment verification receipts."""
import datetime
import json
import subprocess
from pathlib import Path
root = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
r = {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(), 'reports': {}}
for name in ('env_final_receipt_20261123_v1_a2.json', 'env_install_20261123_v1_a1_progress.json',
             'env_install_20261123_v1_a1_done.json'):
    p = root / 'reports' / name
    r['reports'][name] = json.loads(p.read_text()) if p.is_file() else None
for gpu in (2, 7):
    cp = subprocess.run(['nvidia-smi', '-i', str(gpu), '--query-gpu=index,uuid,utilization.gpu,memory.used,memory.free',
                         '--format=csv,noheader'], capture_output=True, text=True, timeout=15)
    r['gpu' + str(gpu)] = {'rc': cp.returncode, 'stdout': cp.stdout, 'stderr': cp.stderr}
print(json.dumps(r, ensure_ascii=False, indent=2))
