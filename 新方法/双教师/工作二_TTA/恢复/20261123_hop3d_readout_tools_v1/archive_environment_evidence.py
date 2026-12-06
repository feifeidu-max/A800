"""Archive the verified environment receipts into this new experiment only."""
import hashlib
import json
from pathlib import Path
src = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1/reports')
dst = Path('/chencen005/users/duqifei/work2_hop3d_readout_20261123_v1/reports/environment_v1')
assert not dst.exists()
items = ['env_final_receipt_20261123_v1_a3.json', 'env_pip_freeze_20261123_v1_a3.txt',
         'env_interpreter_identity_20261123_v1_a1.json', 'env_cpu_check_20261123_v1_a2.json',
         'env_download_20261123_v1_retry_a1_verify.json']
raws = [(name, (src / name).read_bytes()) for name in items]
dst.mkdir(exist_ok=False)
rows = []
for name, raw in raws:
    with (dst / name).open('xb') as stream:
        stream.write(raw)
    rows.append({'name': name, 'bytes': len(raw), 'sha256': hashlib.sha256(raw).hexdigest()})
with (dst / 'index.json').open('x') as stream:
    json.dump({'schema_version': 1, 'files': rows, 'read_only_sources': True}, stream, indent=2)
print(json.dumps(rows, indent=2))
