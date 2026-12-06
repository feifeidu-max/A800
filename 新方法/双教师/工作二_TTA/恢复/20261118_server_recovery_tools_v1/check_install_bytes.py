"""Read process state and byte progress for this recovery's own installer only."""
import json
from pathlib import Path
root=Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
record=json.loads((root/'reports/install_core_launch.json').read_text())
pid=record['pid']
report={'launcher_pid':pid,'launcher_exists':Path('/proc/%d'%pid).exists(),'temporary_downloads':[]}
for path in (root/'downloads/tmp').glob('pip-unpack-*/*'):
    if path.is_file():report['temporary_downloads'].append({'name':path.name,'bytes':path.stat().st_size})
report['temporary_downloads']=sorted(report['temporary_downloads'],key=lambda x:x['bytes'],reverse=True)[:10]
print(json.dumps(report,indent=2))
