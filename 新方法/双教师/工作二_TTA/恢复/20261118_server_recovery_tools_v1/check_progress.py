"""Show only this recovery's task status and short installation log tails."""
import json
from pathlib import Path
root=Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
report={}
for name in ('install_core_progress.json','install_core_done.json','data_identity_verified.json'):
    path=root/'reports'/name
    if path.is_file():
        data=json.loads(path.read_text(encoding='utf-8'))
        if isinstance(data,dict):data={k:v for k,v in data.items() if k not in ('geometry_checks','support_checks')}
        report[name]=data
log=root/'logs/install_core_environment_v1.log'
if log.is_file():
    with log.open('rb') as stream:
        stream.seek(max(0,log.stat().st_size-7000))
        report['core_log_tail']=stream.read().decode('utf-8',errors='replace')
print(json.dumps(report,ensure_ascii=False,indent=2))
