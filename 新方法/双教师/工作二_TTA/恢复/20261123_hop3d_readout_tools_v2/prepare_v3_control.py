"""Create fresh v3 control tools, retaining previous experimental attempts."""
from pathlib import Path
base=Path(__file__).resolve().parent
out=base.parent/'20261123_hop3d_readout_tools_v3'
out.mkdir(exist_ok=False)
for name in ('stage_launcher.py','prepare_stage_plan.py','probe_experiment_status.py',
             'deploy_transfer_package.py','deploy_control_tools.py','read_stage_logs.py','fetch_small_artifacts.py'):
    text=(base/name).read_text(encoding='utf-8')
    text=text.replace('work2_hop3d_readout_20261123_v2','work2_hop3d_readout_20261123_v3')
    text=text.replace('source_hop3d_20261123_v2','source_hop3d_20261123_v3')
    text=text.replace('control_deployment_v2_a1','control_deployment_v3_a1')
    if name=='fetch_small_artifacts.py':
        text=text.replace("choices=('v1','v2'),default='v2'", "choices=('v1','v2','v3'),default='v3'")
    compile(text,str(out/name),'exec')
    (out/name).write_text(text,encoding='utf-8',newline='\n')
print(str(out))
