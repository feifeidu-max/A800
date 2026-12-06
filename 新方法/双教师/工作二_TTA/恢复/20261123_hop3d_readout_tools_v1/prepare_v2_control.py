"""Create new v2 control helpers from the frozen v1 helper source."""
from pathlib import Path
base = Path(__file__).resolve().parent
out = base.parent / '20261123_hop3d_readout_tools_v2'
out.mkdir(exist_ok=False)
for name in ('stage_launcher.py', 'prepare_stage_plan.py', 'probe_experiment_status.py',
             'deploy_transfer_package.py', 'deploy_control_tools.py', 'read_stage_logs.py'):
    text = (base / name).read_text(encoding='utf-8')
    text = text.replace('work2_hop3d_readout_20261123_v1', 'work2_hop3d_readout_20261123_v2')
    text = text.replace('source_hop3d_20261123_v1', 'source_hop3d_20261123_v2')
    text = text.replace('20261123_hop3d_control_deployment_a1', '20261123_hop3d_control_deployment_v2_a1')
    if name == 'stage_launcher.py':
        text = text.replace("argv = ['/usr/bin/python3', '-I', '-B'", "argv = ['/usr/bin/python3', '-I', '-B'")
    with (out / name).open('x', encoding='utf-8', newline='\n') as stream:
        stream.write(text)
print(str(out))
