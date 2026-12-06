"""Create a new immutable third build with a namespace-local naming correction."""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

RECOVERY = Path(__file__).resolve().parents[1]
old = RECOVERY / '20261123_hop3d_transfer_bundle_v2'
new = RECOVERY / '20261123_hop3d_transfer_bundle_v3'
assert not new.exists()
(new/'builder').mkdir(parents=True,exist_ok=False)
(new/'tools').mkdir(exist_ok=False)
for directory in ('builder','tools'):
    for p in sorted((old/directory).glob('*.py')):
        text=p.read_text(encoding='utf-8')
        text=text.replace('work2_hop3d_readout_20261123_v2','work2_hop3d_readout_20261123_v3')
        text=text.replace('source_hop3d_20261123_v2','source_hop3d_20261123_v3')
        if p.name=='build_hop3d_transfer_bundle.py':
            before='''            paths = getattr(module, "__path__", None)
            _require(paths is not None and len(tuple(paths)) > 0,
                     "imported Pointcept namespace has no path: " + name)
            for value in tuple(paths):'''
            after='''            namespace_paths = getattr(module, "__path__", None)
            _require(namespace_paths is not None and len(tuple(namespace_paths)) > 0,
                     "imported Pointcept namespace has no path: " + name)
            for value in tuple(namespace_paths):'''
            assert text.count(before)==1
            text=text.replace(before,after)
        compile(text,str(new/directory/p.name),'exec')
        (new/directory/p.name).write_text(text,encoding='utf-8',newline='\n')
base=RECOVERY.parent/'实验记录/20261123_hop3d_transfer'
cmd=[sys.executable,'-I','-B',str(new/'builder/build_hop3d_transfer_bundle.py'),
     '--baseline-sources',str(RECOVERY/'20261123_hop3d_baseline_sources_v1.json'),
     '--source-inventory',str(RECOVERY/'20261123_hop3d_eval_source_inventory_v1.json'),
     '--template-ledger',str(RECOVERY/'20261118_server_recovery_package_a2/payload/raw_four_settings/plans_v1/source_ledger.json'),
     '--protocol',str(base/'HOP3D读出迁移_固定协议_v1.md'),
     '--remote-root','/chencen005/users/duqifei/work2_hop3d_readout_20261123_v3',
     '--out',str(new/'out/work2_hop3d_readout_20261123_v3')]
cp=subprocess.run(cmd,check=True)
check=subprocess.run([sys.executable,'-I','-B',str(new/'tools/check_bundle.py'),
                      '--root',str(new/'out/work2_hop3d_readout_20261123_v3')],check=True)
print('third build ready',str(new))
