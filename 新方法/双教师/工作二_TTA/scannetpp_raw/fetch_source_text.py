#!/usr/bin/env python3
"""Fetch a fixed minimal set of read-only source text into a fresh data directory."""
import base64
import hashlib
import json
from pathlib import Path
import subprocess

WORK = Path(__file__).resolve().parent.parent
OUT = WORK/'实验记录/20261109_scannetpp_raw/source_readonly_attempt1'
ROOT = '/duqifei/duqifei/fewshot/HOP3D'
EXPERIMENT = '/chencen005/users/duqifei/from_home/fewshot/HOP3D/exp/scannetpp'
SOURCES = {
    'cfg_k5_r1.py': EXPERIMENT+'/dualteach_pp_k5_regis1_bs2accum4_20260902/config.py',
    'cfg_k5_r2.py': EXPERIMENT+'/dualteach_pp_k5_regis2_bs2accum4_20260902/config.py',
    'scannetpp.py': ROOT+'/pointcept/datasets/scannetpp.py',
    'top100.py': ROOT+'/pointcept/datasets/preprocessing/scannetpp/metadata/semantic_benchmark/top100.py',
    'dataset_defaults.py': ROOT+'/pointcept/datasets/defaults.py',
    'model_default.py': ROOT+'/pointcept/models/default.py',
    'regis_k5_r1.txt': '/datasets/public/ScanNetpp/scpp_regis_5_10.txt',
    'regis_k1_r1.txt': '/datasets/public/ScanNetpp/scpp_regis_1_10.txt'}
if OUT.exists():
    raise ValueError('fresh evidence directory required')
OUT.mkdir(parents=True,exist_ok=False)
code='''import base64,hashlib,json
from pathlib import Path
result={}
for name,original in SOURCES_VALUE.items():
    path=Path(original)
    assert path.is_file() and path.stat().st_size<1000000
    raw=path.read_bytes()
    result[name]=dict(original=original,sha256=hashlib.sha256(raw).hexdigest(),data=base64.b64encode(raw).decode('ascii'))
print(json.dumps(result))
'''.replace('SOURCES_VALUE',repr(SOURCES))
result=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','a800','/usr/bin/python3.10 -I -B -'],
                      input=code,text=True,encoding='utf-8',capture_output=True,timeout=45)
if result.returncode:
    (OUT/'transport_error.txt').write_text(result.stderr,encoding='utf-8')
    raise SystemExit(result.returncode)
values=json.loads(result.stdout)
assert set(values)==set(SOURCES)
inventory={}
for name,value in values.items():
    raw=base64.b64decode(value['data'],validate=True)
    assert len(raw)<1000000 and hashlib.sha256(raw).hexdigest()==value['sha256']
    with (OUT/name).open('xb') as stream:stream.write(raw)
    inventory[name]=dict(original=value['original'],sha256=value['sha256'],bytes=len(raw))
with (OUT/'inventory.json').open('x',encoding='utf-8',newline='\n') as stream:
    json.dump(inventory,stream,indent=2);stream.write('\n')
print(json.dumps(dict(directory=str(OUT),files=inventory,query_gt_read=False,source_code_executed=False),ensure_ascii=False))
