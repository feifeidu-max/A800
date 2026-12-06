"""Read three inverse-mapping source files into a new isolated text directory."""
import base64
import hashlib
import json
from pathlib import Path
import subprocess

WORK = Path(__file__).resolve().parent.parent
OUT = WORK / '实验记录/20261109_scannetpp_raw/source_inverse_readonly_attempt1'
ROOT = '/duqifei/duqifei/fewshot/HOP3D'
SOURCES = {name: ROOT + '/pointcept/' + relative for name, relative in (
    ('transform.py', 'datasets/transform.py'),
    ('utils.py', 'datasets/utils.py'),
    ('test.py', 'engines/test.py'))}
OUT.mkdir(parents=True, exist_ok=False)
code = '''import base64,hashlib,json
from pathlib import Path
values={}
for name,original in SOURCES_VALUE.items():
    path=Path(original)
    raw=path.read_bytes()
    assert len(raw)<1000000
    values[name]=dict(original=original,sha256=hashlib.sha256(raw).hexdigest(),data=base64.b64encode(raw).decode('ascii'))
print(json.dumps(values))
'''.replace('SOURCES_VALUE', repr(SOURCES))
result = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','a800','/usr/bin/python3.10 -I -B -'],
    input=code,text=True,encoding='utf-8',capture_output=True,timeout=45)
if result.returncode:
    (OUT/'error.txt').write_text(result.stderr,encoding='utf-8')
    raise SystemExit(result.returncode)
values=json.loads(result.stdout)
assert set(values)==set(SOURCES)
manifest={}
for name, value in values.items():
    raw=base64.b64decode(value['data'],validate=True)
    assert hashlib.sha256(raw).hexdigest()==value['sha256']
    with (OUT/name).open('xb') as stream: stream.write(raw)
    manifest[name]=dict(original=value['original'],sha256=value['sha256'],bytes=len(raw))
with (OUT/'inventory.json').open('x',encoding='utf-8') as stream: json.dump(manifest,stream,indent=2)
print(json.dumps(manifest))
