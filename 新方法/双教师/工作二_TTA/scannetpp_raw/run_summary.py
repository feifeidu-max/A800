"""Deploy and run the four-setting summarizer on the server, then print its report."""
import base64
import json
from pathlib import Path
import subprocess

WORK = Path(__file__).resolve().parent.parent
ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_raw_four_settings_20261109'
source = (WORK / 'scannetpp_raw' / 'summarize_four.py').read_bytes()
payload = base64.b64encode(source).decode('ascii')
code = '''import base64,os,runpy
from pathlib import Path
root=Path(ROOT_VALUE)
tools=root/'tools'
tools.mkdir(exist_ok=True)
path=tools/'summarize_four.py'
path.write_bytes(base64.b64decode(PAYLOAD_VALUE,validate=True))
runpy.run_path(str(path),run_name='__main__')
'''.replace('ROOT_VALUE', repr(ROOT)).replace('PAYLOAD_VALUE', repr(payload))
result = subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15','a800','/usr/bin/python3.10 -I -B -'],
                        input=code, text=True, encoding='utf-8', capture_output=True, timeout=120)
print(result.stdout)
if result.returncode:
    print(result.stderr[-3000:])
    raise SystemExit(result.returncode)
