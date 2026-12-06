"""Relay trusted local Python to a800 through stdin with exclusive local receipts."""
import argparse
import datetime
import hashlib
import json
import shlex
import subprocess
import sys
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--script', required=True)
p.add_argument('--out', required=True)
p.add_argument('--python', default='/usr/bin/python3')
p.add_argument('--timeout', type=int, default=55)
p.add_argument('--arg', action='append', default=[])
a = p.parse_args()
sys.stdout.reconfigure(encoding='utf-8')
source = Path(a.script).read_bytes()
out = Path(a.out)
out.mkdir(parents=True, exist_ok=False)
command = [a.python, '-I', '-B', '-', *a.arg]
receipt = {'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
           'script': str(Path(a.script).resolve()), 'script_sha256': hashlib.sha256(source).hexdigest(),
           'ssh_target': 'a800', 'remote_command': command}
try:
    with (out / 'stdout.txt').open('xb') as stdout, (out / 'stderr.txt').open('xb') as stderr:
        completed = subprocess.run(['ssh', '-o', 'ConnectTimeout=20', 'a800',
                                    ' '.join(shlex.quote(v) for v in command)],
                                   input=source, stdout=stdout, stderr=stderr, timeout=a.timeout)
    receipt['returncode'] = completed.returncode
except subprocess.TimeoutExpired:
    receipt['returncode'] = 124
    receipt['local_timeout'] = True
receipt['ended_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
(out / 'receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(receipt, ensure_ascii=False, indent=2))
raise SystemExit(receipt['returncode'])
