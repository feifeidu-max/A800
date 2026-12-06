"""Build a relay payload that runs the CPU import/construction check on the remote env."""
import base64
import hashlib
import sys
from pathlib import Path

TAG = sys.argv[1] if len(sys.argv) > 1 else 'a2'
HERE = Path(__file__).resolve().parent
payload = (HERE / 'pointcept_cpu_check_20261123_v1.py').read_bytes()
sha = hashlib.sha256(payload).hexdigest()

template = '''"""Write and run the CPU-only pointcept import check (new filenames only)."""
import base64
import datetime
import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
TAG = %(tag)r
SCRIPT = ROOT / ('scripts/env_cpu_check_20261123_v1_' + TAG + '.py')
REPORT = ROOT / ('reports/env_cpu_check_20261123_v1_' + TAG + '.json')
LOG = ROOT / ('logs/env_cpu_check_20261123_v1_' + TAG + '.log')
PAYLOAD = base64.b64decode(%(payload)r)
EXPECT_SHA = %(sha)r
if hashlib.sha256(PAYLOAD).hexdigest() != EXPECT_SHA:
    raise SystemExit('payload sha mismatch')
for p in (SCRIPT, REPORT, LOG):
    if p.exists():
        raise SystemExit('refusing to overwrite existing path: %%s' %% p)
SCRIPT.write_bytes(PAYLOAD)
os.chmod(str(SCRIPT), 0o700)
env = os.environ.copy()
env.update({'CUDA_VISIBLE_DEVICES': '', 'PYTHONUNBUFFERED': '1',
            'PATH': '/usr/local/bin:/usr/bin:/bin',
            'HOME': str(ROOT / 'home_env_20261123_v1'),
            'TMPDIR': str(ROOT / 'downloads/tmp')})
cmd = [str(ROOT / 'envs/pointcept/bin/python'), '-I', '-B', str(SCRIPT)]
t0 = datetime.datetime.now(datetime.timezone.utc)
with LOG.open('xb') as log:
    r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                       cwd=str(ROOT), timeout=45)
record = {'started_utc': t0.isoformat(),
          'ended_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'script': str(SCRIPT), 'script_sha256': EXPECT_SHA,
          'cmd': cmd, 'returncode': r.returncode, 'log': str(LOG)}
REPORT.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(record, ensure_ascii=False, indent=2))
''' % {'payload': base64.b64encode(payload).decode('ascii'), 'sha': sha, 'tag': TAG}
out = HERE / ('run_cpu_check_' + TAG + '.py')
out.write_text(template, encoding='utf-8')
print(out, len(template), sha)
