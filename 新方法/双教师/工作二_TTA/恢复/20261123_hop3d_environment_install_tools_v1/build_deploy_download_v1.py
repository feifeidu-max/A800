"""Build the remote deploy script that writes and detached-launches the downloader.

Usage: python build_deploy_download_v1.py <tag>
The tag names every remote artifact; existing files are never overwritten.
"""
import base64
import hashlib
import sys
from pathlib import Path

TAG = sys.argv[1] if len(sys.argv) > 1 else 'retry_a1'
HERE = Path(__file__).resolve().parent
payload = (HERE / 'env_download_20261123_v1.py').read_bytes()
sha = hashlib.sha256(payload).hexdigest()

template = '''"""Deploy and detached-launch the 2026-11-23 environment wheel downloader."""
import base64
import datetime
import hashlib
import json
import os
import subprocess
from pathlib import Path

TAG = %(tag)r
ROOT = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
SCRIPT = ROOT / ('scripts/env_download_20261123_v1_' + TAG + '.py')
LOG = ROOT / ('logs/env_download_20261123_v1_' + TAG + '.log')
LAUNCH = ROOT / ('reports/env_download_20261123_v1_' + TAG + '_launch.json')
PAYLOAD = base64.b64decode(%(payload)r)
EXPECT_SHA = %(sha)r

if hashlib.sha256(PAYLOAD).hexdigest() != EXPECT_SHA:
    raise SystemExit('payload sha mismatch')
for p in (SCRIPT, LOG, LAUNCH):
    if p.exists():
        raise SystemExit('refusing to overwrite existing path: %%s' %% p)
SCRIPT.write_bytes(PAYLOAD)
os.chmod(str(SCRIPT), 0o700)
env = os.environ.copy()
env.update({'PATH': '/usr/local/bin:/usr/bin:/bin',
            'HOME': str(ROOT / 'home_env_20261123_v1'),
            'TMPDIR': str(ROOT / 'downloads/tmp'),
            'LANG': 'C.UTF-8',
            'PYTHONUNBUFFERED': '1'})
(ROOT / 'home_env_20261123_v1').mkdir(exist_ok=True)
with LOG.open('xb') as log:
    proc = subprocess.Popen(['/usr/bin/python3', '-I', '-B', str(SCRIPT), TAG],
                            stdin=subprocess.DEVNULL, stdout=log,
                            stderr=subprocess.STDOUT, cwd=str(ROOT),
                            env=env, start_new_session=True)
record = {'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'tag': TAG, 'script': str(SCRIPT), 'script_sha256': EXPECT_SHA,
          'pid': proc.pid, 'pgid': os.getpgid(proc.pid), 'log': str(LOG),
          'status': 'started'}
with LAUNCH.open('x') as f:
    json.dump(record, f, ensure_ascii=False, indent=2)
print(json.dumps(record, ensure_ascii=False, indent=2))
''' % {'payload': base64.b64encode(payload).decode('ascii'), 'sha': sha, 'tag': TAG}

out = HERE / ('deploy_env_download_20261123_v1_' + TAG + '.py')
out.write_text(template, encoding='utf-8')
print(out, len(template), sha)
