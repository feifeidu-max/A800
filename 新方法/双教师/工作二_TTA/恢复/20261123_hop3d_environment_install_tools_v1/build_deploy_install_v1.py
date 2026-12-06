"""Build the remote deploy script for the staged install (detached, new names)."""
import base64
import hashlib
import sys
from pathlib import Path

DOWNLOAD_TAG = sys.argv[1] if len(sys.argv) > 1 else 'retry_a1'
INSTALL_TAG = sys.argv[2] if len(sys.argv) > 2 else 'a1'
HERE = Path(__file__).resolve().parent
payload = (HERE / 'env_install_20261123_v1.py').read_bytes()
sha = hashlib.sha256(payload).hexdigest()

template = '''"""Deploy and detached-launch the staged environment install."""
import base64
import datetime
import hashlib
import json
import os
import subprocess
from pathlib import Path

DOWNLOAD_TAG = %(download_tag)r
INSTALL_TAG = %(install_tag)r
ROOT = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
SCRIPT = ROOT / ('scripts/env_install_20261123_v1_' + INSTALL_TAG + '.py')
LOG = ROOT / ('logs/env_install_20261123_v1_' + INSTALL_TAG + '.log')
LAUNCH = ROOT / ('reports/env_install_20261123_v1_' + INSTALL_TAG + '_launch.json')
PAYLOAD = base64.b64decode(%(payload)r)
EXPECT_SHA = %(sha)r

if hashlib.sha256(PAYLOAD).hexdigest() != EXPECT_SHA:
    raise SystemExit('payload sha mismatch')
for p in (SCRIPT, LOG, LAUNCH):
    if p.exists():
        raise SystemExit('refusing to overwrite existing path: %%s' %% p)
done = ROOT / ('reports/env_download_20261123_v1_' + DOWNLOAD_TAG + '_done.json')
if not done.is_file():
    raise SystemExit('download receipt missing: %%s' %% done)
if json.loads(done.read_text()).get('status') != 'complete':
    raise SystemExit('download receipt is not complete')
# Refuse if any own process already runs from the recovery root.
own = []
for d in Path('/proc').iterdir():
    if not d.name.isdigit():
        continue
    try:
        if d.stat().st_uid != os.getuid():
            continue
        exe = os.readlink(str(d / 'exe'))
        cwd = os.readlink(str(d / 'cwd'))
        if str(ROOT) in exe or str(ROOT) in cwd:
            own.append({'pid': int(d.name), 'exe': exe, 'cwd': cwd})
    except (OSError, PermissionError):
        continue
if own:
    raise SystemExit('own recovery processes still running: %%r' %% own)
SCRIPT.write_bytes(PAYLOAD)
os.chmod(str(SCRIPT), 0o700)
env = os.environ.copy()
env.update({'PATH': '/usr/local/bin:/usr/bin:/bin',
            'HOME': str(ROOT / 'home_env_20261123_v1'),
            'TMPDIR': str(ROOT / 'downloads/tmp'),
            'LANG': 'C.UTF-8',
            'PYTHONUNBUFFERED': '1',
            'CUDA_VISIBLE_DEVICES': ''})
with LOG.open('xb') as log:
    proc = subprocess.Popen(['/usr/bin/python3', '-I', '-B', str(SCRIPT),
                             DOWNLOAD_TAG, INSTALL_TAG],
                            stdin=subprocess.DEVNULL, stdout=log,
                            stderr=subprocess.STDOUT, cwd=str(ROOT),
                            env=env, start_new_session=True)
record = {'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'download_tag': DOWNLOAD_TAG, 'install_tag': INSTALL_TAG,
          'script': str(SCRIPT), 'script_sha256': EXPECT_SHA,
          'pid': proc.pid, 'pgid': os.getpgid(proc.pid), 'log': str(LOG),
          'status': 'started'}
with LAUNCH.open('x') as f:
    json.dump(record, f, ensure_ascii=False, indent=2)
print(json.dumps(record, ensure_ascii=False, indent=2))
''' % {'payload': base64.b64encode(payload).decode('ascii'), 'sha': sha,
       'download_tag': DOWNLOAD_TAG, 'install_tag': INSTALL_TAG}

out = HERE / ('deploy_env_install_20261123_v1_' + INSTALL_TAG + '.py')
out.write_text(template, encoding='utf-8')
print(out, len(template), sha)
