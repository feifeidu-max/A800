"""Install SharedArray from the verified official PyPI sdist, then import-check it.

Usage: env_install_sharedarray_20261123_v1.py <download_tag> <tag>
Only this one package is installed; --no-build-isolation/--no-deps keep the
build local to the already-provisioned env. The sdist SHA256 is re-verified.
"""
import datetime
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

DOWNLOAD_TAG = sys.argv[1] if len(sys.argv) > 1 else 'retry_a1'
TAG = sys.argv[2] if len(sys.argv) > 2 else 'a2'
ROOT = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
ENV = ROOT / 'envs/pointcept'
PY = ENV / 'bin/python'
SDIST = ROOT / ('downloads/hop3d_env_20261123_v1_' + DOWNLOAD_TAG + '/SharedArray-3.2.4.tar.gz')
REPORTS = ROOT / 'reports'
PROGRESS = REPORTS / ('env_install_sharedarray_20261123_v1_' + TAG + '_progress.json')
DONE = REPORTS / ('env_install_sharedarray_20261123_v1_' + TAG + '_done.json')
EXPECT_SHA = 'b8b8d189110c023b9de502f9396ff2591f660fb2c9637eb13fcaf233127e50be'

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp-%d' % os.getpid())
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(str(tmp), str(path))

h = hashlib.sha256()
with open(SDIST, 'rb') as f:
    for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
        h.update(chunk)
digest = h.hexdigest()
if digest != EXPECT_SHA:
    raise SystemExit('SharedArray sdist sha mismatch: %s' % digest)

env = os.environ.copy()
env.update({'PIP_CACHE_DIR': str(ROOT / 'pip-cache-20261123_v1'),
            'TMPDIR': str(ROOT / 'downloads/tmp'),
            'CUDA_VISIBLE_DEVICES': '',
            'OMP_NUM_THREADS': '4',
            'MAX_JOBS': '4',
            'PIP_DISABLE_PIP_VERSION_CHECK': '1',
            'PYTHONUNBUFFERED': '1'})
state = {'started_utc': now(), 'tag': TAG, 'sdist': str(SDIST),
         'sdist_sha256': digest, 'expected_sha256': EXPECT_SHA,
         'status': 'running', 'stages': []}
write_json(PROGRESS, state)

def run(cmd, timeout=900):
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout,
                       env=env, cwd=str(ROOT))
    return {'returncode': r.returncode, 'seconds': round(time.time() - t0, 3),
            'stdout_tail': r.stdout[-4000:], 'stderr_tail': r.stderr[-4000:]}

cmd = [str(PY), '-I', '-B', '-m', 'pip', 'install',
       '--disable-pip-version-check', '--no-input',
       '--no-build-isolation', '--no-deps', '--no-index',
       '--no-warn-script-location', str(SDIST)]
rec = {'name': 'sharedarray_sdist', 'command': cmd, 'started_utc': now()}
try:
    rec['pip'] = run(cmd)
except subprocess.TimeoutExpired:
    rec['pip'] = {'returncode': 124, 'timeout': True}
rec['pip_ok'] = rec['pip'].get('returncode') == 0
if rec['pip_ok']:
    rec['import_check'] = run([str(PY), '-I', '-B', '-c',
                               'import SharedArray; print(SharedArray.__file__)'], timeout=120)
    rec['import_ok'] = rec['import_check'].get('returncode') == 0
else:
    rec['import_ok'] = False
rec['ended_utc'] = now()
state['stages'].append(rec)
state['status'] = 'complete' if rec['pip_ok'] and rec['import_ok'] else 'failed'
state['ended_utc'] = now()
write_json(PROGRESS, state)
write_json(DONE, state)
print(json.dumps({'status': state['status'], 'pip_ok': rec['pip_ok'],
                  'import_ok': rec['import_ok']}, ensure_ascii=False, indent=2))
