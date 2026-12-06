"""Write and run the engines import probe (new filenames only)."""
import base64
import hashlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
payload = (HERE / 'engine_import_check_20261123_v1.py').read_bytes()
sha = hashlib.sha256(payload).hexdigest()
template = '''"""Run the engines import probe under the venv interpreter."""
import base64
import datetime
import hashlib
import json
import os
import subprocess
from pathlib import Path

ROOT = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
TAG = 'a1'
SCRIPT = ROOT / ('scripts/env_engine_import_check_20261123_v1_' + TAG + '.py')
LOG = ROOT / ('logs/env_engine_import_check_20261123_v1_' + TAG + '.log')
REPORT = ROOT / ('reports/env_engine_import_check_20261123_v1_' + TAG + '.json')
PAYLOAD = base64.b64decode(%(payload)r)
EXPECT = %(sha)r
if hashlib.sha256(PAYLOAD).hexdigest() != EXPECT:
    raise SystemExit('payload sha mismatch')
for p in (SCRIPT, LOG, REPORT):
    if p.exists():
        raise SystemExit('refusing to overwrite %%s' %% p)
SCRIPT.write_bytes(PAYLOAD)
os.chmod(str(SCRIPT), 0o700)
env = os.environ.copy()
env.update({'CUDA_VISIBLE_DEVICES': '', 'PATH': '/usr/local/bin:/usr/bin:/bin',
            'HOME': str(ROOT / 'home_env_20261123_v1'),
            'TMPDIR': str(ROOT / 'downloads/tmp'), 'PYTHONUNBUFFERED': '1'})
cmd = [str(ROOT / 'envs/pointcept/bin/python'), '-I', '-B', str(SCRIPT)]
with LOG.open('xb') as log:
    r = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env,
                       cwd=str(ROOT), timeout=45)
rec = {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
       'script': str(SCRIPT), 'script_sha256': EXPECT, 'returncode': r.returncode,
       'log': str(LOG)}
REPORT.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps(rec, ensure_ascii=False, indent=2))
''' % {'payload': base64.b64encode(payload).decode('ascii'), 'sha': sha}
out = HERE / 'run_engine_import_check_a1.py'
out.write_text(template, encoding='utf-8')
print(out, sha)
