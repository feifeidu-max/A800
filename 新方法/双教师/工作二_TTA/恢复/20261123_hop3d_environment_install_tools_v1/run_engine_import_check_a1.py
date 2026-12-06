"""Run the engines import probe under the venv interpreter."""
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
PAYLOAD = base64.b64decode('IiIiQ1BVLW9ubHkgaW1wb3J0IHByb2JlIGZvciBwb2ludGNlcHQgZW5naW5lcy90ZXN0ZXIgcGF0aCAobm8gY29tcGlsZSwgbm8gR1BVKS4iIiIKaW1wb3J0IGltcG9ydGxpYgppbXBvcnQganNvbgppbXBvcnQgb3MKaW1wb3J0IHN5cwppbXBvcnQgdHJhY2ViYWNrCgpST09UID0gJy9jaGVuY2VuMDA1L3VzZXJzL2R1cWlmZWkvd29yazJfcmVjb3ZlcnlfMjAyNjExMThfdjEnCnN5cy5wYXRoLmluc2VydCgwLCBST09UICsgJy9yZXBvJykKb3V0ID0geydjdWRhX3Zpc2libGVfZGV2aWNlcyc6IG9zLmVudmlyb24uZ2V0KCdDVURBX1ZJU0lCTEVfREVWSUNFUycpLAogICAgICAgJ3B5dGhvbic6IHN5cy52ZXJzaW9uLCAnY2hlY2tzJzoge319CmZvciBuYW1lIGluICgncG9pbnRjZXB0LmVuZ2luZXMudGVzdCcsCiAgICAgICAgICAgICAncG9pbnRjZXB0LmVuZ2luZXMuaG9va3MuZXZhbHVhdG9yJywKICAgICAgICAgICAgICdwb2ludGNlcHQuZW5naW5lcy50cmFpbicsCiAgICAgICAgICAgICAncG9pbnRjZXB0LmVuZ2luZXMuZGVmYXVsdHMnKToKICAgIHRyeToKICAgICAgICBpbXBvcnRsaWIuaW1wb3J0X21vZHVsZShuYW1lKQogICAgICAgIG91dFsnY2hlY2tzJ11bbmFtZV0gPSB7J29rJzogVHJ1ZX0KICAgIGV4Y2VwdCBFeGNlcHRpb24gYXMgZXhjOgogICAgICAgIG91dFsnY2hlY2tzJ11bbmFtZV0gPSB7J29rJzogRmFsc2UsICdlcnJvcic6IHJlcHIoZXhjKVs6ODAwXSwKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICd0cmFjZWJhY2tfdGFpbCc6IHRyYWNlYmFjay5mb3JtYXRfZXhjKClbLTE2MDA6XX0KcHJpbnQoanNvbi5kdW1wcyhvdXQsIGVuc3VyZV9hc2NpaT1GYWxzZSwgaW5kZW50PTIpKQo=')
EXPECT = '6fc9908e3a99d98d374eb742fabab0920564a8d09f5aae5b00c3f65252adc6a4'
if hashlib.sha256(PAYLOAD).hexdigest() != EXPECT:
    raise SystemExit('payload sha mismatch')
for p in (SCRIPT, LOG, REPORT):
    if p.exists():
        raise SystemExit('refusing to overwrite %s' % p)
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
