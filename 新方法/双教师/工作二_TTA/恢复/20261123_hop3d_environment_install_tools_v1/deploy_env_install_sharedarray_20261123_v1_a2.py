"""Deploy and detached-launch the SharedArray sdist install."""
import base64
import datetime
import hashlib
import json
import os
import subprocess
from pathlib import Path

DOWNLOAD_TAG = 'retry_a1'
TAG = 'a2'
ROOT = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
SCRIPT = ROOT / ('scripts/env_install_sharedarray_20261123_v1_' + TAG + '.py')
LOG = ROOT / ('logs/env_install_sharedarray_20261123_v1_' + TAG + '.log')
LAUNCH = ROOT / ('reports/env_install_sharedarray_20261123_v1_' + TAG + '_launch.json')
PAYLOAD = base64.b64decode('IiIiSW5zdGFsbCBTaGFyZWRBcnJheSBmcm9tIHRoZSB2ZXJpZmllZCBvZmZpY2lhbCBQeVBJIHNkaXN0LCB0aGVuIGltcG9ydC1jaGVjayBpdC4KClVzYWdlOiBlbnZfaW5zdGFsbF9zaGFyZWRhcnJheV8yMDI2MTEyM192MS5weSA8ZG93bmxvYWRfdGFnPiA8dGFnPgpPbmx5IHRoaXMgb25lIHBhY2thZ2UgaXMgaW5zdGFsbGVkOyAtLW5vLWJ1aWxkLWlzb2xhdGlvbi8tLW5vLWRlcHMga2VlcCB0aGUKYnVpbGQgbG9jYWwgdG8gdGhlIGFscmVhZHktcHJvdmlzaW9uZWQgZW52LiBUaGUgc2Rpc3QgU0hBMjU2IGlzIHJlLXZlcmlmaWVkLgoiIiIKaW1wb3J0IGRhdGV0aW1lCmltcG9ydCBoYXNobGliCmltcG9ydCBqc29uCmltcG9ydCBvcwppbXBvcnQgc3VicHJvY2VzcwppbXBvcnQgc3lzCmltcG9ydCB0aW1lCmZyb20gcGF0aGxpYiBpbXBvcnQgUGF0aAoKRE9XTkxPQURfVEFHID0gc3lzLmFyZ3ZbMV0gaWYgbGVuKHN5cy5hcmd2KSA+IDEgZWxzZSAncmV0cnlfYTEnClRBRyA9IHN5cy5hcmd2WzJdIGlmIGxlbihzeXMuYXJndikgPiAyIGVsc2UgJ2EyJwpST09UID0gUGF0aCgnL2NoZW5jZW4wMDUvdXNlcnMvZHVxaWZlaS93b3JrMl9yZWNvdmVyeV8yMDI2MTExOF92MScpCkVOViA9IFJPT1QgLyAnZW52cy9wb2ludGNlcHQnClBZID0gRU5WIC8gJ2Jpbi9weXRob24nClNESVNUID0gUk9PVCAvICgnZG93bmxvYWRzL2hvcDNkX2Vudl8yMDI2MTEyM192MV8nICsgRE9XTkxPQURfVEFHICsgJy9TaGFyZWRBcnJheS0zLjIuNC50YXIuZ3onKQpSRVBPUlRTID0gUk9PVCAvICdyZXBvcnRzJwpQUk9HUkVTUyA9IFJFUE9SVFMgLyAoJ2Vudl9pbnN0YWxsX3NoYXJlZGFycmF5XzIwMjYxMTIzX3YxXycgKyBUQUcgKyAnX3Byb2dyZXNzLmpzb24nKQpET05FID0gUkVQT1JUUyAvICgnZW52X2luc3RhbGxfc2hhcmVkYXJyYXlfMjAyNjExMjNfdjFfJyArIFRBRyArICdfZG9uZS5qc29uJykKRVhQRUNUX1NIQSA9ICdiOGI4ZDE4OTExMGMwMjNiOWRlNTAyZjkzOTZmZjI1OTFmNjYwZmIyYzk2MzdlYjEzZmNhZjIzMzEyN2U1MGJlJwoKZGVmIG5vdygpOgogICAgcmV0dXJuIGRhdGV0aW1lLmRhdGV0aW1lLm5vdyhkYXRldGltZS50aW1lem9uZS51dGMpLmlzb2Zvcm1hdCgpCgpkZWYgd3JpdGVfanNvbihwYXRoLCBvYmopOgogICAgdG1wID0gcGF0aC53aXRoX3N1ZmZpeChwYXRoLnN1ZmZpeCArICcudG1wLSVkJyAlIG9zLmdldHBpZCgpKQogICAgdG1wLndyaXRlX3RleHQoanNvbi5kdW1wcyhvYmosIGVuc3VyZV9hc2NpaT1GYWxzZSwgaW5kZW50PTIpLCBlbmNvZGluZz0ndXRmLTgnKQogICAgb3MucmVwbGFjZShzdHIodG1wKSwgc3RyKHBhdGgpKQoKaCA9IGhhc2hsaWIuc2hhMjU2KCkKd2l0aCBvcGVuKFNESVNULCAncmInKSBhcyBmOgogICAgZm9yIGNodW5rIGluIGl0ZXIobGFtYmRhOiBmLnJlYWQoNCAqIDEwMjQgKiAxMDI0KSwgYicnKToKICAgICAgICBoLnVwZGF0ZShjaHVuaykKZGlnZXN0ID0gaC5oZXhkaWdlc3QoKQppZiBkaWdlc3QgIT0gRVhQRUNUX1NIQToKICAgIHJhaXNlIFN5c3RlbUV4aXQoJ1NoYXJlZEFycmF5IHNkaXN0IHNoYSBtaXNtYXRjaDogJXMnICUgZGlnZXN0KQoKZW52ID0gb3MuZW52aXJvbi5jb3B5KCkKZW52LnVwZGF0ZSh7J1BJUF9DQUNIRV9ESVInOiBzdHIoUk9PVCAvICdwaXAtY2FjaGUtMjAyNjExMjNfdjEnKSwKICAgICAgICAgICAgJ1RNUERJUic6IHN0cihST09UIC8gJ2Rvd25sb2Fkcy90bXAnKSwKICAgICAgICAgICAgJ0NVREFfVklTSUJMRV9ERVZJQ0VTJzogJycsCiAgICAgICAgICAgICdPTVBfTlVNX1RIUkVBRFMnOiAnNCcsCiAgICAgICAgICAgICdNQVhfSk9CUyc6ICc0JywKICAgICAgICAgICAgJ1BJUF9ESVNBQkxFX1BJUF9WRVJTSU9OX0NIRUNLJzogJzEnLAogICAgICAgICAgICAnUFlUSE9OVU5CVUZGRVJFRCc6ICcxJ30pCnN0YXRlID0geydzdGFydGVkX3V0Yyc6IG5vdygpLCAndGFnJzogVEFHLCAnc2Rpc3QnOiBzdHIoU0RJU1QpLAogICAgICAgICAnc2Rpc3Rfc2hhMjU2JzogZGlnZXN0LCAnZXhwZWN0ZWRfc2hhMjU2JzogRVhQRUNUX1NIQSwKICAgICAgICAgJ3N0YXR1cyc6ICdydW5uaW5nJywgJ3N0YWdlcyc6IFtdfQp3cml0ZV9qc29uKFBST0dSRVNTLCBzdGF0ZSkKCmRlZiBydW4oY21kLCB0aW1lb3V0PTkwMCk6CiAgICB0MCA9IHRpbWUudGltZSgpCiAgICByID0gc3VicHJvY2Vzcy5ydW4oY21kLCBjYXB0dXJlX291dHB1dD1UcnVlLCB0ZXh0PVRydWUsIHRpbWVvdXQ9dGltZW91dCwKICAgICAgICAgICAgICAgICAgICAgICBlbnY9ZW52LCBjd2Q9c3RyKFJPT1QpKQogICAgcmV0dXJuIHsncmV0dXJuY29kZSc6IHIucmV0dXJuY29kZSwgJ3NlY29uZHMnOiByb3VuZCh0aW1lLnRpbWUoKSAtIHQwLCAzKSwKICAgICAgICAgICAgJ3N0ZG91dF90YWlsJzogci5zdGRvdXRbLTQwMDA6XSwgJ3N0ZGVycl90YWlsJzogci5zdGRlcnJbLTQwMDA6XX0KCmNtZCA9IFtzdHIoUFkpLCAnLUknLCAnLUInLCAnLW0nLCAncGlwJywgJ2luc3RhbGwnLAogICAgICAgJy0tZGlzYWJsZS1waXAtdmVyc2lvbi1jaGVjaycsICctLW5vLWlucHV0JywKICAgICAgICctLW5vLWJ1aWxkLWlzb2xhdGlvbicsICctLW5vLWRlcHMnLCAnLS1uby1pbmRleCcsCiAgICAgICAnLS1uby13YXJuLXNjcmlwdC1sb2NhdGlvbicsIHN0cihTRElTVCldCnJlYyA9IHsnbmFtZSc6ICdzaGFyZWRhcnJheV9zZGlzdCcsICdjb21tYW5kJzogY21kLCAnc3RhcnRlZF91dGMnOiBub3coKX0KdHJ5OgogICAgcmVjWydwaXAnXSA9IHJ1bihjbWQpCmV4Y2VwdCBzdWJwcm9jZXNzLlRpbWVvdXRFeHBpcmVkOgogICAgcmVjWydwaXAnXSA9IHsncmV0dXJuY29kZSc6IDEyNCwgJ3RpbWVvdXQnOiBUcnVlfQpyZWNbJ3BpcF9vayddID0gcmVjWydwaXAnXS5nZXQoJ3JldHVybmNvZGUnKSA9PSAwCmlmIHJlY1sncGlwX29rJ106CiAgICByZWNbJ2ltcG9ydF9jaGVjayddID0gcnVuKFtzdHIoUFkpLCAnLUknLCAnLUInLCAnLWMnLAogICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgJ2ltcG9ydCBTaGFyZWRBcnJheTsgcHJpbnQoU2hhcmVkQXJyYXkuX19maWxlX18pJ10sIHRpbWVvdXQ9MTIwKQogICAgcmVjWydpbXBvcnRfb2snXSA9IHJlY1snaW1wb3J0X2NoZWNrJ10uZ2V0KCdyZXR1cm5jb2RlJykgPT0gMAplbHNlOgogICAgcmVjWydpbXBvcnRfb2snXSA9IEZhbHNlCnJlY1snZW5kZWRfdXRjJ10gPSBub3coKQpzdGF0ZVsnc3RhZ2VzJ10uYXBwZW5kKHJlYykKc3RhdGVbJ3N0YXR1cyddID0gJ2NvbXBsZXRlJyBpZiByZWNbJ3BpcF9vayddIGFuZCByZWNbJ2ltcG9ydF9vayddIGVsc2UgJ2ZhaWxlZCcKc3RhdGVbJ2VuZGVkX3V0YyddID0gbm93KCkKd3JpdGVfanNvbihQUk9HUkVTUywgc3RhdGUpCndyaXRlX2pzb24oRE9ORSwgc3RhdGUpCnByaW50KGpzb24uZHVtcHMoeydzdGF0dXMnOiBzdGF0ZVsnc3RhdHVzJ10sICdwaXBfb2snOiByZWNbJ3BpcF9vayddLAogICAgICAgICAgICAgICAgICAnaW1wb3J0X29rJzogcmVjWydpbXBvcnRfb2snXX0sIGVuc3VyZV9hc2NpaT1GYWxzZSwgaW5kZW50PTIpKQo=')
EXPECT_SHA = '9ce9626aa67c3ab5b37fa90048314916e2d96f83fc0c6bee200dbde9c842e067'
if hashlib.sha256(PAYLOAD).hexdigest() != EXPECT_SHA:
    raise SystemExit('payload sha mismatch')
for p in (SCRIPT, LOG, LAUNCH):
    if p.exists():
        raise SystemExit('refusing to overwrite existing path: %s' % p)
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
    raise SystemExit('own recovery processes still running: %r' % own)
SCRIPT.write_bytes(PAYLOAD)
os.chmod(str(SCRIPT), 0o700)
env = os.environ.copy()
env.update({'PATH': '/usr/local/bin:/usr/bin:/bin',
            'HOME': str(ROOT / 'home_env_20261123_v1'),
            'TMPDIR': str(ROOT / 'downloads/tmp'),
            'LANG': 'C.UTF-8', 'PYTHONUNBUFFERED': '1',
            'CUDA_VISIBLE_DEVICES': ''})
with LOG.open('xb') as log:
    proc = subprocess.Popen(['/usr/bin/python3', '-I', '-B', str(SCRIPT),
                             DOWNLOAD_TAG, TAG],
                            stdin=subprocess.DEVNULL, stdout=log,
                            stderr=subprocess.STDOUT, cwd=str(ROOT),
                            env=env, start_new_session=True)
record = {'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
          'download_tag': DOWNLOAD_TAG, 'tag': TAG, 'script': str(SCRIPT),
          'script_sha256': EXPECT_SHA, 'pid': proc.pid,
          'pgid': os.getpgid(proc.pid), 'log': str(LOG), 'status': 'started'}
with LAUNCH.open('x') as f:
    json.dump(record, f, ensure_ascii=False, indent=2)
print(json.dumps(record, ensure_ascii=False, indent=2))
