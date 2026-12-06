"""Download the exact HOP3D readout wheels into a fresh directory.

Stdlib only. Every attempt writes a new .attemptN.part file; failed files are
kept, never deleted. Progress and final receipts are written atomically.
"""
import datetime
import hashlib
import json
import os
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

TAG = sys.argv[1] if len(sys.argv) > 1 else 'retry_a1'
ROOT = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
DEST = ROOT / ('downloads/hop3d_env_20261123_v1_' + TAG)
REPORTS = ROOT / 'reports'
PROGRESS = REPORTS / ('env_download_20261123_v1_' + TAG + '_progress.json')
DONE = REPORTS / ('env_download_20261123_v1_' + TAG + '_done.json')

FILES = [
    dict(key='spconv-cu118', source='PyPI spconv-cu118==2.3.6 (cp38 manylinux2014)',
         name='spconv_cu118-2.3.6-cp38-cp38-manylinux_2_17_x86_64.manylinux2014_x86_64.whl',
         url='https://files.pythonhosted.org/packages/08/4d/764b9c0e702c224076f6cb4a2333f9bf240c1582690767169b7603602da5/spconv_cu118-2.3.6-cp38-cp38-manylinux_2_17_x86_64.manylinux2014_x86_64.whl',
         size=75864841,
         sha='462a18770099a9efe3e1c3f6a78ac051b2b78b0a13a136407df87788a427ec0e'),
    dict(key='torch-scatter', source='PyG official prebuilt torch-2.1.0+cu118 index',
         name='torch_scatter-2.1.2+pt21cu118-cp38-cp38-linux_x86_64.whl',
         url='https://data.pyg.org/whl/torch-2.1.0%2Bcu118/torch_scatter-2.1.2%2Bpt21cu118-cp38-cp38-linux_x86_64.whl',
         size=10158970, sha=None),
    dict(key='flash-attn', source='GitHub Dao-AILab/flash-attention release v2.5.8',
         name='flash_attn-2.5.8+cu118torch2.1cxx11abiFALSE-cp38-cp38-linux_x86_64.whl',
         url='https://github.com/Dao-AILab/flash-attention/releases/download/v2.5.8/flash_attn-2.5.8%2Bcu118torch2.1cxx11abiFALSE-cp38-cp38-linux_x86_64.whl',
         size=121738369, sha=None),
    dict(key='timm', source='PyPI timm==0.9.16',
         name='timm-0.9.16-py3-none-any.whl',
         url='https://files.pythonhosted.org/packages/68/99/2018622d268f6017ddfa5ee71f070bad5d07590374793166baa102849d17/timm-0.9.16-py3-none-any.whl',
         size=2249737,
         sha='bf5704014476ab011589d3c14172ee4c901fd18f9110a928019cac5be2945914'),
    dict(key='torch-geometric', source='PyPI torch-geometric==2.6.1',
         name='torch_geometric-2.6.1-py3-none-any.whl',
         url='https://files.pythonhosted.org/packages/03/9f/157e913626c1acfb3b19ce000b1a6e4e4fb177c0bc0ea0c67ca5bd714b5a/torch_geometric-2.6.1-py3-none-any.whl',
         size=1135632,
         sha='8faeb353f9655f7dbec44c5e0b44c721773bdfb279994da96b9b8b12fd30f427'),
    dict(key='addict', source='PyPI addict==2.4.0',
         name='addict-2.4.0-py3-none-any.whl',
         url='https://files.pythonhosted.org/packages/6a/00/b08f23b7d7e1e14ce01419a467b583edbb93c6cdb8654e54a9cc579cd61f/addict-2.4.0-py3-none-any.whl',
         size=3832,
         sha='249bb56bbfd3cdc2a004ea0ff4c2b6ddc84d53bc2194761636eb314d5cfa5dfc'),
    dict(key='yapf', source='PyPI yapf==0.40.2',
         name='yapf-0.40.2-py3-none-any.whl',
         url='https://files.pythonhosted.org/packages/66/c9/d4b03b2490107f13ebd68fe9496d41ae41a7de6275ead56d0d4621b11ffd/yapf-0.40.2-py3-none-any.whl',
         size=254707,
         sha='adc8b5dd02c0143108878c499284205adb258aad6db6634e5b869e7ee2bd548b'),
    dict(key='h5py', source='PyPI h5py==3.10.0 (cp38 manylinux2014)',
         name='h5py-3.10.0-cp38-cp38-manylinux_2_17_x86_64.manylinux2014_x86_64.whl',
         url='https://files.pythonhosted.org/packages/6b/31/b5965f76e0bb2b02f273d87ec9cb59c77b9864ac27a0078c4229baa45dfc/h5py-3.10.0-cp38-cp38-manylinux_2_17_x86_64.manylinux2014_x86_64.whl',
         size=4820627,
         sha='3074ec45d3dc6e178c6f96834cf8108bf4a60ccb5ab044e16909580352010a97'),
    dict(key='sharedarray', source='PyPI SharedArray==3.2.4 (sdist, install decision later)',
         name='SharedArray-3.2.4.tar.gz',
         url='https://files.pythonhosted.org/packages/a6/d2/6818d35a7abba9b2410813f2160630e125b12a52ca11acfd1fb0959433ad/SharedArray-3.2.4.tar.gz',
         size=19584,
         sha='b8b8d189110c023b9de502f9396ff2591f660fb2c9637eb13fcaf233127e50be'),
]

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp-%d' % os.getpid())
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(str(tmp), str(path))

def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()

def probe_zip(path):
    if path.suffix != '.whl':
        return {'zip_ok': None}
    try:
        with zipfile.ZipFile(path) as z:
            bad = z.testzip()
            names = z.namelist()
            meta = None
            for n in names:
                if n.endswith('.dist-info/METADATA'):
                    text = z.read(n).decode('utf-8', errors='replace')
                    fields = {}
                    for line in text.splitlines():
                        if line.startswith(('Name:', 'Version:', 'Requires-Python:')):
                            k, v = line.split(':', 1)
                            fields[k] = v.strip()
                    meta = fields
                    break
            return {'zip_ok': bad is None, 'zip_bad_member': bad,
                    'zip_members': len(names), 'wheel_metadata': meta}
    except Exception as exc:
        return {'zip_ok': False, 'zip_error': repr(exc)[:400]}

DEST.mkdir(parents=True, exist_ok=False)
assert not any(DEST.iterdir()), 'destination is not empty: %s' % DEST
REPORTS.mkdir(parents=True, exist_ok=True)
state = {'started_utc': now(), 'dest': str(DEST), 'status': 'running',
         'files': [], 'failed_attempts': []}
write_json(PROGRESS, state)

for spec in FILES:
    rec = {k: spec[k] for k in ('key', 'source', 'name', 'url', 'size', 'sha')}
    rec['started_utc'] = now()
    rec['attempts'] = []
    final = DEST / spec['name']
    success = False
    for attempt in range(1, 4):
        part = DEST / (spec['name'] + '.attempt%d.part' % attempt)
        info = {'attempt': attempt, 'part': str(part), 'started_utc': now()}
        try:
            req = urllib.request.Request(spec['url'], headers={
                'User-Agent': 'zcode-hop3d-env-recovery/20261123'})
            got = 0
            last_report = 0.0
            with urllib.request.urlopen(req, timeout=60) as resp, open(part, 'wb') as out:
                info['http_status'] = getattr(resp, 'status', None)
                info['final_url'] = resp.geturl()
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
                    got += len(chunk)
                    if time.time() - last_report > 5:
                        info['bytes'] = got
                        info['progress'] = round(100.0 * got / spec['size'], 2)
                        state['current'] = {'key': spec['key'], 'attempt': attempt,
                                            'bytes': got, 'progress': info['progress']}
                        write_json(PROGRESS, state)
                        last_report = time.time()
            info['bytes'] = got
            info['completed_utc'] = now()
            if got != spec['size']:
                raise RuntimeError('size mismatch: got %d expected %d' % (got, spec['size']))
            digest = sha256(part)
            info['sha256'] = digest
            if spec['sha'] and digest != spec['sha']:
                raise RuntimeError('sha256 mismatch: got %s expected %s' % (digest, spec['sha']))
            info.update(probe_zip(part))
            if info.get('zip_ok') is False:
                raise RuntimeError('zip integrity failed: %s' % info.get('zip_error'))
            os.replace(str(part), str(final))
            rec['final_path'] = str(final)
            rec['bytes'] = got
            rec['sha256'] = digest
            rec['zip_ok'] = info.get('zip_ok')
            rec['wheel_metadata'] = info.get('wheel_metadata')
            rec['final_url'] = info.get('final_url')
            success = True
            rec['attempts'].append(info)
            break
        except Exception as exc:
            info['error'] = repr(exc)[:600]
            info['completed_utc'] = now()
            rec['attempts'].append(info)
            state['failed_attempts'].append({'key': spec['key'], 'attempt': attempt,
                                             'part': str(part),
                                             'error': info['error']})
            write_json(PROGRESS, state)
            if attempt < 3:
                time.sleep(5)
    rec['status'] = 'complete' if success else 'failed'
    rec['ended_utc'] = now()
    state['files'].append(rec)
    state.pop('current', None)
    write_json(PROGRESS, state)
    if not success:
        break

state['ended_utc'] = now()
state['status'] = 'complete' if all(f['status'] == 'complete' for f in state['files']) \
    and len(state['files']) == len(FILES) else 'failed'
write_json(PROGRESS, state)
write_json(DONE, state)
print(json.dumps({'status': state['status'], 'files': [
    {'key': f['key'], 'status': f['status'], 'bytes': f.get('bytes'),
     'sha256': f.get('sha256'), 'zip_ok': f.get('zip_ok')} for f in state['files']],
    'failed_attempts': len(state['failed_attempts'])}, ensure_ascii=False, indent=2))
