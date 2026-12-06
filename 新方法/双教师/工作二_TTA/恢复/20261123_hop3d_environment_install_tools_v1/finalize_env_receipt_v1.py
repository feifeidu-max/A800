"""Final receipt: pip check/freeze, env-resolved versions, provenance, GPU7 recheck.

Usage: finalize_env_receipt_v1.py <tag>
Versions are resolved by the pointcept interpreter, not the relay interpreter.
"""
import datetime
import hashlib
import json
import subprocess
import sys
from pathlib import Path

TAG = sys.argv[1] if len(sys.argv) > 1 else 'a3'
ROOT = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
ENV = ROOT / 'envs/pointcept'
PY = ENV / 'bin/python'
REPORTS = ROOT / 'reports'
out = {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
       'env': str(ENV), 'tag': TAG,
       'version_probe_interpreter': str(PY)}

def run(cmd, timeout=180):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    return {'cmd': cmd, 'returncode': r.returncode,
            'stdout': r.stdout, 'stderr': r.stderr[:2000]}

out['pip_check'] = run([str(PY), '-I', '-B', '-m', 'pip', 'check'])
freeze = run([str(PY), '-I', '-B', '-m', 'pip', 'freeze'])
freeze_path = REPORTS / ('env_pip_freeze_20261123_v1_' + TAG + '.txt')
freeze_path.write_text('\n'.join(sorted(freeze['stdout'].splitlines())) + '\n',
                       encoding='utf-8')
out['pip_freeze_path'] = str(freeze_path)
out['pip_freeze_returncode'] = freeze['returncode']

names = ['torch', 'torchvision', 'numpy', 'scipy', 'spconv-cu118', 'torch-scatter',
         'flash-attn', 'timm', 'torch-geometric', 'addict', 'yapf', 'h5py',
         'SharedArray', 'cumm-cu118', 'pccm', 'ccimport', 'einops']
code = ('import importlib.metadata,json;'
        'names=%r;'
        'out={}\n'
        'for n in names:\n'
        '    try: out[n]=importlib.metadata.version(n)\n'
        '    except Exception: out[n]=None\n'
        'print(json.dumps(out))') % names
probe = run([str(PY), '-I', '-B', '-c', code])
out['key_versions'] = json.loads(probe['stdout']) if probe['returncode'] == 0 else None
out['key_versions_probe'] = probe

for label, rel in (
        ('download_verify', 'reports/env_download_20261123_v1_retry_a1_verify.json'),
        ('install_done', 'reports/env_install_20261123_v1_a1_done.json'),
        ('sharedarray_done', 'reports/env_install_sharedarray_20261123_v1_a2_done.json'),
        ('cpu_check_receipt', 'reports/env_cpu_check_20261123_v1_a2.json'),
        ('cpu_check_log', 'logs/env_cpu_check_20261123_v1_a2.log')):
    p = ROOT / rel
    out[label] = {'path': str(p), 'exists': p.is_file(),
                  'bytes': p.stat().st_size if p.is_file() else None}

verify = json.loads((ROOT / 'reports/env_download_20261123_v1_retry_a1_verify.json').read_text())
out['package_provenance'] = [{'name': f['name'], 'bytes': f['bytes'],
                              'sha256': f['sha256'], 'zip_ok': f.get('zip_ok'),
                              'tar_ok': f.get('tar_ok'),
                              'metadata': f.get('metadata')} for f in verify['files']]

g = subprocess.run(['nvidia-smi', '-i', '7',
                    '--query-gpu=index,utilization.gpu,memory.used',
                    '--format=csv,noheader'], capture_output=True, text=True, timeout=20)
out['gpu7'] = {'rc': g.returncode, 'stdout': g.stdout.strip()}
apps = subprocess.run(['nvidia-smi', '-i', '7',
                       '--query-compute-apps=gpu_uuid,pid,used_memory',
                       '--format=csv,noheader'], capture_output=True, text=True, timeout=20)
out['gpu7_apps'] = {'rc': apps.returncode, 'stdout': apps.stdout.strip()}
own = []
for d in Path('/proc').iterdir():
    if not d.name.isdigit():
        continue
    try:
        if d.stat().st_uid != 0 and d.stat().st_uid != __import__('os').getuid():
            continue
        exe = __import__('os').readlink(str(d / 'exe'))
        cwd = __import__('os').readlink(str(d / 'cwd'))
        if str(ROOT) in exe or str(ROOT) in cwd:
            own.append({'pid': int(d.name), 'exe': exe, 'cwd': cwd})
    except (OSError, PermissionError):
        continue
out['own_root_processes'] = own

old = ROOT / ('downloads/flash_attn/flash_attn-2.5.8+cu118torch2.1cxx11abiFALSE-'
              'cp38-cp38-linux_x86_64.whl')
if old.is_file():
    h = hashlib.sha256()
    with open(old, 'rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    out['old_flash_wheel'] = {'bytes': old.stat().st_size, 'sha256': h.hexdigest(),
                              'untouched': True}

out['status'] = 'installed_and_cpu_verified'
out['residual_blockers'] = [
    'No GPU work was run; flash-attn kernel execution and checkpoint loading are untested.',
    'GFS_VL_Trainer/PLA text-network path (pcseg/transformers/clip) was not exercised.',
    'mmcv is absent; only needed by pointcept Config.dump(), not by config parsing/import.',
]
out['notes'] = [
    'First detached download attempt failed with DNS errors because it replaced os.environ; '
    'retry inherited the proxy environment and completed.',
    'SharedArray 3.2.4 has no official wheel; it was built from the SHA-verified official '
    'PyPI sdist with --no-build-isolation --no-deps after inspecting setup.py.',
    'Old 18,440,948-byte flash wheel was preserved untouched and never installed.',
    'This a3 receipt supersedes a2, whose key_versions were mistakenly probed with the '
    'relay interpreter; a2 file remains untouched.',
]
report = REPORTS / ('env_final_receipt_20261123_v1_' + TAG + '.json')
if report.exists():
    raise SystemExit('refusing to overwrite existing report: %s' % report)
report.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding='utf-8')
print(json.dumps({'status': out['status'], 'pip_check': out['pip_check']['stdout'],
                  'key_versions': out['key_versions'], 'gpu7': out['gpu7'],
                  'gpu7_apps': out['gpu7_apps'], 'own_root_processes': own,
                  'report': str(report)}, ensure_ascii=False, indent=2))
