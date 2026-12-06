"""Install the downloaded HOP3D readout wheels in stages with CPU import checks.

Usage: env_install_20261123_v1.py <download_tag> <install_tag>
Never deletes files, never touches CUDA devices, never runs project code from
untrusted sources; only pip-installs the exact local wheels recorded in the
download receipt.
"""
import datetime
import importlib.metadata
import json
import os
import subprocess
import sys
import time
from pathlib import Path

DOWNLOAD_TAG = sys.argv[1] if len(sys.argv) > 1 else 'retry_a1'
INSTALL_TAG = sys.argv[2] if len(sys.argv) > 2 else 'a1'
ROOT = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
ENV = ROOT / 'envs/pointcept'
PY = ENV / 'bin/python'
SITE = ENV / 'lib/python3.8/site-packages'
DEST = ROOT / ('downloads/hop3d_env_20261123_v1_' + DOWNLOAD_TAG)
DONE_IN = ROOT / 'reports' / ('env_download_20261123_v1_' + DOWNLOAD_TAG + '_done.json')
REPORTS = ROOT / 'reports'
PROGRESS = REPORTS / ('env_install_20261123_v1_' + INSTALL_TAG + '_progress.json')
DONE_OUT = REPORTS / ('env_install_20261123_v1_' + INSTALL_TAG + '_done.json')
PIP_CACHE = ROOT / 'pip-cache-20261123_v1'

def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()

def write_json(path, obj):
    tmp = path.with_suffix(path.suffix + '.tmp-%d' % os.getpid())
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding='utf-8')
    os.replace(str(tmp), str(path))

download = json.loads(DONE_IN.read_text())
if download.get('status') != 'complete':
    raise SystemExit('download receipt is not complete: %s' % download.get('status'))
by_key = {f['key']: f for f in download['files']}
for key, rec in by_key.items():
    p = Path(rec['final_path'])
    if not p.is_file() or p.stat().st_size != rec['bytes']:
        raise SystemExit('missing/short wheel for %s: %s' % (key, p))

PIP_CACHE.mkdir(parents=True, exist_ok=True)
(ROOT / 'downloads/tmp').mkdir(parents=True, exist_ok=True)
env = os.environ.copy()
env.update({
    'PIP_CACHE_DIR': str(PIP_CACHE),
    'TMPDIR': str(ROOT / 'downloads/tmp'),
    'CUDA_VISIBLE_DEVICES': '',
    'OMP_NUM_THREADS': '4',
    'MAX_JOBS': '4',
    'PIP_DISABLE_PIP_VERSION_CHECK': '1',
    'PYTHONUNBUFFERED': '1',
})

def wheel(key):
    return str(Path(by_key[key]['final_path']))

STAGES = [
    dict(name='spconv_and_scatter',
         packages=[wheel('spconv-cu118'), wheel('torch-scatter')],
         imports='import spconv; import spconv.pytorch; import torch_scatter; '
                 'print("spconv", getattr(spconv, "__version__", "unknown")); '
                 'print("torch_scatter", getattr(torch_scatter, "__version__", "unknown"))'),
    dict(name='flash_attn',
         packages=[wheel('flash-attn')],
         imports='import torch; import flash_attn; print("flash_attn", flash_attn.__version__)'),
    dict(name='timm_geometric_and_utils',
         packages=[wheel('timm'), wheel('torch-geometric'), wheel('addict'),
                   wheel('yapf'), wheel('h5py')],
         imports='import timm, torch_geometric, addict, yapf, h5py; '
                 'from timm.models.layers import DropPath; '
                 'from torch_geometric.utils import scatter; '
                 'from torch_geometric.nn.pool import voxel_grid; '
                 'print("timm", timm.__version__); '
                 'print("torch_geometric", torch_geometric.__version__)'),
]

state = {'started_utc': now(), 'download_tag': DOWNLOAD_TAG, 'install_tag': INSTALL_TAG,
         'env': str(ENV), 'pip_cache': str(PIP_CACHE), 'status': 'running',
         'stages': [], 'python_version': None, 'pip_version': None}
write_json(PROGRESS, state)

def run(cmd, timeout=1800):
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, env=env,
                       cwd=str(ROOT))
    return {'returncode': r.returncode, 'seconds': round(time.time() - t0, 3),
            'stdout_tail': r.stdout[-4000:], 'stderr_tail': r.stderr[-4000:]}

pv = subprocess.run([str(PY), '-I', '-B', '-c', 'import sys;print(sys.version);print(sys.prefix)'],
                    capture_output=True, text=True, env=env)
state['python_version'] = pv.stdout.strip().splitlines()[:2]
pipv = subprocess.run([str(PY), '-I', '-B', '-m', 'pip', '--version'],
                      capture_output=True, text=True, env=env)
state['pip_version'] = pipv.stdout.strip()
write_json(PROGRESS, state)

for stage in STAGES:
    rec = {'name': stage['name'], 'packages': stage['packages'],
           'started_utc': now()}
    cmd = [str(PY), '-I', '-B', '-m', 'pip', 'install', '--disable-pip-version-check',
           '--no-input', '--timeout', '60', '--retries', '3',
           '--index-url', 'https://pypi.org/simple',
           '--no-warn-script-location'] + stage['packages']
    rec['command'] = cmd
    try:
        rec['pip'] = run(cmd, timeout=1800)
    except subprocess.TimeoutExpired:
        rec['pip'] = {'returncode': 124, 'timeout': True}
    rec['pip_ok'] = rec['pip'].get('returncode') == 0
    if rec['pip_ok']:
        try:
            rec['import_check'] = run([str(PY), '-I', '-B', '-c', stage['imports']], timeout=300)
        except subprocess.TimeoutExpired:
            rec['import_check'] = {'returncode': 124, 'timeout': True}
        rec['import_ok'] = rec['import_check'].get('returncode') == 0
    else:
        rec['import_ok'] = False
    rec['ended_utc'] = now()
    state['stages'].append(rec)
    state['status'] = 'running' if rec['pip_ok'] and rec['import_ok'] else 'failed'
    write_json(PROGRESS, state)
    if not (rec['pip_ok'] and rec['import_ok']):
        break

installed = sorted((d.metadata.get('Name', ''), d.version)
                   for d in importlib.metadata.distributions(path=[str(SITE)]))
state['installed_distributions'] = installed
state['ended_utc'] = now()
if state['status'] != 'failed':
    state['status'] = 'complete'
    py = subprocess.run([str(PY), '-I', '-B', '-c',
                         'import torch;print(torch.__version__);print(torch.version.cuda)'],
                        capture_output=True, text=True, env=env)
    state['torch_version'] = py.stdout.strip().splitlines()
write_json(PROGRESS, state)
write_json(DONE_OUT, state)
print(json.dumps({'status': state['status'],
                  'stages': [{'name': s['name'], 'pip_ok': s['pip_ok'],
                              'import_ok': s['import_ok']} for s in state['stages']],
                  'installed_count': len(installed)}, ensure_ascii=False, indent=2))
