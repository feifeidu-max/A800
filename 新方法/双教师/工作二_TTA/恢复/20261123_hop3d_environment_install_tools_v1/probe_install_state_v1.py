"""Read-only preflight for the 2026-11-23 environment completion.

No writes, no GPU work, no broad process listing: only the known installer PID
from the old receipt plus own-user python processes located under the recovery
root. Full command lines are never printed.
"""
import datetime
import importlib.metadata
import json
import os
import shutil
import subprocess
import urllib.request
from pathlib import Path

ROOT = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
ENV = ROOT / 'envs/pointcept'
PY = ENV / 'bin/python'
out = {'utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
       'hostname': os.uname().nodename, 'read_only': True,
       'root': str(ROOT), 'env': str(ENV)}

out['storage'] = {p: dict(zip(('total', 'used', 'free'), shutil.disk_usage(p)))
                  for p in ('/chencen005', str(ROOT))}

# Known old installer pid from reports/install_core_launch.json.
known = {}
pid = 474810
p = Path('/proc/%d' % pid)
known['pid'] = pid
known['exists'] = p.is_dir()
if known['exists']:
    try:
        known['comm'] = (p / 'comm').read_text().strip()
    except OSError:
        known['comm'] = None
    try:
        status = {}
        for line in (p / 'status').read_text().splitlines():
            if line.split(':', 1)[0] in ('Name', 'State', 'Uid', 'Gid', 'PPid'):
                status[line.split(':', 1)[0]] = line.split(':', 1)[1].strip()
        known['status'] = status
        known['pgid'] = os.getpgid(pid)
    except OSError as exc:
        known['error'] = repr(exc)
out['known_installer_pid'] = known

# Own-user python processes whose exe/cwd is inside the recovery root.
own = []
for d in Path('/proc').iterdir():
    if not d.name.isdigit():
        continue
    try:
        if d.stat().st_uid != os.getuid():
            continue
        exe = os.readlink(str(d / 'exe'))
        cwd = os.readlink(str(d / 'cwd'))
        rec = {'pid': int(d.name), 'exe': exe, 'cwd': cwd,
               'comm': (d / 'comm').read_text().strip()}
        if str(ROOT) in exe or str(ROOT) in cwd or str(ENV) in exe or str(ENV) in cwd:
            own.append(rec)
    except (OSError, PermissionError):
        continue
out['own_root_processes'] = own

# GPU 7 only, two close samples.
def run(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
    return {'rc': r.returncode, 'stdout': r.stdout.strip(), 'stderr': r.stderr.strip()[:500]}

out['gpu7'] = [run(['nvidia-smi', '-i', '7',
                    '--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total',
                    '--format=csv,noheader'])]
out['gpu7'].append(run(['nvidia-smi', '-i', '7',
                        '--query-compute-apps=gpu_uuid,pid,used_memory',
                        '--format=csv,noheader']))

# Interpreter + distributions.
if PY.is_file():
    out['python'] = run([str(PY), '-I', '-B', '-c',
                         'import sys;print(sys.version);print(sys.prefix)'])
    out['pip'] = run([str(PY), '-I', '-B', '-m', 'pip', '--version'])
    site = ENV / 'lib/python3.8/site-packages'
    out['distributions'] = sorted((dd.metadata.get('Name', ''), dd.version)
                                  for dd in importlib.metadata.distributions(path=[str(site)]))
else:
    out['python'] = {'missing': str(PY)}

# CUDA 11.8 toolchain inventory (names/sizes only).
out['cuda'] = {}
for base in (ROOT / 'toolchains', Path('/usr/local')):
    if not base.is_dir():
        continue
    hits = []
    for name in ('nvcc', 'libcudart.so.11.0', 'cuda-11.8', 'cuda'):
        q = base / name
        if q.exists():
            hits.append({'path': str(q), 'is_dir': q.is_dir(),
                         'bytes': q.stat().st_size if q.is_file() else None})
    out['cuda'][str(base)] = hits
nv = [x['path'] for v in out['cuda'].values() for x in v if x['path'].endswith('nvcc')]
out['cuda']['nvcc_version'] = run([nv[0], '--version']) if nv else None
out['cuda']['torch_build'] = None
if PY.is_file():
    out['cuda']['torch_build'] = run([str(PY), '-I', '-B', '-c',
                                      'import torch;print(torch.__version__);print(torch.version.cuda);'
                                      'print(torch.backends.cudnn.version())'])

# Directory shape (depth 2, counts only).
shape = {}
for base in (ROOT,):
    for child in sorted(base.iterdir()):
        if child.is_dir():
            entries = list(child.iterdir())
            shape[str(child.relative_to(ROOT))] = {'entries': len(entries),
                                                   'children': [c.name for c in entries[:40]]}
out['root_shape'] = shape

# Reachability of the exact wheel sources (headers only).
urls = {
    'spconv': 'https://files.pythonhosted.org/packages/08/4d/764b9c0e702c224076f6cb4a2333f9bf240c1582690767169b7603602da5/spconv_cu118-2.3.6-cp38-cp38-manylinux_2_17_x86_64.manylinux2014_x86_64.whl',
    'timm': 'https://files.pythonhosted.org/packages/68/99/2018622d268f6017ddfa5ee71f070bad5d07590374793166baa102849d17/timm-0.9.16-py3-none-any.whl',
    'torch_scatter': 'https://data.pyg.org/whl/torch-2.1.0%2Bcu118/torch_scatter-2.1.2%2Bpt21cu118-cp38-cp38-linux_x86_64.whl',
    'flash_attn': 'https://github.com/Dao-AILab/flash-attention/releases/download/v2.5.8/flash_attn-2.5.8%2Bcu118torch2.1cxx11abiFALSE-cp38-cp38-linux_x86_64.whl',
}
net = {}
for key, url in urls.items():
    rec = {}
    try:
        req = urllib.request.Request(url, method='HEAD')
        with urllib.request.urlopen(req, timeout=25) as resp:
            rec = {'status': resp.status, 'length': resp.headers.get('Content-Length'),
                   'final_url': resp.geturl()}
    except Exception as exc:
        rec = {'error': repr(exc)[:500]}
    net[key] = rec
out['http_head'] = net

print(json.dumps(out, ensure_ascii=False, indent=2))
