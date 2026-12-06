"""Read-only source dependency and CUDA toolchain inspection.

Never imports project code. Only parses imports from files that the actual
PT-v3m1 / PLA readout path loads, plus config discovery by filename/content.
"""
import ast
import hashlib
import json
import os
import re
import subprocess
import zipfile
from pathlib import Path

ROOT = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
REPO = ROOT / 'repo'
result = {'root': str(ROOT)}

# CUDA toolchain detail.
tc = ROOT / 'toolchains/cuda-11.8'
cuda = {'tree': []}
if tc.is_dir():
    for p in sorted(tc.iterdir()):
        cuda['tree'].append({'name': p.name, 'dir': p.is_dir(),
                             'bytes': p.stat().st_size if p.is_file() else None})
for rel in ('bin/nvcc', 'lib64/libcudart.so.11.0', 'include/cuda_runtime.h',
            'include/cub/cub.cuh', 'targets/x86_64-linux/include/cuda_runtime.h'):
    q = tc / rel
    cuda[rel] = {'exists': q.exists(), 'is_symlink': q.is_symlink(),
                 'resolved': os.path.realpath(q) if q.exists() else None,
                 'bytes': q.stat().st_size if q.exists() and q.is_file() else None}
nvcc = tc / 'bin/nvcc'
if nvcc.is_file():
    r = subprocess.run([str(nvcc), '--version'], capture_output=True, text=True, timeout=20)
    cuda['nvcc_version'] = {'rc': r.returncode, 'stdout': r.stdout.strip(),
                            'stderr': r.stderr.strip()[:400]}
for link in ('/usr/local/cuda', '/usr/local/cuda-11.8'):
    q = Path(link)
    cuda[link] = {'exists': q.exists(), 'resolved': os.path.realpath(q) if q.exists() else None}
result['cuda11_8'] = cuda

# Old incomplete flash wheel, read-only integrity report.
old = []
fa = ROOT / 'downloads/flash_attn'
if fa.is_dir():
    for p in sorted(fa.rglob('*.whl')):
        rec = {'path': str(p), 'bytes': p.stat().st_size,
               'sha256': hashlib.sha256(p.read_bytes()).hexdigest()}
        try:
            with zipfile.ZipFile(p) as z:
                bad = z.testzip()
                rec['zip_ok'] = bad is None
                rec['zip_members'] = len(z.namelist())
        except Exception as exc:
            rec['zip_ok'] = False
            rec['zip_error'] = repr(exc)[:300]
        old.append(rec)
result['old_flash_downloads'] = old

# Discover configs that reference the readout model / PLA.
config_hits = {}
for base in (REPO / 'configs', REPO / 'dual_teacher_v4'):
    if not base.is_dir():
        continue
    for p in base.rglob('*'):
        if p.is_file() and p.suffix in ('.py', '.yaml', '.yml', '.json', '.sh'):
            try:
                text = p.read_text(encoding='utf-8', errors='replace')
            except OSError:
                continue
            keys = [k for k in ('hop3d', 'HOP3D', 'point_transformer_v3m1', 'PLA',
                                'dual_teacher', 'readout') if k in text]
            if keys:
                config_hits[str(p.relative_to(ROOT))] = keys
result['config_hits'] = dict(sorted(config_hits.items())[:200])

# Parse imports only from pointcept model package + dual_teacher_v4 + repo/tools.
files = []
for base in (REPO / 'pointcept/pointcept/models', REPO / 'dual_teacher_v4'):
    if base.is_dir():
        files.extend(p for p in base.rglob('*.py') if p.is_file())
imports = {}
for p in files:
    try:
        tree = ast.parse(p.read_text(encoding='utf-8', errors='replace'))
    except (SyntaxError, OSError):
        continue
    mods = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods.update(a.name.split('.')[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            mods.add(node.module.split('.')[0])
    rel = str(p.relative_to(REPO))
    imports[rel] = sorted(mods)
result['imports_by_file'] = imports
third = sorted({m for mods in imports.values() for m in mods} - {
    'pointcept', 'dual_teacher_v4', 'tools', 'addict', 'os', 'sys', 'math',
    'torch', 'torchvision', 'numpy', 'scipy', 'functools', 'itertools',
    'collections', 'typing', 'copy', 'json', 'yaml', 'random', 'time',
    'datetime', 'logging', 'argparse', 'pathlib', 'warnings', 're', 'glob',
    'abc', 'dataclasses', 'enum', 'inspect', 'io', 'pickle', 'shutil',
    'subprocess', 'tempfile', 'traceback', 'tqdm', 'builtins', 'contextlib',
    'importlib', 'numbers', 'operator', 'string', 'struct', 'zipfile', 'cv2',
    'PIL', 'matplotlib', 'pandas', 'sklearn', 'open3d', 'plyfile', 'einops',
    'tensorboardX', 'sharedarray', 'h5py', 'yapf', 'uuid', 'hashlib', 'base64',
    'binascii', 'bisect', 'heapq', 'queue', 'socket', 'ssl', 'statistics',
    'textwrap', 'threading', 'unicodedata', 'urllib', 'weakref', 'zlib'})
result['third_party_modules'] = third

# Which model files the PT-v3m1 class/PLA wrapper live in.
key_files = {}
for p in files:
    try:
        text = p.read_text(encoding='utf-8', errors='replace')
    except OSError:
        continue
    hits = [k for k in ('flash_attn', 'spconv', 'torch_scatter', 'timm',
                        'torch_geometric', 'PDNorm', 'DropPath') if k in text]
    if hits:
        key_files[str(p.relative_to(REPO))] = hits
result['key_dependency_files'] = dict(sorted(key_files.items())[:120])

print(json.dumps(result, ensure_ascii=False, indent=2))
