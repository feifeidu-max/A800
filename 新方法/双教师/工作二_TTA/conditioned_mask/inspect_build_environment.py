#!/usr/bin/env python3
"""Read only the known toolchain prerequisites for a private CUDA extension build."""
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys

prefix = Path(sys.prefix)
packages = {}
for name in ('setuptools', 'wheel', 'ninja', 'torch', 'numpy'):
    try:
        packages[name] = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        packages[name] = None
files = ('bin/nvcc', 'include/cuda.h', 'include/cuda_runtime.h',
         'include/cuda_runtime_api.h', 'lib/libcudart.so', 'lib64/libcudart.so')
paths = {name: {'exists': (prefix/name).exists(), 'is_symlink': (prefix/name).is_symlink(),
                'resolved': str((prefix/name).resolve())} for name in files}
result = {'python': sys.version, 'prefix': str(prefix), 'packages': packages, 'cuda_paths': paths,
          'compiler': {}, 'gpu_forward': False, 'compiled': False}
for executable in (str(prefix/'bin/nvcc'), '/usr/bin/g++', '/usr/local/bin/ninja'):
    r = subprocess.run([executable, '--version'], capture_output=True, text=True, timeout=10)
    result['compiler'][executable] = {'returncode': r.returncode, 'stdout': r.stdout[:1500], 'stderr': r.stderr[:400]}
print(json.dumps(result, indent=2))
