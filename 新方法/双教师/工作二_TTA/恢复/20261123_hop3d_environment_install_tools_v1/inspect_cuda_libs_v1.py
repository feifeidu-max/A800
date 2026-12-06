"""Read-only CUDA toolchain library inventory and torch bundled CUDA libs."""
import json
from pathlib import Path

ROOT = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1')
out = {}
for sub in ('lib', 'lib64', 'bin'):
    d = ROOT / 'toolchains/cuda-11.8' / sub
    items = []
    if d.is_dir():
        for p in sorted(d.iterdir()):
            name = p.name
            if sub == 'bin' and name not in ('nvcc', 'ptxas', 'cicc', 'fatbinary'):
                continue
            if sub != 'bin' and not any(k in name for k in ('cudart', 'cublas', 'cudnn',
                                                            'curand', 'cusparse', 'nvrtc')):
                continue
            items.append({'name': name, 'symlink': p.is_symlink(),
                          'resolved': str(p.resolve()) if p.exists() else None,
                          'bytes': p.stat().st_size if p.exists() and p.is_file() else None})
    out[sub] = items
lib = ROOT / 'envs/pointcept/lib/python3.8/site-packages/torch/lib'
torchlibs = []
if lib.is_dir():
    for p in sorted(lib.iterdir()):
        if 'cudart' in p.name or 'cuda' in p.name or 'cublas' in p.name:
            torchlibs.append({'name': p.name, 'bytes': p.stat().st_size})
out['torch_lib'] = torchlibs
out['ld_library_path_has_cuda'] = None
print(json.dumps(out, ensure_ascii=False, indent=2))
