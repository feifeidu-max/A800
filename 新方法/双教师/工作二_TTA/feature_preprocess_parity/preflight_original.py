#!/usr/bin/env python3
"""Run bounded CPU compatibility checks for the new probe in the original environment."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_feature_preprocess_parity_20261108')
assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
assert all(os.environ.get(key) == '4' for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'))
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
checks = []
for relative in ('code_v1/test_run.py', 'code_dispatch_v1/test_dispatch.py'):
    path = ROOT / relative
    result = subprocess.run([sys.executable, '-I', '-B', str(path)], capture_output=True, text=True, timeout=35)
    print(result.stdout, end='')
    print(result.stderr, end='')
    checks.append(dict(path=relative, sha256=sha(path), returncode=result.returncode))
    if result.returncode:
        raise SystemExit(result.returncode)
result = subprocess.run([sys.executable, '-I', '-B', str(ROOT/'code_v1/run.py'), '--help'], capture_output=True, text=True, timeout=15)
assert result.returncode == 0, result.stderr
import torch
for name in ('are_deterministic_algorithms_enabled', 'is_deterministic_algorithms_warn_only_enabled', 'get_float32_matmul_precision'):
    assert callable(getattr(torch, name))
spec = importlib.util.spec_from_file_location('_parity_cpu_preflight', str(ROOT/'code_dispatch_v1/dispatch.py'))
dispatch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dispatch)
manifest = ROOT/'plans_v1/code_manifest_v1.json'
specification = dispatch.specification(1, 1, manifest, sha(manifest))
assert len(specification['inputs']) == 17 and specification['physical_gpu'] == 7
assert specification['wall_seconds'] == 600 and specification['outer_wall_seconds'] == 630
assert specification['automatic_next_stage'] is False
print(json.dumps(dict(status='passed', checks=checks, torch=str(torch.__version__), python=sys.version,
                     specification_inputs=17, manifest_sha256=sha(manifest),
                     query_labels_read=False, model_loaded=False, source_forward_executed=False,
                     gpu_process_started=False, automatic_launch=False), ensure_ascii=False))
