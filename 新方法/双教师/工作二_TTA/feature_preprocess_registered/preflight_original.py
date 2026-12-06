#!/usr/bin/env python3
"""Check registered snapshots in the original CPU-only environment before launch."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

ROOT = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_feature_preprocess_registered_20261108')
assert os.environ.get('CUDA_VISIBLE_DEVICES') == ''
assert all(os.environ.get(k) == '4' for k in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'))
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
checks = []
for relative in ('code_v1/test_common.py','code_v1/test_select.py','code_v1/test_full.py','code_v1/test_evaluate.py','code_dispatch_v1/test_dispatch.py'):
    path = ROOT/relative
    result = subprocess.run([sys.executable,'-I','-B',str(path)], capture_output=True, text=True, timeout=40)
    print(result.stdout,end=''); print(result.stderr,end='')
    checks.append(dict(path=relative,sha256=sha(path),returncode=result.returncode))
    if result.returncode:
        raise SystemExit(result.returncode)
manifest = ROOT/'plans_v1/code_manifest_v1.json'
manifest_sha = sha(manifest)
assert manifest_sha == '9897cdfbbd0b9288bfab06234ace4405e77e617a1935cd65dae09b1854b64d5a'
value = json.loads(manifest.read_text())
path = ROOT/'code_v1/common.py'
assert sha(path) == value['common_sha256']
spec = importlib.util.spec_from_file_location('_registered_preflight_common',str(path))
common = importlib.util.module_from_spec(spec); spec.loader.exec_module(common)
identities = []
for regis in (2,3,4,5):
    args = SimpleNamespace(regis=regis,manifest=str(manifest),manifest_sha256=manifest_sha,
                           out_dir=str(ROOT/'runs'/('regis{}_preflight_not_created'.format(regis))))
    ctx = common.load_context(args,'select')
    plan, rows = common.load_plan(ctx)
    sealpath = Path(ctx['entry']['old_selection_dir'])/'selection_seal.json'
    common.bind(sealpath,ctx['entry']['old_selection_seal_sha256'])
    seal = common.read_json(sealpath)
    models = common.checked_npz(Path(ctx['entry']['old_selection_dir'])/'models.npz',seal['files']['models.npz'])
    assert hashlib.sha256(models['W'].tobytes()).hexdigest() == common.W_SHA
    identities.append(dict(regis=regis,physical_gpu=ctx['entry']['physical_gpu'],scenes=len(rows),
                           rows=ctx['entry']['rows'],rooms=ctx['entry']['rooms'],projection_sha256=common.W_SHA))
import torch
print(json.dumps(dict(status='passed',python=sys.version,torch=str(torch.__version__),checks=checks,
    manifest_sha256=manifest_sha,registrations=identities,query_gt_read=False,checkpoint_loaded=False,
    support_labels_read=False,source_forward_executed=False,fit_performed=False,automatic_launch=False),ensure_ascii=False))
