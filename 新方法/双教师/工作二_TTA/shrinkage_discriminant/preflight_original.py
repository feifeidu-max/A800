#!/usr/bin/env python3
"""Run necessary synthetic checks in the unchanged original CPU environment."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_shrinkage_discriminant_20261109'
PYTHON = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--manifest-sha256', required=True)
parser.add_argument('--out', required=True)
args = parser.parse_args()
if len(args.manifest_sha256) != 64 or any(c not in '0123456789abcdef' for c in args.manifest_sha256):
    raise ValueError('external manifest SHA required')
out = Path(args.out)
if out.exists():
    raise ValueError('fresh preflight capture required')
code = '''import hashlib, json, os, subprocess, sys, time
from pathlib import Path
root = Path(ROOT_VALUE)
expected = MANIFEST_VALUE
for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[key] = '4'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
manifest_path = root/'plans_v1/code_manifest_v1.json'
assert sha(manifest_path) == expected
manifest = json.loads(manifest_path.read_text())
paths = {'core_sha256':'code_v1/operators.py','worker_sha256':'code_v1/run.py',
         'evaluator_sha256':'code_evaluate_v1/evaluate.py','dispatcher_sha256':'code_dispatch_v1/dispatch.py',
         'supervisor_sha256':'supervision_v1/supervise.py','protocol_sha256':'protocol_v1.md'}
for key,path in paths.items():
    assert sha(root/path) == manifest[key]
checks = []
for relative in ('code_v1/test_run.py','code_evaluate_v1/test_evaluate.py','code_dispatch_v1/test_dispatch.py'):
    before = time.monotonic()
    result = subprocess.run([sys.executable,'-I','-B',str(root/relative)],capture_output=True,text=True,timeout=45)
    checks.append(dict(path=relative,sha256=sha(root/relative),returncode=result.returncode,
                       seconds=time.monotonic()-before,stdout=result.stdout,stderr=result.stderr))
    if result.returncode:
        break
for key,path in paths.items():
    assert sha(root/path) == manifest[key]
import numpy as np
import torch
summary = dict(status='passed' if all(x['returncode']==0 for x in checks) and len(checks)==3 else 'failed',
               python=sys.version,numpy=str(np.__version__),torch=str(torch.__version__),checks=checks,
               manifest_sha256=expected,query_gt_read=False,source_forward_executed=False,
               real_support_fit_performed=False,automatic_launch=False)
print(json.dumps(summary,ensure_ascii=False))
raise SystemExit(0 if summary['status']=='passed' else 1)
'''.replace('ROOT_VALUE', repr(ROOT)).replace('MANIFEST_VALUE', repr(args.manifest_sha256))
result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', 'a800', PYTHON + ' -I -B -'],
                        input=code, text=True, encoding='utf-8', capture_output=True, timeout=220)
with out.open('x', encoding='utf-8', newline='\n') as stream:
    json.dump(dict(returncode=result.returncode,stdout=result.stdout,stderr=result.stderr), stream,
              ensure_ascii=False,indent=2,allow_nan=False)
    stream.write('\n')
print(result.stdout, end='')
if result.stderr:
    print(result.stderr, end='')
raise SystemExit(result.returncode)
