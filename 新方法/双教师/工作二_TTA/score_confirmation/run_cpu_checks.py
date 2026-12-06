#!/usr/bin/env python3
"""Run the unchanged five CPU checks against sealed production dependencies."""
import ast
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

BASE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4')
ROOT = BASE / 'work2_score_confirmation_20261108'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    manifest = json.loads((ROOT / 'code_manifest.json').read_text())
    for relative, key in (('code_v1/run.py', 'worker_sha256'),
                          ('code_v1/test_run.py', 'worker_test_sha256'),
                          ('code_dispatch_v1/dispatch.py', 'dispatcher_sha256'),
                          ('supervision_v1/supervise.py', 'supervisor_sha256'),
                          ('protocol_v1.md', 'protocol_sha256')):
        path = ROOT / relative
        if sha(path) != manifest[key]:
            raise ValueError('deployment SHA mismatch: ' + relative)
        if path.suffix == '.py':
            ast.parse(path.read_text(encoding='utf-8'), feature_version=(3, 8))
    fixture = ROOT / 'cpu_fixture_v1'
    fixture.mkdir(exist_ok=False)
    own = fixture / 'score_confirmation'
    own.mkdir()
    (own / 'run.py').symlink_to(ROOT / 'code_v1/run.py')
    shutil.copyfile(ROOT / 'code_v1/test_run.py', own / 'test_run.py')
    for name, project in (('score_calibration', 'work2_score_calibration_20261108'),
                          ('frozen_cache', 'work2_frozen_cache_20261108'),
                          ('random_discriminant', 'work2_random_discriminant_20261108')):
        (fixture / name).symlink_to(BASE / project / 'code_v1', target_is_directory=True)
    records = fixture / '实验记录'
    records.mkdir()
    for name, project in (('20261108_score_calibration', 'work2_score_calibration_20261108'),
                          ('20261108_random_discriminant', 'work2_random_discriminant_20261108')):
        folder = records / name
        folder.mkdir()
        selection = folder / 'select_attempt1'
        selection.mkdir()
        source = BASE / project / 'runs/select_attempt1'
        for member in ('selection_seal.json', 'summary.json', 'selection.json', 'support_oof.npz',
                       'models.npz', 'input_identity.json', 'runtime.json', 'cost.json'):
            shutil.copyfile(source / member, selection / member)
    folder = records / '20261107_sparse_confirmation'
    folder.mkdir()
    original = BASE / 'work2_sparse_confirmation_20261107'
    (folder / 'scene_plan.json').symlink_to(original / 'plans_v1/scene_plan.json')
    (folder / 'cache_attempt1').symlink_to(original / 'runs/cache_attempt1', target_is_directory=True)
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
               OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1')
    print('[CPU] python=' + sys.version.split()[0], flush=True)
    return subprocess.run([sys.executable, '-I', '-B', str(own / 'test_run.py'), '-v'],
                          cwd=str(ROOT), env=env, timeout=120).returncode


if __name__ == '__main__':
    raise SystemExit(main())
