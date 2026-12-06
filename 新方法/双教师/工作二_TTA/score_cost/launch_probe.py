#!/usr/bin/env python3
"""Run one fixed label-free diagnostic under the shared GPU7 lock."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

BASE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4')
ROOT = BASE / 'work2_score_cost_20261108'
HELPER = BASE / 'work2_native_semantics_20261107/code/dispatch_smoke.py'
HELPER_SHA = '9f56f87d45b2ce97331b7772e8c5f227ff9ca8c775b3d3c3ceca8c13997113ff'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--probe-sha256', required=True)
    args = parser.parse_args()
    probe = ROOT / 'diagnostics_v1/parity_probe.py'
    out = ROOT / 'runs/parity_probe_attempt1'
    if out.exists():
        raise ValueError('fresh diagnostic output required')
    if hashlib.sha256(probe.read_bytes()).hexdigest() != args.probe_sha256:
        raise ValueError('diagnostic code mismatch')
    if hashlib.sha256(HELPER.read_bytes()).hexdigest() != HELPER_SHA:
        raise ValueError('owned cleanup helper changed')
    spec = importlib.util.spec_from_file_location('_probe_owned_cleanup', str(HELPER))
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES='7', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
               OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1')
    command = ['/duqifei/duqifei/.conda/envs/pointcept/bin/python', '-I', '-B', str(probe),
               '--out-dir', str(out), '--worker-sha256', args.probe_sha256]
    started = time.monotonic()
    child = None
    with (BASE / 'work2_joint_20261106/runs/gpu7.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            child = subprocess.Popen(command, env=env, cwd=str(ROOT), start_new_session=True)
            try:
                rc = child.wait(timeout=330)
            except subprocess.TimeoutExpired:
                rc = 124
        finally:
            if child is not None:
                helper.stop_owned_child(child)
    print(json.dumps(dict(returncode=rc, elapsed_seconds=time.monotonic()-started,
                          query_gt_read=False, automatic_next_stage=False)), flush=True)
    return rc


if __name__ == '__main__':
    raise SystemExit(main())
