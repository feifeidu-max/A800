#!/usr/bin/env python
"""Dispatch exactly one manually requested stage with a persistent budget record."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

ROOT = Path('/duqifei/duqifei/fewshot/HOP3D')
WORK = ROOT / 'dual_teacher_v4/work2_selective_20261106'
OLD = ROOT / 'dual_teacher_v4/work2_joint_20261106'
PYTHON = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
CONFIG = ROOT / 'dual_teacher_v4/work2/cfg_regis1.py'
WEIGHT = ROOT / 'exp/scannet200/dualteach_f2_anchor_v2a12_k5_regis1_20260902/model/regis1_model_last.pth'
GPU_STAGES = {'bank', 'dev', 'locked'}
LIMIT_DEVELOPMENT = 7200.0


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    os.replace(str(temp), str(path))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def alive(pid, marker):
    try:
        proc = Path('/proc') / str(int(pid))
        argv = (proc / 'cmdline').read_bytes().split(b'\0')
        state = (proc / 'stat').read_text().rsplit(')', 1)[1].split()[0]
        return proc.stat().st_uid == os.getuid() and str(marker).encode() in argv and state not in ('Z', 'X')
    except (OSError, ValueError):
        return False


def specification(stage, remaining):
    code, runs = WORK / 'code', WORK / 'runs'
    common = ['--config-file', str(CONFIG), '--weight', str(WEIGHT),
              '--extractor-code', str(OLD / 'code')]
    if stage == 'tests':
        return [PYTHON, str(code / 'run_tests.py'), '--out', str(runs / 'unit_tests.json')], ['run_tests.py']
    if stage == 'bank':
        args = common + ['--old-bank-dir', str(OLD / 'runs/bank_k5r1'), '--out-dir', str(runs / 'bank'),
                         '--seed', '20261106', '--wall-budget-seconds', str(max(1, int(remaining) - 30))]
        return [PYTHON, str(code / 'coverage_memory.py')] + args, ['coverage_memory.py']
    if stage in ('dev', 'locked'):
        partition = 'development' if stage == 'dev' else 'locked_validation'
        args = common + ['--old-bank-dir', str(OLD / 'runs/bank_k5r1'), '--bank-dir', str(runs / 'bank'),
                         '--split-plan', str(code / 'redesign_base_split.json'), '--partition', partition,
                         '--out-dir', str(runs / stage), '--seed', '20261106',
                         '--wall-budget-seconds', str(max(1, int(remaining) - 30))]
        if stage == 'locked':
            args += ['--freeze-file', str(runs / 'selection/frozen.json')]
        return [PYTHON, str(code / 'cache_development.py')] + args, ['cache_development.py', 'evidence_solver.py']
    if stage == 'selection':
        return [PYTHON, str(code / 'select_development.py'), '--cache-dir', str(runs / 'dev'),
                '--bank-dir', str(runs / 'bank'), '--split-plan', str(code / 'redesign_base_split.json'),
                '--out-dir', str(runs / 'selection'), '--extractor-code', str(OLD / 'code')], ['select_development.py', 'evidence_solver.py']
    raise ValueError(stage)


def previous_gpu_seconds(jobs):
    seconds = 0.0
    for stage in GPU_STAGES:
        path = jobs / (stage + '.json')
        if path.exists():
            row = json.loads(path.read_text())
            if row.get('status') == 'running':
                raise RuntimeError('A GPU stage still has a running status: ' + stage)
            seconds += float(row.get('elapsed_seconds', 0.0))
    return seconds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('stage', choices=('tests', 'bank', 'dev', 'selection', 'locked'))
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--status', action='store_true')
    args = parser.parse_args()
    jobs = WORK / 'runs/jobs'
    jobs.mkdir(parents=True, exist_ok=True)
    state_path, spec_path = jobs / (args.stage + '.json'), jobs / (args.stage + '.launch.json')
    log_path = jobs / (args.stage + '.log')
    if args.status:
        print(state_path.read_text() if state_path.exists() else json.dumps(dict(stage=args.stage, status='not_started')))
        return 0
    if args.worker:
        spec = json.loads(spec_path.read_text())
        info = dict(stage=args.stage, pid=os.getpid(), started_unix=time.time(), status='running',
                    log=str(log_path), gpu='7' if spec['gpu_stage'] else None,
                    budget_remaining_at_start=spec['timeout_seconds'], launch_sha256=sha(spec_path))
        save(state_path, info)
        lock = None
        child = None
        try:
            for name, expected in spec['source_sha256'].items():
                if sha(WORK / 'code' / name) != expected:
                    raise RuntimeError('Launch source changed: ' + name)
            if spec['gpu_stage']:
                lock = (OLD / 'runs/gpu7.lock').open('a')
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES='7', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                       OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1',
                       SELECTIVE_SPLIT_PLAN=str(WORK / 'code/redesign_base_split.json'),
                       SELECTIVE_EXTRACTOR_CODE=str(OLD / 'code'),
                       SELECTIVE_OLD_BANK_DIR=str(OLD / 'runs/bank_k5r1'),
                       PYTHONPATH=str(ROOT) + ':' + str(WORK / 'code') + ':' + str(OLD / 'code'))
            child = subprocess.Popen(spec['argv'], cwd=str(ROOT), env=env, start_new_session=True)
            info['child_pid'] = child.pid
            save(state_path, info)
            try:
                rc = child.wait(timeout=spec['timeout_seconds'])
                status = 'completed' if rc == 0 else 'failed'
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                rc, status = 124, 'budget_exhausted'
            info.update(returncode=rc, status=status)
        except BaseException as exc:
            info.update(status='failed', returncode=1, error=str(exc))
            if child is not None and child.poll() is None:
                os.killpg(child.pid, signal.SIGTERM)
                child.wait(timeout=20)
        finally:
            if lock:
                lock.close()
            info.update(finished_unix=time.time(), elapsed_seconds=time.time() - info['started_unix'])
            save(state_path, info)
        print(json.dumps(info, indent=2), flush=True)
        return info['returncode']
    with (jobs / 'dispatch.lock').open('a') as stream:
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        if state_path.exists():
            info = json.loads(state_path.read_text())
            if info['status'] == 'completed' or (info['status'] == 'running' and alive(info['pid'], Path(__file__).resolve())):
                print(json.dumps(info, indent=2))
                return 0
            raise RuntimeError('Existing stage is not safely repeatable; preserve evidence and inspect first')
        receipt = jobs / (args.stage + '.submitted.json')
        if receipt.exists() or spec_path.exists():
            raise RuntimeError('Existing submission/snapshot; inspect rather than duplicating')
        used = previous_gpu_seconds(jobs) if args.stage in GPU_STAGES else 0
        remaining = LIMIT_DEVELOPMENT - used if args.stage in GPU_STAGES else 14400.0
        if args.stage == 'bank':
            remaining = min(remaining, 4200.0)
        if remaining <= 30:
            raise RuntimeError('Development GPU budget exhausted')
        argv, files = specification(args.stage, remaining)
        if args.stage == 'tests':
            files += sorted(p.name for p in (WORK / 'code').glob('test_*.py'))
        spec = dict(stage=args.stage, argv=argv, gpu_stage=args.stage in GPU_STAGES,
                    timeout_seconds=remaining, prior_gpu_seconds=used,
                    source_sha256={name: sha(WORK / 'code' / name) for name in files},
                    submitted_unix=time.time())
        with spec_path.open('x') as stream:
            json.dump(spec, stream, indent=2)
        with log_path.open('xb') as logfile:
            worker = subprocess.Popen([PYTHON, str(Path(__file__).resolve()), args.stage, '--worker'],
                                      stdin=subprocess.DEVNULL, stdout=logfile, stderr=subprocess.STDOUT,
                                      start_new_session=True, close_fds=True)
        value = dict(stage=args.stage, pid=worker.pid, submitted_unix=time.time(), log=str(log_path))
        save(receipt, value)
        print(json.dumps(value, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
