#!/usr/bin/env python3
"""Manually dispatch one bounded CPU N2-3D stage into a separate process group."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

WORK = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_proposal_20261106')
DEV = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_selective_20261106/runs/dev')
DATA = '/duqifei/duqifei/fewshot/HOP3D/data/ScanNet200'
ASSETS = '/chencen005/users/duqifei/open3dis_data/Scannet200_3D'
PYTHON = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
DEV_SHA = '329f42390b0eb62df5ab713d72dbe4c56b42c9d6170832e53ab7d1b462cdf921'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    os.replace(tmp, path)


def spec_for(stage):
    if sha(DEV / 'run.json') != DEV_SHA:
        raise RuntimeError('Approved development root changed')
    if stage == 'prepare':
        files, limit = ['prepare_inputs.py', 'test_prepare.py'], 300
        argv = [PYTHON, '-I', '-B', str(WORK / 'code/prepare_inputs.py'),
                '--dev-dir', str(DEV), '--proposal-dir', ASSETS + '/isbnet_clsagnostic_scannet200',
                '--dc-dir', ASSETS + '/dc_feat_scannet200', '--data-root', DATA,
                '--out-dir', str(WORK / 'runs/prepared'), '--wall-seconds', str(limit)]
    else:
        files, limit = ['run_competition.py', 'test_competition.py'], 1200
        argv = [PYTHON, '-I', '-B', str(WORK / 'code/run_competition.py'),
                '--input-dir', str(WORK / 'runs/prepared'), '--dev-dir', str(DEV),
                '--out-dir', str(WORK / 'runs/probe'), '--wall-seconds', str(limit)]
        prepared = json.loads((WORK / 'runs/prepared/run.json').read_text())
        if prepared.get('status') != 'completed':
            raise RuntimeError('Preparation has not completed')
    sources = {name: sha(WORK / 'code' / name) for name in files + ['dispatch_stage.py']}
    roots = {str(DEV / 'run.json'): DEV_SHA}
    if stage == 'probe':
        roots[str(WORK / 'runs/prepared/manifest.json')] = sha(WORK / 'runs/prepared/manifest.json')
    return dict(stage=stage, argv=argv, source_sha256=sources, input_roots=roots,
                wall_seconds=limit, outer_wall_seconds=limit + 30, cpu_threads=4,
                provenance='legacy_cache_provenance_partial', formal_eligible=False)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=('prepare', 'probe'))
    p.add_argument('--worker', action='store_true')
    p.add_argument('--status', action='store_true')
    args = p.parse_args()
    jobs = WORK / 'jobs'
    jobs.mkdir(parents=True, exist_ok=True)
    state = jobs / (args.stage + '.json')
    launch = jobs / (args.stage + '.launch.json')
    log = jobs / (args.stage + '.log')
    if args.status:
        print(state.read_text() if state.exists() else '{"status":"not_started"}')
        return 0
    if args.worker:
        spec = json.loads(launch.read_text())
        info = dict(stage=args.stage, pid=os.getpid(), started_unix=time.time(),
                    status='running', log=str(log), device='cpu', launch_sha256=sha(launch))
        save(state, info)
        try:
            if spec != spec_for(args.stage):
                raise RuntimeError('Frozen command, source or approved inputs changed')
            env = os.environ.copy()
            env.update(OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1')
            child = subprocess.Popen(spec['argv'], env=env, start_new_session=True)
            info['child_pid'] = child.pid
            save(state, info)
            try:
                rc = child.wait(timeout=spec['outer_wall_seconds'])
                status = 'completed' if rc == 0 else 'failed'
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGTERM)
                try:
                    child.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(child.pid, signal.SIGKILL)
                    child.wait()
                rc, status = 124, 'budget_exhausted'
        except Exception as error:
            rc, status = 1, 'failed'
            info['error'] = str(error)
        info.update(returncode=rc, status=status, finished_unix=time.time(), elapsed_seconds=time.time() - info['started_unix'])
        save(state, info)
        print(json.dumps(info), flush=True)
        return rc
    with (jobs / 'dispatch.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if state.exists() or launch.exists():
            raise RuntimeError('Existing stage history retained; refusing another launch')
        spec = spec_for(args.stage)
        with launch.open('x') as stream:
            json.dump(spec, stream, indent=2)
        with log.open('xb') as stream:
            child = subprocess.Popen([PYTHON, '-I', '-B', str(Path(__file__).resolve()), args.stage, '--worker'],
                                     stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        receipt = dict(stage=args.stage, pid=child.pid, submitted_unix=time.time(), log=str(log))
        save(jobs / (args.stage + '.submitted.json'), receipt)
        print(json.dumps(receipt))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
