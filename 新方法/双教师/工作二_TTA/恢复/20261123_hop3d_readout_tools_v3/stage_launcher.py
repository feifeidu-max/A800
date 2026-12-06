"""Launch only an explicitly registered stage batch; never schedule a later stage."""
import argparse
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time

ROOT = Path('/chencen005/users/duqifei/work2_hop3d_readout_20261123_v3')
REPO = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1/repo')
PYTHON = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1/envs/pointcept/bin/python')
GPU_UUID = {1: 'GPU-432d3f3f-18ad-2345-f164-ef7b0bbac83d',
            7: 'GPU-dba07b47-cd1f-ee6a-5831-9da05744791f'}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_new(path, value):
    with Path(path).open('x', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def update_state(path, value):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8') as stream:
        json.dump(value, stream, ensure_ascii=False, indent=2, allow_nan=False)
    tmp.replace(path)


def device_snapshot(gpu):
    cp = subprocess.run(['nvidia-smi', '-i', str(gpu), '--query-gpu=index,uuid,utilization.gpu,memory.used,memory.free',
                         '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True, timeout=15)
    fields = [v.strip() for v in cp.stdout.strip().split(',')]
    if len(fields) != 5 or int(fields[0]) != gpu or fields[1] != GPU_UUID[gpu]:
        raise ValueError('physical GPU identity mismatch')
    return {'gpu': gpu, 'uuid': fields[1], 'utilization': int(fields[2]),
            'used_mib': int(fields[3]), 'free_mib': int(fields[4]), 'utc': utc()}


def worker(job, digest):
    plan_path = job / 'plan.json'
    if sha(plan_path) != digest:
        raise ValueError('stage plan changed')
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    if sha(__file__) != plan['launcher_sha256']:
        raise ValueError('launcher changed')
    locks = []
    state = {'status': 'initializing', 'pid': os.getpid(), 'pgid': os.getpgrp(), 'started_utc': utc(),
             'stage': plan['stage'], 'automatic_next_stage': False, 'completed': 0, 'total': len(plan['items'])}
    results = []
    try:
        gpu = plan['gpu']
        if gpu is not None:
            legacy = REPO / 'dual_teacher_v4/work2_joint_20261106/runs'
            shared = REPO.parent / 'resource_locks'
            for folder in (shared, legacy):
                folder.mkdir(parents=True, exist_ok=True)
                lock = (folder / ('gpu%d.lock' % gpu)).open('a')
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                locks.append(lock)
            samples = [device_snapshot(gpu)]
            time.sleep(3)
            samples.append(device_snapshot(gpu))
            write_new(job / 'gpu_before.json', samples)
            if any(s['used_mib'] > plan.get('maximum_preexisting_mib', 1024) or s['free_mib'] < 24000 for s in samples):
                raise RuntimeError('requested GPU is occupied; no task was started')
        env = os.environ.copy()
        env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu),
                   OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4',
                   PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1',
                   CUDA_CACHE_PATH=str(REPO.parent / 'caches/cuda'),
                   TORCH_EXTENSIONS_DIR=str(REPO.parent / 'caches/torch_extensions'),
                   XDG_CACHE_HOME=str(REPO.parent / 'caches/xdg'),
                   TORCH_HOME=str(REPO.parent / 'caches/torch'))
        for name in ('CUDA_CACHE_PATH', 'TORCH_EXTENSIONS_DIR', 'XDG_CACHE_HOME', 'TORCH_HOME'):
            Path(env[name]).mkdir(parents=True, exist_ok=True)
        for index, item in enumerate(plan['items']):
            argv = item['argv']
            if argv[:3] != [str(PYTHON), '-I', '-B'] or not Path(argv[3]).is_relative_to(ROOT):
                raise ValueError('stage command does not use the declared isolated interpreter/entry')
            if sha(argv[3]) != item['entry_sha256']:
                raise ValueError('stage entry changed')
            output = Path(item['expected_output'])
            if output.exists() or output.is_symlink():
                raise FileExistsError('existing output retained: ' + str(output))
            state.update(status='running', current=item['key'], index=index)
            started = time.monotonic()
            with (job / ('%02d_%s.log' % (index, item['key']))).open('xb') as stream:
                child = subprocess.Popen(argv, cwd=str(REPO), env=env, stdin=subprocess.DEVNULL,
                                         stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                state.update(child_pid=child.pid, child_pgid=child.pid)
                update_state(job / 'state.json', state)
                rc = child.wait()
            row = {'key': item['key'], 'returncode': rc, 'seconds': time.monotonic() - started,
                   'output': str(output), 'child_pid': child.pid}
            if rc == 0:
                seal = output / 'seal.json' if output.is_dir() else output
                if not seal.is_file():
                    raise RuntimeError('successful stage did not write expected artifact')
                row['output_sha256'] = sha(seal)
            results.append(row)
            write_new(job / ('%02d_result.json' % index), row)
            state.update(completed=index + 1, last_returncode=rc)
            update_state(job / 'state.json', state)
            if rc != 0:
                raise RuntimeError('stage failed; subsequent registrations not started')
        state['status'] = 'complete'
    except BaseException as exc:
        state.update(status='failed', error_type=type(exc).__name__, error=str(exc))
    finally:
        state.update(ended_utc=utc(), results=results)
        update_state(job / 'state.json', state)
        for lock in reversed(locks):
            lock.close()
        write_new(job / 'done.json', state)
    print(json.dumps(state, ensure_ascii=False), flush=True)
    return 0 if state['status'] == 'complete' else 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--plan')
    p.add_argument('--name')
    p.add_argument('--worker-job')
    p.add_argument('--plan-sha256')
    a = p.parse_args()
    if a.worker_job:
        return worker(Path(a.worker_job), a.plan_sha256)
    if not a.name or not re.fullmatch(r'[a-zA-Z0-9_]+', a.name):
        raise ValueError('invalid new job name')
    plan = json.loads(Path(a.plan).read_text(encoding='utf-8'))
    if plan['stage'] not in ('strict', 'smoke', 'support', 'select', 'query', 'evaluate'):
        raise ValueError('unknown stage')
    if plan['gpu'] not in (None, 1, 7) or (plan['stage'] in ('strict', 'select', 'evaluate')) != (plan['gpu'] is None):
        raise ValueError('stage GPU mismatch')
    plan['launcher_sha256'] = sha(__file__)
    job = ROOT / 'jobs' / a.name
    job.mkdir(parents=True, exist_ok=False)
    write_new(job / 'plan.json', plan)
    digest = sha(job / 'plan.json')
    argv = ['/usr/bin/python3', '-I', '-B', str(Path(__file__).resolve()),
            '--worker-job', str(job), '--plan-sha256', digest]
    with (job / 'driver.log').open('xb') as stream:
        child = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=stream,
                                 stderr=subprocess.STDOUT, cwd=str(ROOT), start_new_session=True)
    receipt = {'pid': child.pid, 'pgid': child.pid, 'job': str(job), 'stage': plan['stage'],
               'plan_sha256': digest, 'submitted_utc': utc(), 'automatic_next_stage': False}
    write_new(job / 'submitted.json', receipt)
    print(json.dumps(receipt, ensure_ascii=False, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
