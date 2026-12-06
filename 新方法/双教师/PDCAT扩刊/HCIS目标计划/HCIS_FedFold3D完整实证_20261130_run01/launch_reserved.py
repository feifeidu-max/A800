#!/usr/bin/env python3
"""Wait safely for a stage of this experiment within the existing #36 booking."""
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pwd
import re
import subprocess
import sys
import time


ROOT = Path('/chencen005/users/duqifei')
RECOVERY = ROOT / 'work2_recovery_20261118_v1'
LOCKS = (RECOVERY / 'resource_locks/gpu7.lock',
         RECOVERY / 'repo/dual_teacher_v4/work2_joint_20261106/runs/gpu7.lock',
         ROOT / '.duqifei_work2_gpu7_20261112.lock')
PYTHON = str(RECOVERY / 'envs/pointcept/bin/python')
GPU = 'GPU-dba07b47-cd1f-ee6a-5831-9da05744791f'


def need(ok, why):
    if not ok:
        raise RuntimeError(why)


def grab(*argv):
    return subprocess.run(argv, check=True, capture_output=True, text=True, timeout=15).stdout


def lease(owner, seconds):
    book = str(Path.home() / '.local/bin/gpu-book')
    now_meta, reserve = (json.loads(grab(book, stage)) for stage in ('gpus', 'mine'))
    need(now_meta['ok'] is True and reserve['ok'] is True and now_meta['stale'] is False, 'gpu-book was unavailable or stale')
    entry = [item for item in reserve['reservations'] if item['id'] == 36 and item['user'] == owner and
             item['gpus'] == [7] and item['status'] in {'pending', 'active', 'running', 'in_progress'}]
    need(len(entry) == 1, 'current user does not have the original GPU7 booking')
    row = entry[0]
    dt = lambda value: datetime.strptime(value, '%Y-%m-%d %H:%M')
    now, start, end = dt(now_meta['sampled_at']), dt(row['start']), dt(row['end'])
    need(start <= now and (end - now).total_seconds() >= seconds + 180,
         'remaining reservation cannot safely contain this stage; no GPU work started')
    return {'id': 36, 'start_utc8': row['start'], 'end_utc8': row['end'],
            'verified_utc8': now_meta['sampled_at'], 'version': row['version']}


def sample():
    raw = grab('nvidia-smi', '-i', '7', '--query-gpu=index,uuid,memory.used,memory.free',
               '--format=csv,noheader,nounits').strip()
    idx, uid, used, free = [v.strip() for v in raw.split(',')]
    need(idx == '7' and uid == GPU, 'GPU7 identity mismatch')
    return {'used_mib': int(used), 'free_mib': int(free), 'uuid': uid}


def ready(values):
    return values['used_mib'] <= 1024 and values['free_mib'] >= 24000


def emit(path, value):
    with path.open('x', encoding='utf-8') as out:
        json.dump(value, out, indent=2, allow_nan=False)
        out.write('\n')


def attempt(stage, job, args, owner):
    now = lease(owner, args.limit_seconds)
    before = sample()
    if not ready(before):
        return f'busy (used {before["used_mib"]} MiB/free {before["free_mib"]} MiB)'
    locks = []
    try:
        for path in LOCKS:
            need(path.is_file() and not path.is_symlink(), 'original lock no longer present')
            handle = path.open('rb')
            locks.append(handle)
            try:
                fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return 'one of the original shared locks is held'
        locked = [sample()]
        time.sleep(3)
        locked.append(sample())
        if not all(map(ready, locked)):
            return 'contention observed by the unchanged locked double-sample guard'
        worker = stage / args.entry
        need(hashlib.sha256(worker.read_bytes()).hexdigest() == args.entry_sha256, 'staged worker identity differs')
        out = job / 'result'
        need(not out.exists(), 'existing result retained')
        emit(job / 'launch_identity.json', {'device': 7, 'uuid': GPU, 'reservation': now, 'samples': locked,
                                            'worker_sha256': args.entry_sha256, 'maximum_seconds': args.limit_seconds})
        env = {k: os.environ[k] for k in ('PATH', 'HOME', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH') if k in os.environ}
        env.update(CUDA_VISIBLE_DEVICES=GPU, CUDA_DEVICE_ORDER='PCI_BUS_ID', HCIS_GPU_RESERVATION_ID='36',
                   HCIS_OWNER_UID=str(os.getuid()), HCIS_ORIGINAL_NETNS=os.readlink('/proc/self/ns/net'),
                   OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4')
        for key, loc in {'CUDA_CACHE_PATH': 'cuda', 'TORCH_EXTENSIONS_DIR': 'extensions', 'XDG_CACHE_HOME': 'xdg',
                         'TORCH_HOME': 'torch', 'TMPDIR': 'tmp'}.items():
            p = job / 'cache' / loc
            p.mkdir(parents=True)
            env[key] = str(p)
        argv = ['timeout', '--kill-after=8s', str(args.limit_seconds - 10) + 's',
                'unshare', '--map-current-user', '--net', PYTHON, '-I', '-B', str(worker), '--out', str(out)]
        argv += args.worker_args[1:] if args.worker_args[:1] == ['--'] else args.worker_args
        started = time.monotonic()
        print('GPU7 ARMED: ' + args.entry, flush=True)
        with (job / 'worker.log').open('xb') as log:
            result = subprocess.run(argv, cwd=str(stage), env=env, stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT, pass_fds=tuple(f.fileno() for f in locks))
        emit(job / 'finished.json', {'exit_code': result.returncode, 'wall_seconds': time.monotonic() - started,
                                     'armed': True, 'result_exists': out.exists()})
        return result.returncode
    finally:
        for lock in reversed(locks):
            lock.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', type=Path, required=True)
    ap.add_argument('--job', required=True)
    ap.add_argument('--entry', required=True)
    ap.add_argument('--entry-sha256', required=True)
    ap.add_argument('--limit-seconds', type=int, required=True)
    ap.add_argument('--wait-seconds', type=int, default=0)
    ap.add_argument('worker_args', nargs=argparse.REMAINDER)
    args = ap.parse_args()
    stage = args.stage.resolve(strict=True)
    need(stage.parent == ROOT and stage.name.startswith('hcis_fedfold_full_'), 'wrong work disk staging path')
    need(re.fullmatch(r'[a-zA-Z][a-zA-Z0-9_]{0,63}', args.job) and
         re.fullmatch(r'[a-zA-Z][a-zA-Z0-9_]{0,63}\.py', args.entry) and
         re.fullmatch(r'[0-9a-f]{64}', args.entry_sha256), 'invalid stage name or digest')
    need(60 <= args.limit_seconds <= 7200 and 0 <= args.wait_seconds <= 3600, 'invalid bounded budget')
    owner = pwd.getpwuid(os.getuid()).pw_name
    need(owner == 'duqifei', 'unexpected owner')
    job = stage / args.job
    job.mkdir()
    deadline = time.monotonic() + args.wait_seconds
    while True:
        status = attempt(stage, job, args, owner)
        if isinstance(status, int):
            return status
        print('GPU7 WAIT: ' + status, flush=True)
        delay = deadline - time.monotonic()
        if delay <= 0:
            emit(job / 'finished.json', {'exit_code': 3, 'armed': False, 'reason': status})
            return 3
        time.sleep(min(120, delay))


if __name__ == '__main__':
    sys.exit(main())
