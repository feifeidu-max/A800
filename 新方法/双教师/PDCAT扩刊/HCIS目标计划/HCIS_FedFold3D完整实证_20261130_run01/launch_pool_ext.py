#!/usr/bin/env python3
"""Run one frozen experiment inside its booking with a 9000 s bound for observed runtime outliers."""
import argparse
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pwd
import re
import stat
import subprocess
import sys
import time


ROOT = Path('/chencen005/users/duqifei')
RECOVERY = ROOT / 'work2_recovery_20261118_v1'
PYTHON = str(RECOVERY / 'envs/pointcept/bin/python')
APPROVED = {
    35: (5, 'GPU-a9259000-9518-f407-b46e-d1331b8d7018', '2026-11-29 00:00', '2026-12-01 12:00'),
    57: (6, 'GPU-08c18383-d265-e4b2-8b59-0a3b4b7e836e', '2026-12-01 00:00', '2026-12-01 20:00'),
    36: (7, 'GPU-dba07b47-cd1f-ee6a-5831-9da05744791f', '2026-11-29 00:00', '2026-12-01 00:00'),
}


def need(ok, why):
    if not ok:
        raise RuntimeError(why)


def grab(*args):
    return subprocess.run(args, check=True, capture_output=True, text=True, timeout=15).stdout


def lease(rid, owner, seconds):
    gpu, uuid, start, end = APPROVED[rid]
    book = str(Path.home() / '.local/bin/gpu-book')
    clock, mine = (json.loads(grab(book, cmd)) for cmd in ('gpus', 'mine'))
    need(clock['ok'] is True and mine['ok'] is True and clock['stale'] is False, 'unverified reservation service')
    matches = [r for r in mine['reservations'] if r['id'] == rid and r['user'] == owner and r['gpus'] == [gpu] and
               r['status'] in {'pending', 'active', 'running', 'in_progress'}]
    need(len(matches) == 1 and (matches[0]['start'], matches[0]['end']) == (start, end), 'booking changed; stop')
    dt = lambda t: datetime.strptime(t, '%Y-%m-%d %H:%M')
    now = dt(clock['sampled_at'])
    need(dt(start) <= now and (dt(end) - now).total_seconds() >= seconds + 180,
         'authorized booking does not contain the entire bounded stage')
    return dict(id=rid, gpu=gpu, uuid=uuid, starts_utc8=start, ends_utc8=end, verified_utc8=clock['sampled_at'],
                version=matches[0]['version'])


def snapshot(gpu, uuid):
    line = grab('nvidia-smi', '-i', str(gpu), '--query-gpu=index,uuid,memory.used,memory.free',
                '--format=csv,noheader,nounits')
    index, u, used, free = [x.strip() for x in line.split(',')]
    need(int(index) == gpu and u == uuid, 'physical GPU identity mismatch')
    return dict(gpu=gpu, uuid=uuid, used_mib=int(used), free_mib=int(free))


def ready(sample):
    return sample['used_mib'] <= 1024 and sample['free_mib'] >= 24000


def locks_for(gpu):
    return (RECOVERY / 'resource_locks' / f'gpu{gpu}.lock',
            RECOVERY / 'repo/dual_teacher_v4/work2_joint_20261106/runs' / f'gpu{gpu}.lock',
            ROOT / f'.duqifei_work2_gpu{gpu}_20261112.lock')


def write_new(path, obj):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(obj, handle, ensure_ascii=True, indent=2, allow_nan=False)
        handle.write('\n')


def attempt(a, stage, job, entry, owner):
    book = lease(a.reservation_id, owner, a.limit_seconds)
    gpu, uuid = book['gpu'], book['uuid']
    if not ready(snapshot(gpu, uuid)):
        return 'occupancy threshold not met', None
    grabs = []
    lock_paths = locks_for(gpu)
    try:
        for path in lock_paths:
            flags = os.O_NOFOLLOW | (os.O_RDONLY if gpu == 7 else os.O_RDWR | os.O_CREAT)
            fd = os.open(path, flags, 0o600)
            grabs.append(fd)
            need(stat.S_ISREG(os.fstat(fd).st_mode) and os.fstat(fd).st_uid == os.getuid(), 'invalid lock owner/type')
            try:
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                return 'shared compute lock held', None
        samples = [snapshot(gpu, uuid)]
        time.sleep(3)
        samples.append(snapshot(gpu, uuid))
        if not all(map(ready, samples)):
            return 'locked double sample did not pass', None
        need(hashlib.sha256(entry.read_bytes()).hexdigest() == a.entry_sha256, 'staged worker identity changed')
        lease(a.reservation_id, owner, a.limit_seconds)
        write_new(job / 'launch_identity.json', dict(book=book, guarded_samples=samples, locks=[str(p) for p in lock_paths],
                                                      worker_sha256=a.entry_sha256, maximum_seconds=a.limit_seconds))
        env = {name: os.environ[name] for name in ('PATH', 'HOME', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH') if name in os.environ}
        env.update(HCIS_GPU_INDEX=str(gpu), HCIS_GPU_RESERVATION_ID=str(a.reservation_id), HCIS_OWNER_UID=str(os.getuid()),
                   HCIS_ORIGINAL_NETNS=os.readlink('/proc/self/ns/net'), CUDA_VISIBLE_DEVICES=uuid,
                   CUDA_DEVICE_ORDER='PCI_BUS_ID', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                   OPENBLAS_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4')
        for key, loc in {'CUDA_CACHE_PATH': 'cuda', 'TORCH_EXTENSIONS_DIR': 'extensions', 'XDG_CACHE_HOME': 'xdg',
                         'TORCH_HOME': 'torch', 'TMPDIR': 'tmp'}.items():
            path = job / 'cache' / loc
            path.mkdir(parents=True)
            env[key] = str(path)
        args = a.worker_args[1:] if a.worker_args[:1] == ['--'] else a.worker_args
        command = ['timeout', '--kill-after=8s', f'{a.limit_seconds - 10}s', 'unshare', '--map-current-user',
                   '--net', PYTHON, '-I', '-B', str(entry), '--out', str(job / 'result'), *args]
        stamp = time.monotonic()
        print(f'GPU{gpu} #{a.reservation_id} ARMED: {entry.name}', flush=True)
        with (job / 'worker.log').open('xb') as log:
            rc = subprocess.run(command, cwd=str(stage), env=env, stdin=subprocess.DEVNULL,
                                stdout=log, stderr=subprocess.STDOUT, pass_fds=tuple(grabs)).returncode
        write_new(job / 'finished.json', dict(armed=True, exit_code=rc, gpu=gpu, reservation_id=a.reservation_id,
                                              wall_seconds=time.monotonic() - stamp))
        return None, rc
    finally:
        for fd in reversed(grabs):
            os.close(fd)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', type=Path, required=True)
    parser.add_argument('--job', required=True)
    parser.add_argument('--entry', required=True)
    parser.add_argument('--entry-sha256', required=True)
    parser.add_argument('--reservation-id', type=int, choices=tuple(APPROVED), required=True)
    parser.add_argument('--limit-seconds', type=int, required=True)
    parser.add_argument('--wait-seconds', type=int, default=0)
    parser.add_argument('worker_args', nargs=argparse.REMAINDER)
    a = parser.parse_args()
    stage = a.stage.resolve(strict=True)
    need(stage.parent == ROOT and stage.name.startswith('hcis_fedfold_full_'), 'wrong staging root')
    need(re.fullmatch(r'[a-zA-Z][a-zA-Z0-9_]{0,63}', a.job) and re.fullmatch(r'[a-zA-Z][a-zA-Z0-9_]{0,63}\.py', a.entry)
         and re.fullmatch('[0-9a-f]{64}', a.entry_sha256), 'bad staged job identity')
    need(60 <= a.limit_seconds <= 9000 and 0 <= a.wait_seconds <= 3600, 'bad time bounds')
    owner = pwd.getpwuid(os.getuid()).pw_name
    need(owner == 'duqifei', 'must use existing owner account')
    entry = stage / a.entry
    need(entry.is_file() and not entry.is_symlink(), 'unsupported staged worker')
    job = stage / a.job
    job.mkdir(mode=0o700)
    deadline = time.monotonic() + a.wait_seconds
    while True:
        reason, rc = attempt(a, stage, job, entry, owner)
        if rc is not None:
            return rc
        print(f'GPU{APPROVED[a.reservation_id][0]} WAIT: {reason}', flush=True)
        left = deadline - time.monotonic()
        if left <= 0:
            write_new(job / 'finished.json', dict(armed=False, exit_code=3, reason=reason))
            return 3
        time.sleep(min(60, left))


if __name__ == '__main__':
    sys.exit(main())
