#!/usr/bin/env python3
"""Run a bounded three-room probe inside an existing GPU7 reservation."""
import argparse
import csv
from datetime import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pwd
import subprocess
import time


ROOT = Path('/chencen005/users/duqifei')
RECOVERY = ROOT / 'work2_recovery_20261118_v1'
LOCKS = (RECOVERY / 'resource_locks/gpu7.lock',
         RECOVERY / 'repo/dual_teacher_v4/work2_joint_20261106/runs/gpu7.lock',
         ROOT / '.duqifei_work2_gpu7_20261112.lock')
GPU = 'GPU-dba07b47-cd1f-ee6a-5831-9da05744791f'
PYTHON = RECOVERY / 'envs/pointcept/bin/python'
ARMS = ('parity', 'native', 'native_sgca', 'folded', 'folded_stream')


def require(ok, reason):
    if not ok:
        raise RuntimeError(reason)


def dump_new(path, value):
    with path.open('x', encoding='utf-8') as handle:
        json.dump(value, handle, allow_nan=False, indent=2)
        handle.write('\n')


def run_json(*args):
    cp = subprocess.run(args, check=True, capture_output=True, text=True, timeout=15)
    data = json.loads(cp.stdout)
    require(data.get('ok') is True, 'gpu-book query failed')
    return data


def booking(owner):
    book = Path.home() / '.local/bin/gpu-book'
    mine = run_json(str(book), 'mine')
    clock = run_json(str(book), 'gpus')
    when = lambda t: datetime.strptime(t, '%Y-%m-%d %H:%M')
    require(clock.get('stale') is False, 'gpu-book clock is stale')
    gpu_rows = [g for g in clock['gpus'] if g['gpu'] == 7]
    require(len(gpu_rows) == 1 and gpu_rows[0]['available'] is True, 'GPU7 is unavailable')
    now = when(clock['sampled_at'])
    rows = [r for r in mine['reservations'] if r['id'] == 36 and r['user'] == owner and r['gpus'] == [7]
            and r['status'] in {'pending', 'active', 'running', 'in_progress'}]
    require(len(rows) == 1, 'existing diagnostic booking not found')
    row = rows[0]
    require(when(row['start']) <= now and (when(row['end']) - now).total_seconds() >= 33 * 60,
            'GPU7 booking does not span the bounded probe plus closing margin')
    return {'id': row['id'], 'start_utc8': row['start'], 'end_utc8': row['end'],
            'verified_utc8': clock['sampled_at'], 'version': row['version']}


def read_gpu():
    cp = subprocess.run(['nvidia-smi', '-i', '7', '--query-gpu=index,uuid,memory.used,memory.free',
                         '--format=csv,noheader,nounits'], check=True, capture_output=True, text=True, timeout=15)
    rows = [[value.strip() for value in row] for row in csv.reader(cp.stdout.splitlines()) if row]
    require(len(rows) == 1 and len(rows[0]) == 4, 'GPU7 query did not return one device')
    idx, uid, used, free = rows[0]
    require(idx == '7' and uid == GPU, 'physical device identity mismatch')
    return {'used_mib': int(used), 'free_mib': int(free), 'uuid': uid}


def ready(rows):
    require(all(s['used_mib'] <= 1024 and s['free_mib'] >= 24000 for s in rows),
            'GPU7 occupancy guard failed; no arm started')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--stage', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--fold-script-sha256', required=True)
    args = ap.parse_args()
    stage, out = args.stage.resolve(), args.out.resolve()
    require(stage.parent == ROOT and out.parent == stage, 'run paths must be new directories under the user work disk')
    owner = pwd.getpwuid(os.getuid()).pw_name
    require(owner == 'duqifei', 'unexpected account')
    script = stage / 'fold_probe.py'
    require(hashlib.sha256(script.read_bytes()).hexdigest() == args.fold_script_sha256, 'worker code hash mismatch')
    out.mkdir()
    locks = []
    try:
        for path in LOCKS:
            require(path.is_file() and not path.is_symlink(), 'existing lock is not an ordinary file')
            handle = path.open('rb')
            locks.append(handle)
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        begun = time.monotonic()
        lease = booking(owner)
        samples = [read_gpu()]
        time.sleep(3)
        samples.append(read_gpu())
        dump_new(out / 'preflight.json', {'gpu': 7, 'locks': [str(p) for p in LOCKS],
                                         'reservation': lease, 'samples': samples, 'max_seconds': 1800})
        ready(samples)
        env = os.environ.copy()
        env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=GPU, HCIS_GPU_RESERVATION_ID='36',
                   HCIS_ORIGINAL_NETNS=os.readlink('/proc/self/ns/net'), HCIS_OWNER_UID=str(os.getuid()),
                   OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4',
                   CUDA_CACHE_PATH=str(out / 'caches/cuda'), TORCH_EXTENSIONS_DIR=str(out / 'caches/extensions'),
                   XDG_CACHE_HOME=str(out / 'caches/xdg'), TORCH_HOME=str(out / 'caches/torch'))
        for name in ('CUDA_CACHE_PATH', 'TORCH_EXTENSIONS_DIR', 'XDG_CACHE_HOME', 'TORCH_HOME'):
            Path(env[name]).mkdir(parents=True)
        report = []
        for arm in ARMS:
            ready([read_gpu()])
            remaining = int(1788 - (time.monotonic() - begun))
            require(remaining >= 25, 'bounded probe time expired')
            stamp = time.monotonic()
            argv = ['timeout', '--kill-after=8s', str(remaining) + 's',
                    'unshare', '--map-current-user', '--net', str(PYTHON), '-I', '-B', str(script),
                    '--stage', str(stage), '--out', str(out / arm), '--arm', arm]
            print(f'START {arm}', flush=True)
            with (out / (arm + '.log')).open('xb') as log:
                cp = subprocess.run(argv, cwd=str(stage), env=env, stdin=subprocess.DEVNULL,
                                    stdout=log, stderr=subprocess.STDOUT, pass_fds=tuple(f.fileno() for f in locks))
            row = {'arm': arm, 'returncode': cp.returncode, 'wall_seconds': time.monotonic() - stamp}
            dump_new(out / (arm + '_status.json'), row)
            print(f'{arm}: rc={cp.returncode}, wall_s={row["wall_seconds"]:.1f}', flush=True)
            require(cp.returncode == 0 and (out / arm / 'measurements.json').is_file(), 'arm failed: ' + arm)
            report.append(row)
        dump_new(out / 'completed.json', {'arms': report, 'wall_s': time.monotonic() - begun,
                                         'gpu_uuid': GPU, 'reservation': lease, 'query_gt_read': False})
    finally:
        for lock in reversed(locks):
            lock.close()


if __name__ == '__main__':
    main()
