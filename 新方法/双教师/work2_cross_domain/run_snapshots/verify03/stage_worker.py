"""Run one explicitly requested remote stage; never dispatch a following stage."""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback


def atomic_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def probe(stage):
    status_path = stage / 'status.json'
    status = json.loads(status_path.read_text()) if status_path.exists() else {'status': 'starting'}
    pid_path = stage / 'worker.pid'
    pid = int(pid_path.read_text()) if pid_path.exists() else None
    alive = False
    if pid:
        try:
            command = Path('/proc/%d/cmdline' % pid).read_bytes()
            alive = b'stage_worker.py' in command and str(stage).encode() in command
        except (FileNotFoundError, PermissionError):
            pass
    log = stage / 'stdout.log'
    recent = ''
    log_age = None
    if log.exists():
        log_age = time.time() - log.stat().st_mtime
        with log.open('rb') as handle:
            handle.seek(max(0, log.stat().st_size - 12000))
            lines = handle.read().decode('utf-8', errors='replace').splitlines()
        useful = [line for line in lines if line.strip()]
        recent = '\n'.join(useful[-3:])[-1800:]
    return dict(status=status, alive=alive, pid=pid, log_age_seconds=log_age,
                progress=recent, stage=str(stage))


def run(stage):
    config = json.loads((stage / 'request.json').read_text(encoding='utf-8'))
    if (stage / 'status.json').exists():
        raise RuntimeError('Stage directories are immutable; use a new attempt directory')
    argv = config['argv']
    if not argv or not all(isinstance(arg, str) for arg in argv):
        raise ValueError('argv must be a nonempty list of strings')
    (stage / 'worker.pid').write_text(str(os.getpid()), encoding='ascii')
    started = time.time()
    state = dict(status='starting', started_unix=started, worker_pid=os.getpid(), argv=argv)
    atomic_json(stage / 'status.json', state)
    try:
        with Path(config['lock_file']).open('a+') as lock:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            if config.get('uses_gpu', True):
                raw = subprocess.check_output([
                    'nvidia-smi', '-i', '7', '--query-gpu=memory.free', '--format=csv,noheader,nounits'
                ], text=True, timeout=20)
                free_mib = int(raw.strip())
                if free_mib < 33000:
                    raise RuntimeError('GPU7 has only %d MiB free; refused allocation' % free_mib)
                state['gpu7_free_mib_at_start'] = free_mib
            environment = dict(os.environ)
            environment.update(CUDA_VISIBLE_DEVICES='7' if config.get('uses_gpu', True) else '',
                               OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4',
                               PYTHONDONTWRITEBYTECODE='1', PYTHONUNBUFFERED='1')
            state['status'] = 'running'
            with (stage / 'stdout.log').open('xb') as log:
                child = subprocess.Popen(argv, cwd=config['repository_root'], env=environment,
                                         stdout=log, stderr=subprocess.STDOUT)
                state['child_pid'] = child.pid
                atomic_json(stage / 'status.json', state)
                rc = child.wait()
            acceptable = config.get('acceptable_returncodes', [0])
            state.update(status='completed' if rc in acceptable else 'failed', returncode=rc,
                         finished_unix=time.time(), elapsed_seconds=time.time()-started)
            atomic_json(stage / 'status.json', state)
            return rc
    except Exception:
        state.update(status='failed', returncode=1, finished_unix=time.time(),
                     exception=traceback.format_exc())
        atomic_json(stage / 'status.json', state)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage-dir', required=True)
    parser.add_argument('--probe', action='store_true')
    parser.add_argument('--detach', action='store_true')
    args = parser.parse_args()
    stage = Path(args.stage_dir).resolve()
    if args.probe:
        print(json.dumps(probe(stage), ensure_ascii=False))
        return 0
    if args.detach:
        if (stage / 'worker.pid').exists() or (stage / 'status.json').exists():
            raise RuntimeError('Refuse to relaunch an existing stage')
        with (stage / 'worker.log').open('xb') as log:
            child = subprocess.Popen([sys.executable, '-u', str(Path(__file__).resolve()),
                                      '--stage-dir', str(stage)],
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True, close_fds=True)
        print(json.dumps({'launched_worker_pid': child.pid, 'stage': str(stage)}))
        return 0
    return run(stage)


if __name__ == '__main__':
    sys.exit(main())
