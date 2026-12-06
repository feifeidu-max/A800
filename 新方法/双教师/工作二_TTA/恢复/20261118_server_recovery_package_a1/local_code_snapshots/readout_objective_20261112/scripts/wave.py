"""Sequential wave driver: one GPU stage over several (key, seed) jobs.

Each job is launched detached through launch.py; the wave waits for its seal or
terminal marker before starting the next, so only one GPU job exists at a time.
"""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTHON = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
JOBS = [('sc200_k5_r1', 20261106), ('sc200_k5_r1', 20261107),
        ('scpp_k5_r1', 20261106), ('scpp_k5_r1', 20261107)]


def main():
    stage = sys.argv[1]
    scope = sys.argv[2] if len(sys.argv) > 2 else 'd12'
    tag = 'wave_%s_%s' % (stage, scope)
    wave_out = ROOT / 'runs' / tag
    if wave_out.exists():
        raise RuntimeError('refuse existing wave output')
    wave_out.mkdir()
    receipt = ROOT / 'logs' / (tag + '.job.json')
    if receipt.exists():
        raise RuntimeError('refuse existing wave receipt')
    marker = wave_out / 'wave_done.json'
    log = ROOT / 'logs' / (tag + '.log')
    started = time.time()
    with receipt.open('x', encoding='utf-8') as stream:
        json.dump({'stage': 'wave_' + stage, 'key': tag, 'scope': scope, 'seed': 0,
                   'out': str(wave_out), 'success_file': str(marker), 'log': str(log),
                   'started': started, 'pid': __import__('os').getpid(),
                   'physical_gpu': 7}, stream, indent=2)
    done, records = 0, []
    for key, seed in JOBS:
        sub = '--stage %s --key %s --scope %s --seed %d' % (stage, key, scope, seed)
        attempt = 1
        while True:
            try:
                out = subprocess.run([PYTHON, '-I', '-B', str(ROOT / 'scripts/launch.py')]
                                     + sub.split() + ['--attempt', str(attempt)],
                                     text=True, capture_output=True, timeout=180)
            except subprocess.TimeoutExpired:
                out = None
            if out is not None and out.returncode == 0:
                break
            attempt += 1
            if attempt > 4:
                raise RuntimeError('cannot launch %s %d: %s' % (key, seed,
                                                                 out.stderr if out else 'timeout'))
            time.sleep(5)
        info = json.loads(out.stdout)
        success = Path(info['out']) / 'seal.json'
        failure = Path(info['out']) / 'terminal.json'
        while True:
            if success.is_file():
                break
            if failure.is_file():
                raise RuntimeError('job failed: ' + info['out'])
            time.sleep(5)
        done += 1
        records.append({'key': key, 'seed': seed, 'out': info['out']})
        with (wave_out / 'progress.json').open('w', encoding='utf-8') as stream:
            json.dump({'done': done, 'total': len(JOBS), 'message': '%s %s %d complete'
                       % (stage, key, seed), 'started': started, 'updated': time.time()}, stream)
    with marker.open('x', encoding='utf-8') as stream:
        json.dump({'stage': stage, 'scope': scope, 'jobs': records,
                   'seconds': time.time() - started}, stream, indent=2)
    print('wave complete', stage, scope, file=sys.stdout, flush=True)


if __name__ == '__main__':
    main()
