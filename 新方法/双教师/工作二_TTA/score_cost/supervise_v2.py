#!/usr/bin/env python3
"""Read-only Chinese supervision for one V2 single-pipeline measurement."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_score_cost_v2_20261108'
REFERENCE_SHA = 'd05371eec0dcbbaf303ea8a9f66f38315f2b7d61ba276491e8ac1a6740a1296b'


def main():
    adjacent = Path(__file__).resolve().parent / 'supervise.py'
    remote = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_score_cost_20261108/supervision_v1/supervise.py')
    path = adjacent if adjacent.is_file() and adjacent.resolve() != Path(__file__).resolve() else remote
    if hashlib.sha256(path.read_bytes()).hexdigest() != REFERENCE_SHA:
        raise ValueError('sealed supervisor changed')
    spec = importlib.util.spec_from_file_location('_cost_v2_supervision', str(path))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = ROOT

    def probe(arm, round_index):
        root = Path(ROOT)
        name = 'cost_v2_round{}_{}_attempt1'.format(round_index, arm)
        job = module.read(root / 'jobs' / (name + '.json'))
        out = root / 'runs' / name
        summary, progress = module.read(out / 'summary.json'), module.read(out / 'progress.json')
        done = job.get('status') == 'completed' and job.get('returncode') == 0 and summary.get('completed') is True
        error = job.get('status') in ('failed', 'budget_exhausted') or summary.get('status') in ('failed', 'timeout', 'budget_exhausted')
        alive = False
        try:
            proc = Path('/proc') / str(int(job.get('pid', 0)))
            command = (proc / 'cmdline').read_bytes().split(b'\0')
            life = (proc / 'stat').read_text().rsplit(')', 1)[1].split()[0]
            alive = proc.stat().st_uid == os.getuid() and life not in ('Z', 'X') and (ROOT + '/code_dispatch_v1/dispatch.py').encode() in command
        except (OSError, ValueError):
            pass
        gpu = None
        try:
            result = subprocess.run(['nvidia-smi', '-i', '7', '--query-gpu=utilization.gpu,memory.used,memory.total,memory.free',
                                     '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10)
            if result.returncode == 0:
                gpu = [float(value.strip()) for value in result.stdout.strip().split(',')]
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
        return dict(done=done, error=error, alive=alive, gpu=gpu, index=3 if done else progress.get('index', 0), total=3,
                    phase=progress.get('phase', 'load'), scene=progress.get('scene'), fragment_index=progress.get('fragment_index'),
                    elapsed=job.get('elapsed_seconds', max(0., time.time()-job.get('started_unix', time.time()))),
                    reason=summary.get('primary_error') or summary.get('error') or job.get('error', '未知'))

    def fetch(arm, round_index):
        command = '/usr/bin/python3.10 -I -B ' + ROOT + '/supervision_v1/supervise.py probe --arm ' + arm + ' --round ' + str(round_index)
        try:
            result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', 'a800', command],
                                    capture_output=True, text=True, encoding='utf-8', timeout=45)
            return json.loads(result.stdout) if result.returncode == 0 else None
        except (OSError, ValueError, subprocess.SubprocessError):
            return None

    module.probe = probe
    module.fetch = fetch
    return module.main()


if __name__ == '__main__':
    raise SystemExit(main())
