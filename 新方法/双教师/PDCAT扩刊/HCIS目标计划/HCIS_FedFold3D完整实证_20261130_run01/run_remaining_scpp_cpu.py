#!/usr/bin/env python3
"""Finish the remaining CPU-only SCPP controls as their sealed inputs arrive."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


U = Path('/chencen005/users/duqifei')
S = U / 'hcis_fedfold_full_20261130_run01.k27jyP'
FED = U / 'HCIS_fedfold3d_dp_fedavg_scpp_20261130_run01.4lk0vLO0'
WIRE = U / 'HCIS_fedfold3d_fp16_dual_scpp_20261130.W180u2BM'
TASK = {'wire': (WIRE / 'audit_fp16_stats_dual_scpp.py', '2841fdc40fbf84408c4549441ed6ad40864db8cc892ba8fb2cbb1528cefe5427'),
        'fedavg': (FED / 'dp_fedavg_scpp.py', 'f088bb21eae995a0654c682405fc9a9ab86168b3e4f6ce672de464fdff1501a1'),
        'dp_fp16': (S / 'dp_fp16_dual_scpp.py', '25d26f48ca0669abcfa69d404055034c842d52fbf9b6635e3cfd21319e5c7e44')}
PY = '/usr/bin/python3'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def wait(path, deadline):
    while time.monotonic() < deadline:
        try:
            return json.loads(path.read_bytes())
        except (FileNotFoundError, json.JSONDecodeError):
            time.sleep(30)
    raise TimeoutError(f'no real sealed input before deadline: {path.name}')


def main():
    if any(sha(p) != h for p, h in TASK.values()):
        raise RuntimeError('CPU program differs from the verified SCPP controls')
    out = S / 'scpp_dual_remaining_cpu_a1'
    out.mkdir(mode=0o700)
    env = {k: os.environ[k] for k in ('PATH', 'HOME', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH') if k in os.environ}
    env.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', OMP_NUM_THREADS='2')
    deadline = time.monotonic() + 66000
    recorded = []

    def run(kind, log_label, args):
        cmd = [PY, '-I', '-B', str(TASK[kind][0]), *args]
        with (out / (log_label + '.log')).open('xb') as log:
            rc = subprocess.run(cmd, check=False, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
        recorded.append(dict(kind=kind, label=log_label, returncode=rc))
        print(json.dumps(recorded[-1]), flush=True)
        return rc

    data = {}
    for r in (2, 3, 4, 5):
        key = f'scpp_k5_r{r}'
        job = S / (key + '_dual_support')
        status = wait(job / 'finished.json', deadline)
        if status.get('armed') is not True or status.get('exit_code') != 0:
            recorded.append(dict(label=key, missing_support=True))
            continue
        support_dir = job / 'result'
        seal = wait(support_dir / 'seal.json', deadline)
        if seal.get('stage') != 'support' or seal.get('key') != key or seal.get('status') != 'complete':
            raise RuntimeError('wrong sealed support')
        pin = sha(support_dir / 'seal.json')
        data[r] = (key, pin)
        run('wire', key + '_wire', ['--support-dir', str(support_dir), '--support-seal-sha256', pin,
                                    '--out', str(WIRE / f'e2_fp16_stats_dualteacher_{key}_run01.json')])
        run('fedavg', key + '_fedavg', ['--support', str(support_dir), '--seal', pin, '--out', str(FED / f'evidence_r{r}')])
    if data:
        report = wait(S / 'scpp_dual_fit_aligned_a1/completed.json', deadline)
        if report.get('status') != 'complete' or report.get('query_accessed') is not False:
            raise RuntimeError('aligned fit did not complete')
        args = ['--registrations', *(str(r) for r in data), '--out', str(S / 'scpp_dual_fp16_transport_r2r5_20261130_run01.json')]
        for r, (key, pin) in data.items():
            relative = 'scpp_dual_fit_aligned_a1'
            path = S / relative / key / 'aligned_seal.json'
            doc = wait(path, deadline)
            if doc.get('parent_support_sha256') != pin:
                raise RuntimeError('aligned fit did not use the same support')
            args += ['--bind', str(r), pin, relative, sha(path)]
        run('dp_fp16', 'dp_fp16_r2r5', args)
    complete = len(data) == 4 and len(recorded) == 9 and all(row.get('returncode') == 0 for row in recorded)
    with (out / 'completed.json').open('x', encoding='utf-8') as f:
        json.dump(dict(status='complete' if complete else 'needs_review', records=recorded), f, indent=2)
    return 0 if complete else 1


if __name__ == '__main__':
    sys.exit(main())
