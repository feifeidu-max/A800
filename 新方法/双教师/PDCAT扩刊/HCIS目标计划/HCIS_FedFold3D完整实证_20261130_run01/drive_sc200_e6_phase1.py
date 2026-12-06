#!/usr/bin/env python3
"""Fit the exact SC200 triplets and evaluate the Phase1 five-head query."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time


U = Path('/chencen005/users/duqifei')
MAIN = U / 'hcis_fedfold_full_20261130_run01.k27jyP'
DUAL = U / 'hcis_fedfold_full_e6_sc200_gemini.t5pNi17o'
HOP = U / 'work2_hop3d_readout_20261123_v3/runs'
CPU = U / 'hcis_e6_20261130_gemini_classwise.zPkN7luF'
P1_ST = '34da9fc3fc3a039ed328415870af3f497cf929411b1f590d8143c84df68fe679'
P1_R1 = '0f3a135d6c64201ccac2ab00342fb79174ad01daa546bc68865e46054aa35997'
WORKER = 'phase1_sc200_five_reextract.py'
WORKER_SHA = 'f57c2ebfe1b90cf5aac5663ed006cab34f358ab9b1a71948cef7f1727412f7a7'
PYTHON = '/usr/bin/python3'


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def need(ok, detail):
    if not ok:
        raise RuntimeError(detail)


def load(path):
    return json.loads(path.read_bytes())


def wait(path, deadline):
    while time.monotonic() < deadline:
        try:
            return load(path)
        except (FileNotFoundError, json.JSONDecodeError):
            time.sleep(30)
    raise TimeoutError(f'predecessor did not create a result: {path.name}')


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--core-sha256', required=True)
    ap.add_argument('--support-only', action='store_true')
    a = ap.parse_args()
    core = CPU / 'foundation_personalization.py'
    need(sha(core) == a.core_sha256 and sha(MAIN / WORKER) == WORKER_SHA, 'unexpected program identity')
    expiry = time.monotonic() + 83000
    union = MAIN / 'phase1_sc200_support_r2r5/result'
    pstatus = wait(union.parent / 'finished.json', expiry)
    need(pstatus['armed'] is True and pstatus['exit_code'] == 0, 'Phase1 union support did not complete')
    r1 = MAIN / 'phase1_sc200_support_gpu5/result'
    need(sha(r1 / 'seal.json') == P1_R1, 'r1 support differs')
    env = {k: os.environ[k] for k in ('PATH', 'HOME', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH') if k in os.environ}
    env.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', OMP_NUM_THREADS='2')
    query_args, provenance = [], []
    for r in range(2, 6):
        job = DUAL / f'sc200_e6_dual_r{r}'
        status = wait(job / 'finished.json', expiry)
        need(status['armed'] is True and status['exit_code'] == 0, f'dual support r{r} did not complete')
        key = f'sc200_k5_r{r}'
        dual, phase, hop = job / 'result', union / key, HOP / (key + '_support_s20261106_a1')
        dseal, pseal, hseal = [sha(x / 'seal.json') for x in (dual, phase, hop)]
        out = CPU / (key + '_exact_v1')
        cmd = [PYTHON, '-I', '-B', str(core), 'real', '--dataset', 'sc200', '--shot', '5', '--regis', str(r),
               '--dual', str(dual), '--hop3d', str(hop), '--phase1', str(phase), '--phase1-model-sha256', P1_ST,
               '--classwise', '--out', str(out)]
        subprocess.run(cmd, env=env, check=True)
        summary = load(out / 'e6_summary.json')
        need(summary['status'] == 'complete' and summary['pairing']['identical_selected_key_sets'] is True,
             'not an exact common train-support control')
        provenance.append(dict(registration=r, dual_sha256=dseal, hop_sha256=hseal, phase1_sha256=pseal,
                               cpu_summary_sha256=sha(out / 'e6_summary.json')))
        query_args.extend(('--dual-dir', f'{r}={dual}', '--dual-seal', f'{r}={dseal}'))
    out = MAIN / 'sc200_e6_reextract_pairing.json'
    with out.open('x', encoding='utf-8') as f:
        json.dump({'status': 'complete', 'computed_registrations': provenance, 'r1_support_sha256': P1_R1}, f, indent=2)
    if a.support_only:
        return 0
    args = [PYTHON, '-I', '-B', str(MAIN / 'launch_pool.py'), '--stage', str(MAIN), '--job',
            'phase1_sc200_query_five_gpu5', '--entry', WORKER, '--entry-sha256', WORKER_SHA, '--reservation-id', '35',
            '--limit-seconds', '6900', '--wait-seconds', '3600', '--', '--phase', 'query', '--regis', 'all',
            '--support', str(union), *query_args]
    return subprocess.run(args, check=False).returncode


if __name__ == '__main__':
    sys.exit(main())
