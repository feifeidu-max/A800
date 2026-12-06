#!/usr/bin/env python3
"""Run the five aligned dual-teacher SCPP scopes first on GPU6, before older queues."""
import argparse
from datetime import datetime
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time


ROOT = Path('/chencen005/users/duqifei')
ENTRY = 'query_multihead_dual_scpp_aligned.py'
ENTRY_SHA = 'd14f74a09c09225a8bc5fcaae2b13fb7f07579bf5c0194fc5e81b7bcea816f06'
LAUNCH_SHA = '4ee57f495d662995bb68758dfac369fa6e853e6afe5e448e3a11173b9e199559'
EVAL = 'evaluate_dual_scpp_aligned.py'
PY = '/usr/bin/python3'
WINDOW = '2026-12-01 00:00'


def need(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(p):
    h = hashlib.sha256()
    with p.open('rb') as f:
        for block in iter(lambda: f.read(8 * 1024**2), b''):
            h.update(block)
    return h.hexdigest()


def emit(path, value):
    with path.open('x', encoding='utf-8') as f:
        json.dump(value, f, indent=2, ensure_ascii=True, allow_nan=False)
        f.write('\n')


def wait_for(p, deadline):
    while time.monotonic() < deadline:
        try:
            return json.loads(p.read_bytes())
        except (FileNotFoundError, json.JSONDecodeError):
            time.sleep(45)
    raise TimeoutError('bounded predecessor wait expired: ' + str(p))


def wait_for_window(start_text, deadline):
    book = str(Path.home() / '.local/bin/gpu-book')
    start = datetime.strptime(start_text, '%Y-%m-%d %H:%M')
    while time.monotonic() < deadline:
        snap = json.loads(subprocess.run([book, 'gpus'], check=True, capture_output=True,
                                         text=True, timeout=20).stdout)
        if snap['ok'] is True and snap['stale'] is False and \
           datetime.strptime(snap['sampled_at'], '%Y-%m-%d %H:%M') >= start:
            return
        time.sleep(45)
    raise TimeoutError('reservation window never opened: ' + start_text)


def prep(stage, row, env, base):
    meta = row['scope']
    r = meta['registration']
    scope = f'dualteacher_scpp_k5_r{r}'
    key = f'scpp_k5_r{r}'
    derived = stage / 'scpp_dual_fit_aligned_a1' / key
    parent = stage / 'scpp_dual_fit_cpu_a1' / key
    support = stage / (key + '_dual_support') / 'result'
    expected_seal = derived / 'aligned_seal.json'
    expected_npz = derived / 'aligned_readouts.npz'
    need(r in range(1, 6) and meta['scope'] == scope and row['schema'] == 'hcis_fedfold_dual_scpp_aligned_seal_v1'
         and row['status'] == 'complete' and row['support_only'] is True and row['query_accessed'] is False,
         'unexpected scoped input seal')
    need(row['aligned_seal']['path'] == str(expected_seal) and sha(expected_seal) == row['aligned_seal']['sha256'] and
         row['readouts']['path'] == str(expected_npz) and sha(expected_npz) == row['readouts']['sha256'], 'changed aligned artifacts')
    admitted = json.loads(expected_seal.read_bytes())
    need(all(row[k] == v for k, v in admitted.items()), 'batch seal differs from per-registration input')
    flags = ('--scope', '--dual-support', '--dual-support-sha256', '--e2-report', '--e2-report-sha256',
             '--e4-summary', '--e4-summary-sha256', '--extra-heads', '--extra-heads-sha256')
    argv = admitted['query_argv']
    need(isinstance(argv, list) and len(argv) == 2 * len(flags) and tuple(argv[::2]) == flags, 'unexpected worker arguments')
    args = dict(zip(flags, argv[1::2]))
    need(args['--scope'] == scope and args['--dual-support'] == str(support) and
         args['--dual-support-sha256'] == row['parent_support_sha256'] == meta['support_seal_sha256'] == sha(support / 'seal.json')
         and args['--extra-heads'] == str(expected_npz) and args['--extra-heads-sha256'] == row['readouts']['sha256'],
         'mismatched query input fields')
    for report in ('--e2-report', '--e4-summary'):
        path = Path(args[report]).resolve(strict=True)
        need(parent in path.parents and sha(path) == args[report + '-sha256'], 'report is not bound to its registration')
    cli = ['--stage', str(stage), *argv]
    result = subprocess.run([PY, '-I', '-B', str(stage / ENTRY), *cli, '--check-inputs-only'],
                            env=env, capture_output=True, text=True, timeout=300)
    if result.returncode:
        with (base / (scope + '_preflight.log')).open('x', encoding='utf-8') as f:
            f.write(result.stderr)
        raise RuntimeError('aligned worker CPU preflight failed: ' + scope)
    out = json.loads(result.stdout.splitlines()[-1])
    need(out['scope'] == scope and out['checkpoint_sha256'] == meta['encoder_sha256'] and
         out['scenes'] == 50 and out['points'] == 75624966 and tuple(out['branches'][-len(meta['branches']):]) == tuple(meta['branches']),
         'preflight does not bind registered branches and SCPP axes')
    return scope, cli, {k: out[k] for k in ('checkpoint_sha256', 'branches')}, meta['support_seal_sha256']


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage', required=True, type=Path)
    p.add_argument('--evaluator-sha256', required=True)
    a = p.parse_args()
    d = a.stage.resolve(strict=True)
    need(d.parent == ROOT and d.name.startswith('hcis_fedfold_full_'), 'invalid stage')
    need(sha(d / ENTRY) == ENTRY_SHA and sha(d / 'launch_pool.py') == LAUNCH_SHA and
         re.fullmatch('[0-9a-f]{64}', a.evaluator_sha256) and sha(d / EVAL) == a.evaluator_sha256, 'unexpected staged code')
    base = d / 'scpp_dual_query_aligned_gpu6_flat'
    base.mkdir(mode=0o700)
    env = {k: os.environ[k] for k in ('PATH', 'HOME', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH') if k in os.environ}
    env.update(CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='2', MKL_NUM_THREADS='2', OMP_NUM_THREADS='2')
    deadline = time.monotonic() + 90000
    fitted = wait_for(d / 'scpp_dual_fit_aligned_a1/completed.json', deadline)
    need(fitted['schema'] == 'hcis_fedfold_dual_scpp_aligned_batch_v1' and fitted['status'] == 'complete' and
         fitted['query_accessed'] is False and len(fitted['records']) == 5, 'complete input fits were not produced')
    ready = [prep(d, r, env, base) for r in fitted['records']]
    need({scope for scope, *_ in ready} == {f'dualteacher_scpp_k5_r{i}' for i in range(1, 6)}, 'missing registered scope')
    prepared = []
    for scope, cli, inspected, support_sha in ready:
        r = int(scope[-1])
        key = f'scpp_k5_r{r}'
        support = d / f'{key}_dual_support/result/seal.json'
        fit = d / 'scpp_dual_fit_aligned_a1' / key / 'aligned_seal.json'
        doc, fit_doc = (json.loads(p.read_bytes()) for p in (support, fit))
        branches = inspected['branches']
        branch_sha = hashlib.sha256(json.dumps(branches, separators=(',', ':'), ensure_ascii=True).encode('ascii')).hexdigest()
        identity = {'config_sha256': doc['inputs']['config_sha256'],
                    'checkpoint_sha256': inspected['checkpoint_sha256'], 'support_seal_sha256': support_sha,
                    'parent_fit_seal_sha256': fit_doc['parent_fit_seal']['sha256'],
                    'aligned_readouts_sha256': fit_doc['readouts']['sha256']}
        profile = base / (scope + '_scoring_profile.json')
        emit(profile, dict(schema='hcis_fedfold_dual_scpp_aligned_eval_profile_v1', branches=branches,
                           branch_order_sha256=branch_sha, scopes={scope: identity}))
        prepared.append((scope, cli, profile, sha(profile)))
    wait_for_window(WINDOW, time.monotonic() + 40000)
    print(json.dumps({'window': WINDOW, 'scopes': len(prepared)}), flush=True)
    results = []
    for scope, cli, profile_path, profile_sha in prepared:
        job = 'aligned_' + scope
        cmd = [PY, '-I', '-B', str(d / 'launch_pool.py'), '--stage', str(d), '--job', job,
               '--entry', ENTRY, '--entry-sha256', ENTRY_SHA, '--reservation-id', '57', '--limit-seconds', '7100',
               '--wait-seconds', '600', '--', *cli]
        rc = subprocess.run(cmd, check=False).returncode
        res = d / job / 'result'
        row = dict(scope=scope, predict_rc=rc, evaluation_rc=None)
        if rc == 0 and (res / 'prediction_seal.json').is_file():
            score = [PY, '-I', '-B', str(d / EVAL), '--pred', str(res), sha(res / 'prediction_seal.json'),
                     '--single-scope', scope, '--matrix-profile', str(profile_path), profile_sha, '--out', str(base / (scope + '_scores')),
                     '--scratch-dir', str(base)]
            with (base / (scope + '_eval.log')).open('xb') as log:
                row['evaluation_rc'] = subprocess.run(score, check=False, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
        results.append(row)
        emit(base / (scope + '_finished.json'), row)
        print(json.dumps(row), flush=True)
        if rc == 3:
            break
    ok = len(results) == 5 and all(r['predict_rc'] == r['evaluation_rc'] == 0 for r in results)
    emit(base / 'completed.json', dict(status='complete' if ok else 'needs_review', records=results))
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
