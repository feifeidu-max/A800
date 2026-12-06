#!/usr/bin/env python3
"""Separately register and run the GPU7 batch under both existing shared locks."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

for _k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_k] = '4'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import component_core as core
import component_run as run

GPU_UUID = 'GPU-dba07b47-cd1f-ee6a-5831-9da05744791f'
LOCKS = (run.REPO.parent / 'resource_locks/gpu7.lock',
         run.REPO / 'dual_teacher_v4/work2_joint_20261106/runs/gpu7.lock')
PYTHON = Path('/chencen005/users/duqifei/work2_recovery_20261118_v1/envs/pointcept/bin/python')


def register(plan_path, digest, output):
    plan = run.get_plan(plan_path, digest)
    out = Path(output).resolve()
    core.need(out.parent == HERE and not out.exists() and not out.is_symlink(), 'batch plan must be fresh')
    selections = {}
    for key in run.KEYS:
        folder = HERE / 'selection' / key
        sel_sha = run.sha(folder / 'seal.json')
        ctx, cm, adapter, _ = run.base_context(key, run.SEEDS[0], 'select', HERE, full_verify=False)
        seal = run.verify_stage(cm, adapter, ctx, folder, sel_sha, 'select', run.SEEDS[0])
        core.need(seal['extra']['plan_sha256'] == digest and seal['extra']['query_gt_loaded'] is False
                  and seal['extra']['model_state_sha256'] == plan['entries'][key]['source_model_state_sha256'], 'selection seal mismatch')
        selections[key] = sel_sha
    items = [{'key': key, 'seed': seed, 'selection_sha256': selections[key]} for seed in run.SEEDS for key in run.KEYS]
    for item in items:
        dest = HERE / 'query' / (item['key'] + '_s%d' % item['seed'])
        core.need(not dest.exists() and not dest.is_symlink(), 'query output exists: ' + str(dest))
    batch = {'schema_version': 1, 'kind': 'component_query_batch', 'parent_plan': str(Path(plan_path).resolve()),
             'parent_plan_sha256': digest, 'batch_script_sha256': run.sha(__file__), 'gpu': 7,
             'gpu_uuid': GPU_UUID, 'maximum_preexisting_mib': 1024, 'minimum_free_mib': 24000,
             'snapshot_count': 2, 'snapshot_interval_seconds': 3, 'locks': [str(p) for p in LOCKS],
             'items': items, 'automatic_evaluation': False, 'query_gt_read': False}
    run.write(out, batch)
    print(json.dumps({'stage': 'query_registration', 'batch_plan': str(out), 'sha256': run.sha(out), 'items': len(items)}), flush=True)


def snapshot():
    c = subprocess.run(['nvidia-smi', '-i', '7', '--query-gpu=index,uuid,utilization.gpu,memory.used,memory.free',
                        '--format=csv,noheader,nounits'], capture_output=True, text=True, check=True, timeout=15)
    fields = [v.strip() for v in c.stdout.strip().split(',')]
    core.need(len(fields) == 5 and int(fields[0]) == 7 and fields[1] == GPU_UUID, 'GPU identity mismatch')
    return {'gpu': 7, 'uuid': fields[1], 'utilization': int(fields[2]), 'used_mib': int(fields[3]),
            'free_mib': int(fields[4]), 'utc': datetime.datetime.now(datetime.timezone.utc).isoformat()}


def update(path, obj):
    tmp = path.with_suffix('.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, allow_nan=False)
        f.write('\n')
    tmp.replace(path)


def execute(batch_path, digest, name):
    import re
    core.need(re.fullmatch(r'[a-zA-Z0-9_]+', name) is not None, 'invalid job name')
    batch_path = Path(batch_path).resolve()
    core.need(batch_path.parent == HERE and run.sha(batch_path) == digest, 'batch plan SHA mismatch')
    batch = run.read(batch_path)
    plan = run.get_plan(batch['parent_plan'], batch['parent_plan_sha256'])
    core.need(batch['kind'] == 'component_query_batch' and batch['batch_script_sha256'] == run.sha(__file__)
              and batch['gpu'] == 7 and batch['gpu_uuid'] == GPU_UUID
              and batch['maximum_preexisting_mib'] == 1024 and batch['minimum_free_mib'] == 24000
              and batch['snapshot_count'] == 2 and batch['snapshot_interval_seconds'] == 3
              and batch['locks'] == [str(p) for p in LOCKS] and batch['automatic_evaluation'] is False, 'guard configuration changed')
    expected_pairs = [(key, seed) for seed in run.SEEDS for key in run.KEYS]
    core.need([(i['key'], i['seed']) for i in batch['items']] == expected_pairs, 'query registration differs')
    for item in batch['items']:
        core.need(run.sha(HERE / 'selection' / item['key'] / 'seal.json') == item['selection_sha256'], 'selection seal changed')
        path = HERE / 'query' / (item['key'] + '_s%d' % item['seed'])
        core.need(not path.exists() and not path.is_symlink(), 'query output already exists')
    job = HERE / 'jobs' / name
    job.parent.mkdir(exist_ok=True)
    job.mkdir(exist_ok=False)
    state = {'status': 'initializing', 'plan_sha256': digest, 'completed': 0, 'total': len(batch['items']),
             'automatic_evaluation': False, 'results': []}
    locks = []
    try:
        for path in LOCKS:
            core.need(path.is_file() and not path.is_symlink(), 'existing shared lock unavailable')
            fd = path.open('r+')
            fcntl.flock(fd.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            locks.append(fd)
        snapshots = [snapshot()]
        time.sleep(3)
        snapshots.append(snapshot())
        run.write(job / 'gpu_before.json', snapshots)
        core.need(all(s['used_mib'] <= 1024 and s['free_mib'] >= 24000 for s in snapshots), 'GPU occupied; no query was started')
        env = os.environ.copy()
        env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES='7', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                   OPENBLAS_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4', PYTHONUNBUFFERED='1')
        for k, dirname in (('CUDA_CACHE_PATH', 'cuda'), ('TORCH_EXTENSIONS_DIR', 'torch_extensions'),
                           ('XDG_CACHE_HOME', 'xdg'), ('TORCH_HOME', 'torch')):
            cache = HERE / 'cache' / dirname
            cache.mkdir(parents=True, exist_ok=True)
            env[k] = str(cache)
        fds = tuple(fd.fileno() for fd in locks)
        for index, item in enumerate(batch['items']):
            key, seed = item['key'], item['seed']
            argv = [str(PYTHON), '-I', '-B', str(HERE / 'component_run.py'), 'query',
                    '--plan', batch['parent_plan'], '--plan-sha256', batch['parent_plan_sha256'],
                    '--key', key, '--seed', str(seed), '--guard-fds', *(str(fd) for fd in fds),
                    '--selection-sha256', item['selection_sha256']]
            state.update(status='running', current={'key': key, 'seed': seed}, index=index)
            update(job / 'state.json', state)
            start = time.monotonic()
            with (job / ('%02d_%s_s%d.log' % (index, key, seed))).open('xb') as f:
                child = subprocess.run(argv, env=env, cwd=str(run.REPO), stdin=subprocess.DEVNULL,
                                       stdout=f, stderr=subprocess.STDOUT, pass_fds=fds)
            row = {'key': key, 'seed': seed, 'returncode': child.returncode, 'seconds': time.monotonic() - start}
            if child.returncode == 0:
                row['query_seal_sha256'] = run.sha(HERE / 'query' / (key + '_s%d' % seed) / 'seal.json')
            state['results'].append(row)
            state['completed'] = index + 1 if child.returncode == 0 else index
            update(job / 'state.json', state)
            core.need(child.returncode == 0, 'query failed; subsequent queries not started')
        state['status'] = 'complete'
    except BaseException as exc:
        state.update(status='failed', error_type=type(exc).__name__, error=str(exc))
    finally:
        update(job / 'state.json', state)
        for fd in reversed(locks):
            fd.close()
        run.write(job / 'done.json', state)
    print(json.dumps(state, ensure_ascii=False), flush=True)
    return 0 if state['status'] == 'complete' else 1


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('register'); s.add_argument('--plan', required=True); s.add_argument('--plan-sha256', required=True); s.add_argument('--out', required=True)
    s = sub.add_parser('start'); s.add_argument('--batch-plan', required=True); s.add_argument('--batch-plan-sha256', required=True); s.add_argument('--name', required=True)
    a = p.parse_args()
    if a.cmd == 'register':
        register(a.plan, a.plan_sha256, a.out)
        return 0
    return execute(a.batch_plan, a.batch_plan_sha256, a.name)


if __name__ == '__main__':
    raise SystemExit(main())
