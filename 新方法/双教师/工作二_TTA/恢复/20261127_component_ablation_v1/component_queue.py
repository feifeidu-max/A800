#!/usr/bin/env python3
"""Register or run a CPU-only wait queue feeding the unchanged guarded GPU7 batch."""
import argparse
import datetime
import fcntl
import json
import os
from pathlib import Path
import re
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
import component_batch as batch

POLL_SECONDS = 60


def validate_batch(path, digest):
    path = Path(path).resolve()
    core.need(path.parent == HERE and run.sha(path) == digest, 'batch plan SHA mismatch')
    b = run.read(path)
    run.get_plan(b['parent_plan'], b['parent_plan_sha256'])
    core.need(b['kind'] == 'component_query_batch' and b['batch_script_sha256'] == run.sha(HERE / 'component_batch.py')
              and b['gpu'] == 7 and b['gpu_uuid'] == batch.GPU_UUID
              and b['maximum_preexisting_mib'] == 1024 and b['minimum_free_mib'] == 24000
              and b['snapshot_count'] == 2 and b['snapshot_interval_seconds'] == 3
              and b['locks'] == [str(p) for p in batch.LOCKS]
              and [(i['key'], i['seed']) for i in b['items']] == [(k, s) for s in run.SEEDS for k in run.KEYS],
              'registered GPU batch or guard changed')
    return b


def allowed(samples):
    return (len(samples) == 2 and all(s['gpu'] == 7 and s['uuid'] == batch.GPU_UUID
            and s['used_mib'] <= 1024 and s['free_mib'] >= 24000 for s in samples))


def probe():
    """Briefly acquire both locks, sample twice, and always release before waiting."""
    held = []
    try:
        for path in batch.LOCKS:
            core.need(path.is_file() and not path.is_symlink(), 'existing shared lock unavailable')
            f = path.open('r+')
            try:
                fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                f.close()
                return {'ready': False, 'reason': 'shared_lock_busy', 'samples': []}
            held.append(f)
        samples = [batch.snapshot()]
        time.sleep(3)
        samples.append(batch.snapshot())
        return {'ready': allowed(samples), 'reason': 'ready' if allowed(samples) else 'memory_busy', 'samples': samples}
    finally:
        for f in reversed(held):
            f.close()


def register(batch_path, digest, output):
    core.need(os.environ.get('CUDA_VISIBLE_DEVICES') == '', 'queue registration must be CPU-only')
    validate_batch(batch_path, digest)
    output = Path(output).resolve()
    core.need(output.parent == HERE and not output.exists() and not output.is_symlink(), 'fresh queue plan required')
    plan = {'schema_version': 1, 'kind': 'component_gpu7_wait_queue', 'batch_plan': str(Path(batch_path).resolve()),
            'batch_plan_sha256': digest, 'queue_code_sha256': run.sha(__file__),
            'poll_seconds': POLL_SECONDS, 'locks': [str(p) for p in batch.LOCKS], 'gpu_uuid': batch.GPU_UUID,
            'maximum_preexisting_mib': 1024, 'minimum_free_mib': 24000,
            'snapshot_count': 2, 'snapshot_interval_seconds': 3, 'auto_evaluate': False,
            'policy': 'wait without locks; recheck locks and memory in original guarded batch before GPU work'}
    run.write(output, plan)
    print(json.dumps({'stage': 'queue_registration', 'path': str(output), 'sha256': run.sha(output),
                      'status': 'registered_only_no_process_started'}), flush=True)


def execute(queue_path, digest, name):
    core.need(re.fullmatch(r'[a-zA-Z0-9_]+', name) is not None, 'invalid queue name')
    queue_path = Path(queue_path).resolve()
    core.need(queue_path.parent == HERE and run.sha(queue_path) == digest, 'queue plan SHA mismatch')
    q = run.read(queue_path)
    core.need(q['kind'] == 'component_gpu7_wait_queue' and q['queue_code_sha256'] == run.sha(__file__)
              and q['poll_seconds'] == POLL_SECONDS and q['locks'] == [str(p) for p in batch.LOCKS]
              and q['gpu_uuid'] == batch.GPU_UUID and q['maximum_preexisting_mib'] == 1024
              and q['minimum_free_mib'] == 24000 and q['snapshot_count'] == 2
              and q['snapshot_interval_seconds'] == 3 and q['auto_evaluate'] is False, 'queue guard changed')
    b = validate_batch(q['batch_plan'], q['batch_plan_sha256'])
    for item in b['items']:
        core.need(run.sha(HERE / 'selection' / item['key'] / 'seal.json') == item['selection_sha256'], 'selection seal changed')
        path = HERE / 'query' / (item['key'] + '_s%d' % item['seed'])
        core.need(not path.exists() and not path.is_symlink(), 'query output already exists')
    job = HERE / 'queue_jobs' / name
    job.parent.mkdir(exist_ok=True)
    job.mkdir(exist_ok=False)
    state = {'status': 'waiting', 'queue_plan_sha256': digest, 'polls': 0, 'attempts': 0,
             'automatic_evaluation': False, 'started_utc': datetime.datetime.now(datetime.timezone.utc).isoformat()}
    try:
        while True:
            observation = probe()
            state.update(status='waiting', polls=state['polls'] + 1, last_probe=observation)
            batch.update(job / 'state.json', state)
            if not observation['ready']:
                time.sleep(POLL_SECONDS)
                continue
            attempt = state['attempts']
            state['attempts'] += 1
            attempt_name = '%s_attempt_%03d' % (name, attempt)
            state.update(status='starting_guarded_batch', batch_job=attempt_name)
            batch.update(job / 'state.json', state)
            argv = [str(batch.PYTHON), '-I', '-B', str(HERE / 'component_batch.py'), 'start',
                    '--batch-plan', q['batch_plan'], '--batch-plan-sha256', q['batch_plan_sha256'], '--name', attempt_name]
            with (job / ('attempt_%03d.log' % attempt)).open('xb') as stream:
                child = subprocess.run(argv, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                       env=os.environ.copy(), cwd=str(run.REPO))
            result_path = HERE / 'jobs' / attempt_name / 'done.json'
            core.need(result_path.is_file(), 'guarded batch did not write a receipt')
            result = run.read(result_path)
            state['last_batch_done_sha256'] = run.sha(result_path)
            if child.returncode == 0:
                core.need(result['status'] == 'complete' and result['completed'] == 40, 'batch completion mismatch')
                state.update(status='complete', completed=40)
                break
            busy = (result.get('completed') == 0 and not result.get('results') and
                    (result.get('error_type') == 'BlockingIOError' or
                     result.get('error') == 'GPU occupied; no query was started'))
            core.need(busy, 'guarded batch failed; queue will not retry a started query')
            state.update(status='waiting', last_batch_failure=result.get('error'))
            batch.update(job / 'state.json', state)
            time.sleep(POLL_SECONDS)
    except BaseException as exc:
        state.update(status='failed', error_type=type(exc).__name__, error=str(exc))
    state['ended_utc'] = datetime.datetime.now(datetime.timezone.utc).isoformat()
    batch.update(job / 'state.json', state)
    run.write(job / 'done.json', state)
    print(json.dumps(state, ensure_ascii=False), flush=True)
    return 0 if state['status'] == 'complete' else 1


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest='cmd', required=True)
    s = sub.add_parser('register'); s.add_argument('--batch-plan', required=True); s.add_argument('--batch-plan-sha256', required=True); s.add_argument('--out', required=True)
    s = sub.add_parser('start'); s.add_argument('--queue-plan', required=True); s.add_argument('--queue-plan-sha256', required=True); s.add_argument('--name', required=True)
    s = sub.add_parser('self-test')
    a = p.parse_args()
    if a.cmd == 'register':
        register(a.batch_plan, a.batch_plan_sha256, a.out)
    elif a.cmd == 'start':
        return execute(a.queue_plan, a.queue_plan_sha256, a.name)
    else:
        good = {'gpu': 7, 'uuid': batch.GPU_UUID, 'used_mib': 1024, 'free_mib': 24000}
        core.need(allowed([good, good]), 'threshold boundary rejected')
        core.need(not allowed([good, dict(good, used_mib=1025)]), 'busy GPU accepted')
        core.need(not allowed([good, dict(good, free_mib=23999)]), 'low free memory accepted')
        core.need(not allowed([good, dict(good, uuid='incorrect')]), 'wrong GPU accepted')
        core.need(not allowed([good]), 'missing snapshot accepted')
        print(json.dumps({'status': 'pass', 'threshold_boundary': True, 'busy_rejected': True,
                          'low_free_rejected': True, 'wrong_uuid_rejected': True,
                          'single_snapshot_rejected': True, 'gpu_queried': False}))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
