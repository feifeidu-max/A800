#!/usr/bin/env python3
"""Launch one source support cache after a verified N7-A smoke; no automatic next stage."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_native_semantics_20261107')
SELECTIVE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_selective_20261106/runs')
PYTHON = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
GPU_LOCK = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_joint_20261106/runs/gpu7.lock')
FIXED = {
    'bank/manifest.json': 'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42',
    'bank/control_memory.npz': '0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a',
    'dev/run.json': '329f42390b0eb62df5ab713d72dbe4c56b42c9d6170832e53ab7d1b462cdf921',
}


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    os.replace(temporary, path)


def stop_owned_child(child):
    if child.poll() is None:
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        try:
            child.wait(timeout=15)
        except subprocess.TimeoutExpired:
            try:
                os.killpg(child.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            child.wait()
    else:
        child.wait()


def specification(attempt, smoke_attempt, audit_name):
    for name, expected in FIXED.items():
        if sha(SELECTIVE / name) != expected:
            raise RuntimeError('Fixed source input identity changed: ' + name)
    smoke = ROOT / 'runs' / ('smoke_attempt' + str(smoke_attempt))
    summary = json.loads((smoke / 'summary.json').read_text())
    if summary.get('status') != 'completed' or summary.get('smoke_passed') is not True:
        raise RuntimeError('N7-A must pass before support caching')
    if sha(smoke / 'output_seal.json') != summary['output_seal_sha256']:
        raise RuntimeError('N7-A output seal changed')
    if '/' in audit_name or '\\' in audit_name or not audit_name.endswith('.json'):
        raise RuntimeError('An audit basename is required')
    audit_path = ROOT / 'runs/audits' / audit_name
    audit = json.loads(audit_path.read_text())
    if audit.get('passed') is not True:
        raise RuntimeError('N7-A independent audit must pass')
    if (audit.get('smoke_out') != str(smoke)
            or audit.get('summary_sha256') != sha(smoke / 'summary.json')
            or audit.get('output_seal_sha256') != sha(smoke / 'output_seal.json')):
        raise RuntimeError('N7-A audit belongs to different outputs')
    evidence = {str(path): sha(path) for path in (smoke / 'summary.json', smoke / 'output_seal.json', audit_path)}
    source = {name: sha(ROOT / 'code' / name) for name in
              ('cache_source.py', 'test_cache_source.py', 'dispatch_source_cache.py')}
    out = ROOT / 'runs' / ('source_cache_attempt' + str(attempt))
    argv = [PYTHON, '-I', '-B', str(ROOT / 'code/cache_source.py'),
            '--bank-dir', str(SELECTIVE / 'bank'), '--dev-dir', str(SELECTIVE / 'dev'),
            '--out-dir', str(out), '--wall-seconds', '3600']
    return dict(argv=argv, input_sha256=FIXED, source_sha256=source, smoke_evidence_sha256=evidence,
                attempt=attempt, smoke_attempt=smoke_attempt, audit_name=audit_name, gpu=7, cpu_threads=4,
                wall_seconds=3600, outer_wall_seconds=3630, automatic_next_stage=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--status', action='store_true')
    parser.add_argument('--attempt', type=int, default=1)
    parser.add_argument('--smoke-attempt', type=int, required=True)
    parser.add_argument('--audit-name', required=True)
    args = parser.parse_args()
    if args.attempt < 1 or args.smoke_attempt < 1:
        raise RuntimeError('Positive attempts required')
    jobs = ROOT / 'jobs'
    jobs.mkdir(parents=True, exist_ok=True)
    name = 'source_cache_attempt' + str(args.attempt)
    state, launch, log = jobs / (name + '.json'), jobs / (name + '.launch.json'), jobs / (name + '.log')
    if args.status:
        print(state.read_text() if state.exists() else '{"status":"not_started"}')
        return 0
    if args.worker:
        info = dict(pid=os.getpid(), status='running', started_unix=time.time(), log=str(log), gpu=7)
        save(state, info)
        try:
            with GPU_LOCK.open('a') as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                spec = json.loads(launch.read_text())
                if spec != specification(args.attempt, args.smoke_attempt, args.audit_name):
                    raise RuntimeError('Frozen source cache launch changed')
                env = os.environ.copy()
                env.update(CUDA_VISIBLE_DEVICES='7', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                           OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1',
                           HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', DO_NOT_TRACK='1')
                child = None
                try:
                    child = subprocess.Popen(spec['argv'], env=env, cwd=str(ROOT / 'code'), start_new_session=True)
                    info['child_pid'] = child.pid
                    save(state, info)
                    try:
                        rc = child.wait(timeout=3630)
                        status = 'completed' if rc == 0 else 'failed'
                    except subprocess.TimeoutExpired:
                        rc, status = 124, 'budget_exhausted'
                finally:
                    if child is not None:
                        stop_owned_child(child)
        except Exception as error:
            rc, status = 1, 'failed'
            info['error'] = str(error)
        info.update(status=status, returncode=rc, finished_unix=time.time(),
                    elapsed_seconds=time.time() - info['started_unix'])
        save(state, info)
        print(json.dumps(info), flush=True)
        return rc
    with (jobs / 'dispatch_source.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if state.exists() or launch.exists() or (ROOT / 'runs' / name).exists():
            raise RuntimeError('Existing source cache attempt retained')
        spec = specification(args.attempt, args.smoke_attempt, args.audit_name)
        with launch.open('x') as stream:
            json.dump(spec, stream, indent=2)
        with log.open('xb') as stream:
            child = subprocess.Popen([PYTHON, '-I', '-B', str(Path(__file__).resolve()), '--worker',
                                      '--attempt', str(args.attempt), '--smoke-attempt', str(args.smoke_attempt),
                                      '--audit-name', args.audit_name], stdin=subprocess.DEVNULL,
                                     stdout=stream, stderr=subprocess.STDOUT, cwd=str(ROOT / 'code'), start_new_session=True)
        result = dict(pid=child.pid, submitted_unix=time.time(), log=str(log))
        save(jobs / (name + '.submitted.json'), result)
        print(json.dumps(result))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
