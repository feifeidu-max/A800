#!/usr/bin/env python3
"""Launch the fixed CPU-only N7 support OOF probe after both cache audits pass."""
import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_native_semantics_20261107')
BANK = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_selective_20261106/runs/bank')
PYTHON = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
BASE_SHA = '9f56f87d45b2ce97331b7772e8c5f227ff9ca8c775b3d3c3ceca8c13997113ff'
FIXED_CODE = {
    'fit_support.py': 'd3b3b8bc2d53fe595f4203910477cb7b6cef135e0e3c24d08ee320bcb8141a52',
    'test_fit_support.py': 'f404b2506efae7faf3b0c43c70f4742a346c4fa7d44ee16cc4701de7be8f7b84',
    'verify_caches.py': '340c4e5299a7a22c448017eacf020f57a110d660a7be0b0fc9fedb082b05802d',
}
FIXED_BANK = {
    'control_memory.npz': '0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a',
    'manifest.json': 'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42',
}


def sha(path):
    digest = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


base_path = Path(__file__).resolve().with_name('dispatch_smoke.py')
if sha(base_path) != BASE_SHA:
    raise RuntimeError('Frozen launch helper changed')
base_spec = importlib.util.spec_from_file_location('_n7_fit_launch_helper', base_path)
base = importlib.util.module_from_spec(base_spec)
base_spec.loader.exec_module(base)
save, stop_owned_child = base.save, base.stop_owned_child


def cache_evidence(kind, attempt):
    name = kind + '_cache_attempt' + str(attempt)
    cache = ROOT / 'runs' / name
    job = ROOT / 'jobs' / (name + '.json')
    audit_path = ROOT / 'runs/audits' / (name + '_audit.json')
    manifest_path, seal_path = cache / 'manifest.json', cache / 'cache_seal.json'
    manifest = json.loads(manifest_path.read_text())
    audit = json.loads(audit_path.read_text())
    manifest_sha, seal_sha = sha(manifest_path), sha(seal_path)
    if (json.loads(job.read_text()).get('status') != 'completed'
            or manifest.get('status') != 'completed' or manifest.get('calibration_allowed') is not True
            or manifest.get('cache_seal_sha256') != seal_sha):
        raise RuntimeError('Completed ' + kind + ' cache required')
    if (audit.get('passed') is not True or audit.get('cache_kind') != kind or audit.get('cache_out') != str(cache)
            or audit.get('manifest_sha256') != manifest_sha or audit.get('cache_seal_sha256') != seal_sha
            or audit.get('verifier_sha256') != FIXED_CODE['verify_caches.py']):
        raise RuntimeError('Matching independent ' + kind + ' cache audit required')
    evidence = {str(path): sha(path) for path in (job, audit_path, manifest_path, seal_path, cache / (kind + '_support.npz'))}
    return cache, seal_sha, evidence


def specification(attempt, source_attempt, native_attempt):
    for name, expected in FIXED_CODE.items():
        if sha(ROOT / 'code' / name) != expected:
            raise RuntimeError('Frozen fit code changed: ' + name)
    for name, expected in FIXED_BANK.items():
        if sha(BANK / name) != expected:
            raise RuntimeError('Frozen bank changed: ' + name)
    source, source_seal, evidence = cache_evidence('source', source_attempt)
    native, native_seal, native_evidence = cache_evidence('native', native_attempt)
    evidence.update(native_evidence)
    out = ROOT / 'runs' / ('fit_attempt' + str(attempt))
    argv = [PYTHON, '-I', '-B', str(ROOT / 'code/fit_support.py'), '--bank', str(BANK / 'control_memory.npz'),
            '--bank-manifest', str(BANK / 'manifest.json'), '--source-cache', str(source / 'source_support.npz'),
            '--source-seal', str(source / 'cache_seal.json'), '--source-seal-sha256', source_seal,
            '--native-cache', str(native / 'native_support.npz'), '--native-seal', str(native / 'cache_seal.json'),
            '--native-seal-sha256', native_seal, '--output', str(out), '--budget-seconds', '1200']
    return dict(argv=argv, source_sha256=dict(FIXED_CODE, dispatch_fit=sha(Path(__file__).resolve()), dispatch_helper=BASE_SHA),
                bank_sha256=FIXED_BANK, cache_evidence_sha256=evidence, attempt=attempt,
                source_attempt=source_attempt, native_attempt=native_attempt, gpu=None, cpu_threads=4,
                wall_seconds=1200, outer_wall_seconds=1230, automatic_next_stage=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--status', action='store_true')
    parser.add_argument('--attempt', type=int, default=1)
    parser.add_argument('--source-attempt', type=int, required=True)
    parser.add_argument('--native-attempt', type=int, required=True)
    args = parser.parse_args()
    if min(args.attempt, args.source_attempt, args.native_attempt) < 1:
        raise RuntimeError('Positive attempts required')
    jobs = ROOT / 'jobs'
    jobs.mkdir(parents=True, exist_ok=True)
    name = 'fit_attempt' + str(args.attempt)
    state, launch, log = jobs / (name + '.json'), jobs / (name + '.launch.json'), jobs / (name + '.log')
    if args.status:
        print(state.read_text() if state.exists() else '{"status":"not_started"}')
        return 0
    if args.worker:
        info = dict(pid=os.getpid(), status='running', started_unix=time.time(), log=str(log), gpu=None)
        save(state, info)
        try:
            with (jobs / 'fit_cpu.lock').open('a') as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                spec = json.loads(launch.read_text())
                if spec != specification(args.attempt, args.source_attempt, args.native_attempt):
                    raise RuntimeError('Frozen OOF launch changed')
                env = os.environ.copy()
                env.update(CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                           OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1')
                child = None
                try:
                    child = subprocess.Popen(spec['argv'], env=env, cwd=str(ROOT / 'code'), start_new_session=True)
                    info['child_pid'] = child.pid
                    save(state, info)
                    try:
                        rc = child.wait(timeout=1230)
                        status = 'completed' if rc == 0 else 'failed'
                    except subprocess.TimeoutExpired:
                        rc, status = 124, 'budget_exhausted'
                finally:
                    if child is not None:
                        stop_owned_child(child)
        except Exception as error:
            rc, status = 1, 'failed'
            info['error'] = str(error)
        info.update(status=status, returncode=rc, finished_unix=time.time(), elapsed_seconds=time.time() - info['started_unix'])
        save(state, info)
        print(json.dumps(info), flush=True)
        return rc
    with (jobs / 'dispatch_fit.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if state.exists() or launch.exists() or (ROOT / 'runs' / name).exists():
            raise RuntimeError('Existing OOF attempt retained')
        spec = specification(args.attempt, args.source_attempt, args.native_attempt)
        with launch.open('x') as stream:
            json.dump(spec, stream, indent=2)
        with log.open('xb') as stream:
            child = subprocess.Popen([PYTHON, '-I', '-B', str(Path(__file__).resolve()), '--worker',
                                      '--attempt', str(args.attempt), '--source-attempt', str(args.source_attempt),
                                      '--native-attempt', str(args.native_attempt)], stdin=subprocess.DEVNULL,
                                     stdout=stream, stderr=subprocess.STDOUT, cwd=str(ROOT / 'code'), start_new_session=True)
        result = dict(pid=child.pid, submitted_unix=time.time(), log=str(log))
        save(jobs / (name + '.submitted.json'), result)
        print(json.dumps(result))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
