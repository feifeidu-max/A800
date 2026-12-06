#!/usr/bin/env python3
"""Launch one fixed N7-A native semantic smoke under the shared GPU7 lock."""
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
DEV = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_selective_20261106/runs/dev')
DATA = Path('/duqifei/duqifei/fewshot/HOP3D/data/ScanNet200')
PYTHON = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
GPU_LOCK = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_joint_20261106/runs/gpu7.lock')
FIXED = {
    'sparseunet16_569.pth': '3e56b14e634d195c3eb64083dd8b6bd09e97b1660aa7266d63b2c8b4ef9677fc',
    'ViT-B-16.pt': '5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f',
    'class_vocabulary.json': '12b76d0006198d74ce7ad52e5eec0c021a287173a25144d6b34ba0a8c297e92f',
    'asset_audit.json': '8a6837bb37fe9498bb8420630edeab24823aa58313f3301ac43e614d169d577f',
    'dev_run': '329f42390b0eb62df5ab713d72dbe4c56b42c9d6170832e53ab7d1b462cdf921',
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


def specification(attempt):
    assets = ROOT / 'assets/regionplc_648b_04e0_v2'
    weight = assets / 'sparseunet16_569.pth'
    clip_weight = ROOT / 'assets/clip_b16_5806_v1/ViT-B-16.pt'
    vocabulary = ROOT / 'code/class_vocabulary.json'
    audit = assets / 'asset_audit.json'
    runtime = ROOT / 'runtime/regionplc_648b_v1'
    paths = {
        'sparseunet16_569.pth': weight, 'ViT-B-16.pt': clip_weight,
        'class_vocabulary.json': vocabulary, 'asset_audit.json': audit,
        'dev_run': DEV / 'run.json',
    }
    for key, path in paths.items():
        if sha(path) != FIXED[key]:
            raise RuntimeError('Fixed input identity changed: ' + key)
    runtime_identity = {str(runtime / 'runtime_manifest.json'): sha(runtime / 'runtime_manifest.json')}
    source_identity = {name: sha(ROOT / 'code' / name) for name in
                       ('smoke_native.py', 'test_smoke.py', 'prepare_runtime.py', 'dispatch_smoke.py')}
    out = ROOT / 'runs' / ('smoke_attempt' + str(attempt))
    argv = [PYTHON, '-I', '-B', str(ROOT / 'code/smoke_native.py'),
            '--runtime-dir', str(runtime), '--weight', str(weight),
            '--clip-weight', str(clip_weight), '--vocabulary', str(vocabulary),
            '--asset-audit', str(audit), '--dev-dir', str(DEV), '--data-root', str(DATA),
            '--out-dir', str(out), '--wall-seconds', '180']
    return dict(argv=argv, source_sha256=source_identity, runtime_sha256=runtime_identity,
                input_sha256=FIXED, attempt=attempt, gpu=7, cpu_threads=4,
                wall_seconds=180, outer_wall_seconds=210, automatic_next_stage=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--status', action='store_true')
    parser.add_argument('--attempt', type=int, default=1)
    args = parser.parse_args()
    if args.attempt < 1:
        raise RuntimeError('Positive attempt required')
    jobs = ROOT / 'jobs'
    jobs.mkdir(parents=True, exist_ok=True)
    name = 'smoke_attempt' + str(args.attempt)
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
                if spec != specification(args.attempt):
                    raise RuntimeError('Frozen launch identity changed')
                env = os.environ.copy()
                manifest = ROOT / 'runtime/regionplc_648b_v1/runtime_manifest.json'
                env.update(CUDA_VISIBLE_DEVICES='7', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                           OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1',
                           HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', DO_NOT_TRACK='1',
                           N7_RUNTIME_MANIFEST_SHA256=spec['runtime_sha256'][str(manifest)],
                           N7_ASSET_AUDIT_SHA256=FIXED['asset_audit.json'])
                child = None
                try:
                    child = subprocess.Popen(spec['argv'], env=env, cwd=str(ROOT / 'code'), start_new_session=True)
                    info['child_pid'] = child.pid
                    save(state, info)
                    try:
                        rc = child.wait(timeout=210)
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
    with (jobs / 'dispatch.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if state.exists() or launch.exists() or (ROOT / 'runs' / name).exists():
            raise RuntimeError('Existing native semantic attempt retained')
        spec = specification(args.attempt)
        with launch.open('x') as stream:
            json.dump(spec, stream, indent=2)
        with log.open('xb') as stream:
            child = subprocess.Popen([PYTHON, '-I', '-B', str(Path(__file__).resolve()),
                                      '--worker', '--attempt', str(args.attempt)],
                                     stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                     cwd=str(ROOT / 'code'), start_new_session=True)
        result = dict(pid=child.pid, submitted_unix=time.time(), log=str(log))
        save(jobs / (name + '.submitted.json'), result)
        print(json.dumps(result))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
