#!/usr/bin/env python3
"""Launch one frozen native cache after the source worker has completed."""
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
SELECTIVE = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_selective_20261106/runs')
PYTHON = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
GPU_LOCK = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_joint_20261106/runs/gpu7.lock')
BASE_SHA = '9f56f87d45b2ce97331b7772e8c5f227ff9ca8c775b3d3c3ceca8c13997113ff'
FIXED = {
    'control': '0dc5c1a1a507b46d3740af1100f45faa5e56b5aea93568070b811756e3ee189a',
    'bank_manifest': 'ced53873d551eb0fd44e3df73cc2f7e951c0b58a2861fe530d9178857da3bb42',
    'weight': '3e56b14e634d195c3eb64083dd8b6bd09e97b1660aa7266d63b2c8b4ef9677fc',
    'clip_weight': '5806e77cd80f8b59890b7e101eabd078d9fb84e6937f9e85e4ecb61988df416f',
    'vocabulary': '12b76d0006198d74ce7ad52e5eec0c021a287173a25144d6b34ba0a8c297e92f',
    'runtime': '1ee0145e9bda86c0c2c5fea11c9d0feebe3c11aa0439954143148640f2bfa0bf',
    'asset_audit': '8a6837bb37fe9498bb8420630edeab24823aa58313f3301ac43e614d169d577f',
    'smoke_audit': '1ba4cd990623c13d286c2970fb27c6121ef4a08334b73e17e7bb6b253b91629a',
    'smoke_summary': '6f6b3fd09578bd0daf2344460c2e934cc0182b8bdfdd6c9a818953f1eea0341b',
    'smoke_seal': '56716f50d4deedc44aaf922dd244b83c51d56585a0a64ad245e8709570bd05b6',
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
base_spec = importlib.util.spec_from_file_location('_n7_dispatch_helper', base_path)
base = importlib.util.module_from_spec(base_spec)
base_spec.loader.exec_module(base)
save, stop_owned_child = base.save, base.stop_owned_child


def specification(attempt, source_attempt):
    bank = SELECTIVE / 'bank'
    assets = ROOT / 'assets/regionplc_648b_04e0_v2'
    runtime = ROOT / 'runtime/regionplc_648b_v1'
    smoke = ROOT / 'runs/smoke_attempt2'
    audit_path = ROOT / 'runs/audits/smoke_attempt2_audit.json'
    paths = dict(control=bank / 'control_memory.npz', bank_manifest=bank / 'manifest.json',
                 weight=assets / 'sparseunet16_569.pth', clip_weight=ROOT / 'assets/clip_b16_5806_v1/ViT-B-16.pt',
                 vocabulary=ROOT / 'code/class_vocabulary.json', runtime=runtime / 'runtime_manifest.json',
                 asset_audit=assets / 'asset_audit.json', smoke_audit=audit_path,
                 smoke_summary=smoke / 'summary.json', smoke_seal=smoke / 'output_seal.json')
    for key, path in paths.items():
        if sha(path) != FIXED[key]:
            raise RuntimeError('Fixed native cache input changed: ' + key)
    audit = json.loads(audit_path.read_text())
    if (audit.get('passed') is not True or audit.get('smoke_out') != str(smoke)
            or audit.get('summary_sha256') != FIXED['smoke_summary']
            or audit.get('output_seal_sha256') != FIXED['smoke_seal']):
        raise RuntimeError('Matching N7-A audit required')
    source = ROOT / 'runs' / ('source_cache_attempt' + str(source_attempt))
    source_job = ROOT / 'jobs' / ('source_cache_attempt' + str(source_attempt) + '.json')
    manifest = json.loads((source / 'manifest.json').read_text())
    if (json.loads(source_job.read_text()).get('status') != 'completed'
            or manifest.get('status') != 'completed' or manifest.get('calibration_allowed') is not True
            or manifest.get('cache_seal_sha256') != sha(source / 'cache_seal.json')):
        raise RuntimeError('Source cache must complete before native starts')
    source_evidence = {str(path): sha(path) for path in (source_job, source / 'manifest.json', source / 'cache_seal.json')}
    code_identity = {name: sha(ROOT / 'code' / name) for name in
                     ('cache_native.py', 'test_cache_native.py', 'smoke_native.py', 'test_smoke.py',
                      'prepare_runtime.py', 'dispatch_native_cache.py', 'dispatch_smoke.py')}
    out = ROOT / 'runs' / ('native_cache_attempt' + str(attempt))
    argv = [PYTHON, '-I', '-B', str(ROOT / 'code/cache_native.py'),
            '--bank-dir', str(bank), '--runtime-dir', str(runtime), '--weight', str(paths['weight']),
            '--clip-weight', str(paths['clip_weight']), '--vocabulary', str(paths['vocabulary']),
            '--asset-audit', str(paths['asset_audit']), '--smoke-dir', str(smoke), '--smoke-audit', str(audit_path),
            '--out-dir', str(out), '--wall-seconds', '1800']
    return dict(argv=argv, source_sha256=code_identity, input_sha256=FIXED,
                source_cache_evidence_sha256=source_evidence, source_attempt=source_attempt,
                attempt=attempt, gpu=7, cpu_threads=4, wall_seconds=1800, outer_wall_seconds=1830,
                automatic_next_stage=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--status', action='store_true')
    parser.add_argument('--attempt', type=int, default=1)
    parser.add_argument('--source-attempt', type=int, required=True)
    args = parser.parse_args()
    if args.attempt < 1 or args.source_attempt < 1:
        raise RuntimeError('Positive attempts required')
    jobs = ROOT / 'jobs'
    jobs.mkdir(parents=True, exist_ok=True)
    name = 'native_cache_attempt' + str(args.attempt)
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
                if spec != specification(args.attempt, args.source_attempt):
                    raise RuntimeError('Frozen native cache launch changed')
                env = os.environ.copy()
                env.update(CUDA_VISIBLE_DEVICES='7', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                           OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1', HF_HUB_OFFLINE='1',
                           HF_HUB_DISABLE_TELEMETRY='1', DO_NOT_TRACK='1',
                           N7_RUNTIME_MANIFEST_SHA256=FIXED['runtime'], N7_ASSET_AUDIT_SHA256=FIXED['asset_audit'],
                           N7_SMOKE_AUDIT_SHA256=FIXED['smoke_audit'], N7_SMOKE_OUTPUT_SEAL_SHA256=FIXED['smoke_seal'])
                child = None
                try:
                    child = subprocess.Popen(spec['argv'], env=env, cwd=str(ROOT / 'code'), start_new_session=True)
                    info['child_pid'] = child.pid
                    save(state, info)
                    try:
                        rc = child.wait(timeout=1830)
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
    with (jobs / 'dispatch_native.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if state.exists() or launch.exists() or (ROOT / 'runs' / name).exists():
            raise RuntimeError('Existing native cache attempt retained')
        spec = specification(args.attempt, args.source_attempt)
        with launch.open('x') as stream:
            json.dump(spec, stream, indent=2)
        with log.open('xb') as stream:
            child = subprocess.Popen([PYTHON, '-I', '-B', str(Path(__file__).resolve()), '--worker',
                                      '--attempt', str(args.attempt), '--source-attempt', str(args.source_attempt)],
                                     stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                     cwd=str(ROOT / 'code'), start_new_session=True)
        result = dict(pid=child.pid, submitted_unix=time.time(), log=str(log))
        save(jobs / (name + '.submitted.json'), result)
        print(json.dumps(result))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
