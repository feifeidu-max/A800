#!/usr/bin/env python3
"""Launch one pinned N20-A dense visual readout on GPU7, with owned cleanup."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

BASE = Path('/duqifei/duqifei/fewshot/HOP3D')
ROOT = BASE / 'dual_teacher_v4/work2_render_dense_20261107'
CODE = ROOT / 'code_v1'
PYTHON = str(BASE / 'dual_teacher_v4/work2_conditional_hierarchy_20261107/env_v1/bin/python')
SYSTEM = '/usr/bin/python3.10'
HELPER = BASE / 'dual_teacher_v4/work2_native_semantics_20261107/code/dispatch_smoke.py'
HELPER_SHA = '9f56f87d45b2ce97331b7772e8c5f227ff9ca8c775b3d3c3ceca8c13997113ff'
GPU_LOCK = BASE / 'dual_teacher_v4/work2_joint_20261106/runs/gpu7.lock'
RENDER = BASE / 'dual_teacher_v4/work2_render_semantics_20261107/runs/render'
RENDER_SHA = dict(render_png='e7bba9f18ef8cc5a7881f25c6c4227998da124c5087dfabc2c0f7ba7139925c7',
                  render_arrays='4acac1df5e85b0ae63e4a35d60242ebb208caaeb37ff91a72a3c96b1e7857383',
                  camera='f89b726ff32e0f28e8d1317914d8b9fc9a2d3bfa6ae31c5c51ba7baa0b8ea015')


def sha(path):
    value = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            value.update(block)
    return value.hexdigest()


def common():
    if sha(HELPER) != HELPER_SHA:
        raise ValueError('Owned cleanup helper changed')
    spec = importlib.util.spec_from_file_location('_n20_owned_cleanup', HELPER)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def specification(attempt):
    assets = json.loads((CODE / 'inputs.json').read_text())
    paths = dict(source_root=ROOT / 'source_v1', source_manifest=ROOT / 'source_manifest_v1.json',
                 checkpoint=ROOT / 'artifacts_v1/dinov2_vits14_reg4_pretrain.pth',
                 render_png=RENDER / 'render.png', render_arrays=RENDER / 'render_arrays.npz', camera=RENDER / 'camera.json',
                 mapping=CODE / 'mapping.py', protocol=CODE / 'protocol.md', worker=CODE / 'smoke.py')
    expected = dict(RENDER_SHA, source_manifest=assets['source_manifest_sha256'], checkpoint=assets['checkpoint_sha256'],
                    mapping=sha(paths['mapping']), protocol=sha(paths['protocol']), worker=sha(paths['worker']))
    if any(sha(paths[name]) != digest for name, digest in expected.items()):
        raise ValueError('Frozen N20 asset changed')
    argv = [PYTHON, '-I', '-B', str(paths['worker'])]
    for name in ('source_root', 'source_manifest', 'checkpoint', 'render_png', 'render_arrays', 'camera', 'mapping', 'protocol'):
        argv.extend(['--' + name.replace('_', '-'), str(paths[name])])
    for name in ('source_manifest', 'checkpoint', 'mapping', 'protocol', 'worker'):
        argv.extend(['--' + name.replace('_', '-') + '-sha256', expected[name]])
    argv.extend(['--out-dir', str(ROOT / 'runs' / ('smoke_attempt' + str(attempt)))])
    files = ('smoke.py', 'test_smoke.py', 'mapping.py', 'test_mapping.py', 'dispatch.py', 'protocol.md', 'inputs.json')
    return dict(argv=argv, attempt=attempt, inputs=expected,
                source_sha256={name: sha(CODE / name) for name in files}, gpu=7, cpu_threads=4,
                wall_seconds=180, outer_wall_seconds=210, automatic_next_stage=False)


def main():
    import fcntl
    parser = argparse.ArgumentParser()
    parser.add_argument('--attempt', type=int, default=1)
    parser.add_argument('--worker', action='store_true')
    args = parser.parse_args()
    if args.attempt < 1:
        raise ValueError('Positive attempt required')
    helper, jobs = common(), ROOT / 'jobs'
    name = 'smoke_attempt' + str(args.attempt)
    state, launch, log = (jobs / (name + suffix) for suffix in ('.json', '.launch.json', '.log'))
    if args.worker:
        info = dict(status='running', pid=os.getpid(), started_unix=time.time(), gpu=7, cpu_threads=4)
        helper.save(state, info)
        try:
            with GPU_LOCK.open('a') as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                spec = json.loads(launch.read_text())
                if spec != specification(args.attempt):
                    raise ValueError('Frozen N20 launch changed')
                env = os.environ.copy()
                env.update(CUDA_VISIBLE_DEVICES='7', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                           OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1', HF_HUB_OFFLINE='1', XFORMERS_DISABLED='1')
                child = None
                try:
                    child = subprocess.Popen(spec['argv'], env=env, cwd=str(CODE), start_new_session=True)
                    info['child_pid'] = child.pid
                    helper.save(state, info)
                    try:
                        rc = child.wait(timeout=210)
                        status = 'completed' if rc == 0 else 'failed'
                    except subprocess.TimeoutExpired:
                        rc, status = 124, 'budget_exhausted'
                finally:
                    if child is not None:
                        helper.stop_owned_child(child)
        except Exception as error:
            rc, status = 1, 'failed'
            info['error'] = type(error).__name__ + ': ' + str(error)
        info.update(status=status, returncode=rc, elapsed_seconds=time.time() - info['started_unix'], finished_unix=time.time())
        helper.save(state, info)
        print(json.dumps(info), flush=True)
        return rc
    with (jobs / 'dispatch.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if state.exists() or launch.exists() or (ROOT / 'runs' / name).exists():
            raise ValueError('Existing N20 attempt retained')
        spec = specification(args.attempt)
        with launch.open('x') as stream:
            json.dump(spec, stream, indent=2)
        with log.open('xb') as stream:
            child = subprocess.Popen([SYSTEM, '-I', '-B', str(CODE / 'dispatch.py'), '--worker', '--attempt', str(args.attempt)],
                                     stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                     cwd=str(CODE), start_new_session=True)
        result = dict(pid=child.pid, submitted_unix=time.time(), log=str(log))
        helper.save(jobs / (name + '.submitted.json'), result)
        print(json.dumps(result), flush=True)
        return 0


if __name__ == '__main__':
    raise SystemExit(main())
