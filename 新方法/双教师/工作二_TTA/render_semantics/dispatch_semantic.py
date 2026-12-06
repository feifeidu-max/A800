#!/usr/bin/env python3
"""Launch one fixed offline N6-B semantic evidence probe under the shared GPU7 lock."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_render_semantics_20261107')
DEV = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_selective_20261106/runs/dev')
PYTHON = '/usr/bin/python3.10'
GPU_LOCK = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_joint_20261106/runs/gpu7.lock')
FIXED = {
    'render.png': 'e7bba9f18ef8cc5a7881f25c6c4227998da124c5087dfabc2c0f7ba7139925c7',
    'render_arrays.npz': '4acac1df5e85b0ae63e4a35d60242ebb208caaeb37ff91a72a3c96b1e7857383',
    'class_vocabulary.json': '12b76d0006198d74ce7ad52e5eec0c021a287173a25144d6b34ba0a8c297e92f',
    'yoloe-11s-seg.pt': '8e439445c87338b79d9ce21dec109f4621e26df67e94d26ea1a98c1e64dce3e3',
    'mobileclip_blt.pt': '670844f7a886dd6eff7a9285adfc53f3d3c889c03bfc8354010cb5c6bf27441a',
    'dev_run': '329f42390b0eb62df5ab713d72dbe4c56b42c9d6170832e53ab7d1b462cdf921',
}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2), encoding='utf-8')
    os.replace(temporary, path)


def stop(child):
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
    render = ROOT/'runs/render'
    vocabulary = ROOT/'code/class_vocabulary.json'
    assets = ROOT/'assets/yoloe_40cd_b584_v1'
    runtime = ROOT/'runtime/yoloe_40cd_v1'
    dependency = ROOT/'dependencies/target_v1'
    paths = {'render.png': render/'render.png', 'render_arrays.npz': render/'render_arrays.npz',
             'class_vocabulary.json': vocabulary, 'yoloe-11s-seg.pt': assets/'yoloe-11s-seg.pt',
             'mobileclip_blt.pt': assets/'mobileclip_blt.pt', 'dev_run': DEV/'run.json'}
    for key, path in paths.items():
        if sha(path) != FIXED[key]:
            raise RuntimeError('Fixed input identity changed: '+key)
    runtime_identity = {str(path): sha(path) for path in
                        (runtime/'runtime_manifest.json', dependency/'dependency_manifest.json')}
    source_identity = {name: sha(ROOT/'code'/name) for name in
        ('run_semantic_probe.py', 'test_semantic_probe.py', 'prepare_yoloe_runtime.py', 'dispatch_semantic.py')}
    name = 'semantic_attempt'+str(attempt)
    out = ROOT/'runs'/name
    argv = [PYTHON, '-I', '-B', str(ROOT/'code/run_semantic_probe.py'),
            '--render-dir', str(render), '--dev-dir', str(DEV), '--vocabulary', str(vocabulary),
            '--runtime-dir', str(runtime), '--dependency-dir', str(dependency),
            '--weight', str(assets/'yoloe-11s-seg.pt'), '--text-weight', str(assets/'mobileclip_blt.pt'),
            '--out-dir', str(out), '--wall-seconds', '300']
    return dict(argv=argv, source_sha256=source_identity, runtime_sha256=runtime_identity,
                input_sha256=FIXED, gpu=7, cpu_threads=4, wall_seconds=300, outer_wall_seconds=330,
                config_dir=str(ROOT/'runs'/(name+'_yolo_config')), automatic_next_stage=False)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--status', action='store_true')
    parser.add_argument('--attempt', type=int, default=1)
    args = parser.parse_args()
    if args.attempt < 1:
        raise RuntimeError('Positive attempt required')
    jobs = ROOT/'jobs'
    jobs.mkdir(parents=True, exist_ok=True)
    name = 'semantic_attempt'+str(args.attempt)
    state, launch, log = jobs/(name+'.json'), jobs/(name+'.launch.json'), jobs/(name+'.log')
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
                env.update(CUDA_VISIBLE_DEVICES='7', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                           OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1',
                           PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION='python',
                           YOLO_OFFLINE='true', YOLO_AUTOINSTALL='false', YOLO_CONFIG_DIR=spec['config_dir'],
                           N6_YOLOE_PATH=str(ROOT/'assets/yoloe_40cd_b584_v1/yoloe-11s-seg.pt'),
                           N6_MOBILECLIP_PATH=str(ROOT/'assets/yoloe_40cd_b584_v1/mobileclip_blt.pt'),
                           N6_RUNTIME_MANIFEST_SHA256=spec['runtime_sha256'][str(ROOT/'runtime/yoloe_40cd_v1/runtime_manifest.json')],
                           N6_DEPENDENCY_MANIFEST_SHA256=spec['runtime_sha256'][str(ROOT/'dependencies/target_v1/dependency_manifest.json')],
                           HF_HUB_OFFLINE='1', HF_HUB_DISABLE_TELEMETRY='1', DO_NOT_TRACK='1')
                child = None
                try:
                    child = subprocess.Popen(spec['argv'], env=env, cwd=str(ROOT/'code'), start_new_session=True)
                    info['child_pid'] = child.pid
                    save(state, info)
                    try:
                        rc = child.wait(timeout=330)
                        status = 'completed' if rc == 0 else 'failed'
                    except subprocess.TimeoutExpired:
                        rc, status = 124, 'budget_exhausted'
                finally:
                    if child is not None:
                        stop(child)
        except Exception as error:
            rc, status = 1, 'failed'
            info['error'] = str(error)
        info.update(status=status, returncode=rc, finished_unix=time.time(), elapsed_seconds=time.time()-info['started_unix'])
        save(state, info)
        print(json.dumps(info), flush=True)
        return rc
    with (jobs/'dispatch.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if state.exists() or launch.exists():
            raise RuntimeError('Existing semantic attempt retained')
        spec = specification(args.attempt)
        with launch.open('x') as stream:
            json.dump(spec, stream, indent=2)
        with log.open('xb') as stream:
            child = subprocess.Popen([PYTHON, '-I', '-B', str(Path(__file__).resolve()),
                                      '--worker', '--attempt', str(args.attempt)],
                                     stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT,
                                     start_new_session=True)
        result = dict(pid=child.pid, submitted_unix=time.time(), log=str(log))
        save(jobs/(name+'.submitted.json'), result)
        print(json.dumps(result))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
