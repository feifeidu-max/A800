"""Submit exactly one bounded stage, preserving failed attempts and GPU locks."""
import argparse
import fcntl
import importlib.util
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common

PYTHON = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
LOCKS = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_joint_20261106/runs')
BUDGET = {'smoke': 1800, 'support': 10800, 'select': 600, 'query': 14400, 'evaluate': 1800}


def job_name(args):
    common.need(args.attempt > 0 and args.seed in common.SEEDS, 'attempt/seed')
    return '%s_%s_s%d_a%d' % (args.key, args.stage, args.seed, args.attempt)


def environment(args):
    env = os.environ.copy()
    env.update(CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(args.gpu) if args.gpu is not None else '',
               OMP_NUM_THREADS='4', MKL_NUM_THREADS='4', OPENBLAS_NUM_THREADS='4', NUMEXPR_NUM_THREADS='4',
               PYTHONUNBUFFERED='1', PYTHONDONTWRITEBYTECODE='1')
    return env


def argv_for(args, out):
    target = 'evaluate.py' if args.stage == 'evaluate' else 'run.py'
    argv = [PYTHON, '-I', '-B', str(HERE / target), '--manifest', args.manifest,
            '--manifest-sha256', args.manifest_sha256, '--key', args.key, '--out-dir', str(out)]
    if args.stage != 'evaluate':
        argv += ['--stage', args.stage, '--seed', str(args.seed), '--gpu', str(args.gpu) if args.gpu else 'none']
        if args.input_dir:
            argv += ['--input-dir', args.input_dir, '--input-seal-sha256', args.input_seal_sha256]
    else:
        for name in ('prediction_dir_a', 'prediction_seal_a', 'prediction_dir_b', 'prediction_seal_b'):
            argv += ['--' + name.replace('_', '-'), getattr(args, name)]
    return argv


def owned_stop(child):
    if child is None or child.poll() is not None:
        return
    try:
        os.killpg(child.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        child.wait(timeout=15)
    except subprocess.TimeoutExpired:
        os.killpg(child.pid, signal.SIGKILL)
        child.wait()


def run_worker(args, job, out):
    started = time.time()
    state_path = job / 'state.json'
    info = dict(status='running', driver_pid=os.getpid(), key=args.key, stage=args.stage,
                gpu=args.gpu, started_unix=started, out=str(out), automatic_next_stage=False)
    common.write_json(state_path, info, replace=True)
    child, lock = None, None
    try:
        if args.gpu is not None:
            lock = (LOCKS / ('gpu%d.lock' % args.gpu)).open('a')
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch = common.read_json(job / 'launch.json')
        common.need(launch['argv'] == argv_for(args, out), 'frozen child argv differs')
        common.bind(args.manifest, args.manifest_sha256)
        child = subprocess.Popen(launch['argv'], env=environment(args), stdin=subprocess.DEVNULL,
                                 stdout=sys.stdout, stderr=sys.stderr, cwd=str(common.REPO), start_new_session=True)
        info['child_pid'] = child.pid
        common.write_json(state_path, info, replace=True)
        try:
            rc = child.wait(timeout=BUDGET[args.stage])
        except subprocess.TimeoutExpired:
            rc = 124
            info['error'] = 'stage wall budget exhausted'
        if rc == 0:
            seal_path = out / 'seal.json'
            common.verify_seal(out, common.sha(seal_path))
            info['seal_sha256'] = common.sha(seal_path)
        info.update(status='complete' if rc == 0 else 'failed', returncode=rc)
    except BaseException as error:
        rc = 1
        info.update(status='failed', returncode=rc, error=repr(error))
    finally:
        owned_stop(child)
        if lock is not None:
            lock.close()
        info.update(finished_unix=time.time(), elapsed_seconds=time.time() - started)
        common.write_json(state_path, info, replace=True)
    print(json.dumps(info, ensure_ascii=False), flush=True)
    return rc


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--manifest', required=True)
    parser.add_argument('--manifest-sha256', required=True)
    parser.add_argument('--key', required=True)
    parser.add_argument('--stage', choices=tuple(BUDGET), required=True)
    parser.add_argument('--gpu', type=int, choices=(1, 7))
    parser.add_argument('--seed', type=int, choices=common.SEEDS, default=common.SEEDS[0])
    parser.add_argument('--attempt', type=int, default=1)
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--input-dir')
    parser.add_argument('--input-seal-sha256')
    for name in ('prediction-dir-a', 'prediction-seal-a', 'prediction-dir-b', 'prediction-seal-b'):
        parser.add_argument('--' + name)
    args = parser.parse_args()
    common.need((args.stage in ('select', 'evaluate')) == (args.gpu is None), 'stage GPU mismatch')
    common.need(args.stage == 'query' or args.seed == common.SEEDS[0], 'stage RNG mismatch')
    common.bind(args.manifest, args.manifest_sha256)
    manifest = common.read_json(args.manifest)
    common.need(manifest['code']['scannetpp_raw/dispatch.py'] == common.sha(__file__), 'dispatcher SHA mismatch')
    jobs = common.ROOT / 'jobs'
    jobs.mkdir(exist_ok=True)
    name = job_name(args)
    job, out = jobs / name, common.ROOT / 'runs' / name
    if args.worker:
        return run_worker(args, job, out)
    common.need(not out.exists(), 'existing output retained')
    job.mkdir(exist_ok=False)
    launch = dict(argv=argv_for(args, out), manifest_sha256=args.manifest_sha256,
                  gpu=args.gpu, stage=args.stage, budget_seconds=BUDGET[args.stage], automatic_next_stage=False)
    common.write_json(job / 'launch.json', launch)
    worker_argv = [PYTHON, '-I', '-B', str(Path(__file__).resolve())] + sys.argv[1:] + ['--worker']
    with (job / 'driver.log').open('xb') as stream:
        driver = subprocess.Popen(worker_argv, env=environment(args), stdin=subprocess.DEVNULL,
                                  stdout=stream, stderr=subprocess.STDOUT, cwd=str(common.REPO), start_new_session=True)
    common.write_json(job / 'submitted.json', dict(pid=driver.pid, submitted_unix=time.time()))
    print(json.dumps(dict(job=str(job), out=str(out), driver_pid=driver.pid, stage=args.stage,
                         gpu=args.gpu, automatic_next_stage=False)))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
