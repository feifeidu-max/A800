#!/usr/bin/env python3
"""Dispatch one frozen N8 stage. No automatic follow-on jobs."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import time

BASE = Path('/duqifei/duqifei/fewshot/HOP3D')
ROOT = BASE / 'dual_teacher_v4/work2_attention_20261107'
CODE = ROOT / 'code_v1'
PYTHON = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
LOCK = BASE / 'dual_teacher_v4/work2_joint_20261106/runs/gpu7.lock'
HELPER = BASE / 'dual_teacher_v4/work2_native_semantics_20261107/code/dispatch_smoke.py'
HELPER_SHA = '9f56f87d45b2ce97331b7772e8c5f227ff9ca8c775b3d3c3ceca8c13997113ff'
CODE_FILES = ('adapter.py', 'neighbors.py', 'run_probe.py', 'dispatch.py',
              'test_adapter.py', 'test_neighbors.py', 'test_run_probe.py', 'test_dispatch.py', 'protocol.md')


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def name_for(stage, attempt):
    if stage not in ('smoke', 'dev') or type(attempt) is not int or attempt < 1:
        raise ValueError('Invalid N8 stage or attempt')
    return stage + '_attempt' + str(attempt)


def helper():
    if sha(HELPER) != HELPER_SHA:
        raise ValueError('Frozen process-cleanup helper changed')
    spec = importlib.util.spec_from_file_location('_n8_owned_cleanup', str(HELPER))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def audit_gate(smoke_attempt, audit_name):
    if (not audit_name or Path(audit_name).name != audit_name
            or '/' in audit_name or '\\' in audit_name or not audit_name.endswith('.json')):
        raise ValueError('A smoke audit basename is required')
    out = ROOT / 'runs' / name_for('smoke', smoke_attempt)
    summary_path = out / 'summary.json'
    summary = read(summary_path)
    if summary.get('status') != 'completed' or summary.get('smoke_passed') is not True:
        raise ValueError('A successful engineering smoke is required')
    audit_path = ROOT / 'audits' / audit_name
    audit = read(audit_path)
    verifier_path = ROOT / 'audit_code_v1/verify_probe.py'
    if (audit.get('passed') is not True or audit.get('out_dir') != str(out)
            or audit.get('summary_sha256') != sha(summary_path)
            or audit.get('verifier_sha256') != sha(verifier_path)):
        raise ValueError('The independent audit is not bound to this smoke and verifier')
    # Bind the seal actually verified by the auditor, rather than any passed JSON.
    seal_name = audit.get('seal_name')
    if seal_name not in ('prediction_seal.json', 'output_seal.json'):
        raise ValueError('The smoke auditor must identify its verified seal')
    seal_path = out / seal_name
    if audit.get('seal_sha256') != sha(seal_path):
        raise ValueError('The audited smoke seal changed')
    return {str(path): sha(path) for path in (summary_path, seal_path, audit_path)}


def specification(stage, attempt, smoke_attempt=0, audit_name=''):
    name = name_for(stage, attempt)
    source = {item: sha(CODE / item) for item in CODE_FILES}
    evidence = audit_gate(smoke_attempt, audit_name) if stage == 'dev' else {}
    wall = 300 if stage == 'smoke' else 1800
    argv = [PYTHON, '-I', '-B', str(CODE / 'run_probe.py'), '--stage', stage,
            '--out-dir', str(ROOT / 'runs' / name), '--adapter-path', str(CODE / 'adapter.py'),
            '--neighbors-path', str(CODE / 'neighbors.py')]
    return dict(argv=argv, stage=stage, attempt=attempt, smoke_attempt=smoke_attempt,
                audit_name=audit_name, source_sha256=source,
                helper_sha256=HELPER_SHA, smoke_evidence_sha256=evidence,
                gpu=7, cpu_threads=4, wall_seconds=wall, outer_wall_seconds=wall + 30,
                automatic_next_stage=False)


def main():
    import fcntl
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage', choices=('smoke', 'dev'), required=True)
    parser.add_argument('--attempt', type=int, default=1)
    parser.add_argument('--smoke-attempt', type=int, default=0)
    parser.add_argument('--audit-name', default='')
    parser.add_argument('--worker', action='store_true')
    parser.add_argument('--status', action='store_true')
    args = parser.parse_args()
    name = name_for(args.stage, args.attempt)
    jobs = ROOT / 'jobs'
    jobs.mkdir(parents=True, exist_ok=True)
    state = jobs / (name + '.json')
    launch = jobs / (name + '.launch.json')
    log = jobs / (name + '.log')
    if args.status:
        print(state.read_text() if state.exists() else '{"status":"not_started"}')
        return 0
    common = helper()
    if args.worker:
        info = dict(pid=os.getpid(), status='running', started_unix=time.time(),
                    log=str(log), gpu=7, stage=args.stage)
        common.save(state, info)
        try:
            with LOCK.open('a') as lock:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                spec = read(launch)
                if spec != specification(args.stage, args.attempt, args.smoke_attempt, args.audit_name):
                    raise ValueError('Frozen N8 launch inputs changed')
                env = os.environ.copy()
                env.update(CUDA_VISIBLE_DEVICES='7', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4',
                           OPENBLAS_NUM_THREADS='4', PYTHONUNBUFFERED='1', HF_HUB_OFFLINE='1',
                           HF_HUB_DISABLE_TELEMETRY='1', DO_NOT_TRACK='1',
                           N8_ADAPTER_SHA256=spec['source_sha256']['adapter.py'],
                           N8_NEIGHBORS_SHA256=spec['source_sha256']['neighbors.py'])
                child = None
                try:
                    child = subprocess.Popen(spec['argv'], env=env, cwd=str(CODE), start_new_session=True)
                    info['child_pid'] = child.pid
                    common.save(state, info)
                    try:
                        rc = child.wait(timeout=spec['outer_wall_seconds'])
                        status = 'completed' if rc == 0 else 'failed'
                    except subprocess.TimeoutExpired:
                        rc, status = 124, 'budget_exhausted'
                finally:
                    if child is not None:
                        common.stop_owned_child(child)
        except Exception as error:
            rc, status = 1, 'failed'
            info['error'] = str(error)
        info.update(status=status, returncode=rc, finished_unix=time.time(),
                    elapsed_seconds=time.time() - info['started_unix'])
        common.save(state, info)
        print(json.dumps(info), flush=True)
        return rc
    with (jobs / 'dispatch.lock').open('a') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        if state.exists() or launch.exists() or (ROOT / 'runs' / name).exists():
            raise ValueError('Existing N8 attempt retained')
        spec = specification(args.stage, args.attempt, args.smoke_attempt, args.audit_name)
        with launch.open('x') as stream:
            json.dump(spec, stream, indent=2)
        command = [PYTHON, '-I', '-B', str(CODE / 'dispatch.py'), '--worker',
                   '--stage', args.stage, '--attempt', str(args.attempt),
                   '--smoke-attempt', str(args.smoke_attempt), '--audit-name', args.audit_name]
        with log.open('xb') as stream:
            child = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream,
                                     stderr=subprocess.STDOUT, cwd=str(CODE), start_new_session=True)
        result = dict(pid=child.pid, submitted_unix=time.time(), log=str(log))
        common.save(jobs / (name + '.submitted.json'), result)
        print(json.dumps(result))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
