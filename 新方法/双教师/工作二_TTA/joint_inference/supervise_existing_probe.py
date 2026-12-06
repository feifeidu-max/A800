#!/usr/bin/env python
"""Read-only terminal-state probe for the already-running joint-inference pipeline.

Does not launch, resume, stop, or modify any experiment. It exposes the generic
blocking-supervise JSON contract and rejects stale/reused process IDs by command.
"""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_joint_20261106')
RUNS = ROOT / 'runs'


def load(path):
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding='utf-8'))


def process_alive(pid, marker):
    try:
        proc = Path('/proc') / str(int(pid))
        if proc.stat().st_uid != os.getuid():
            return False
        fields = (proc / 'cmdline').read_bytes().split(b'\0')
        if not any(marker.encode() == field for field in fields):
            return False
        stat = (proc / 'stat').read_text()
        return stat[stat.rfind(')') + 2:].split()[0] not in ('Z', 'X')
    except (ValueError, OSError):
        return False


def driver_pids():
    marker = str(ROOT / 'code' / 'run_pipeline.py')
    return [int(p.name) for p in Path('/proc').iterdir()
            if p.name.isdigit() and process_alive(p.name, marker)]


def main():
    if len(sys.argv) == 2:
        stage = sys.argv[1]
        if stage not in ('tests', 'smoke', 'dev', 'test', 'timing_smoke', 'timing'):
            raise ValueError('Unknown manually launched stage')
        job = load(RUNS / 'jobs' / (stage + '.json'))
        alive = process_alive(job.get('pid', 0), str(ROOT / 'code' / 'dispatch_stage.py'))
        progress_path = RUNS / stage / 'progress.json'
        progress = load(progress_path)
        status = job.get('status', 'missing')
        done = status == 'completed'
        if done and stage in ('smoke', 'dev', 'test', 'timing_smoke', 'timing'):
            done = load(RUNS / stage / 'run.json').get('status') == 'completed'
        if done and stage == 'dev':
            done = load(RUNS / 'frozen_settings.json').get('frozen_before_test') is True
        if done and stage == 'test':
            done = load(RUNS / 'gates.json').get('decision') in (
                'review_mechanism_required', 'stop_P3_numerical_gate_failed')
        activity = progress_path if progress_path.exists() else RUNS / 'jobs' / (stage + '.log')
        age = max(0, int(time.time() - activity.stat().st_mtime)) if activity.exists() else 0
        print(json.dumps(dict(pid=job.get('pid', 0), alive=int(alive), done=int(done),
            err_tail=int(status == 'failed' or (status == 'completed' and not done)),
            stalled=int(alive and not done and age >= 2700), ckpt_age_s=age,
            progress='%s:%s seed=%s scene=%s/%s' % (stage, status, progress.get('seed', '-'),
                progress.get('index', 0), progress.get('total', '?')),
            gpu_mem_mb=-1, loss=None, miou=None, hm=None, scope='manual stage only')))
        return
    pipeline = load(RUNS / 'pipeline.json')
    status = pipeline.get('status', 'missing')
    pids = driver_pids()
    stage = pipeline.get('stage', 'bank' if status == 'waiting_for_bank' else 'audit')
    job = load(RUNS / 'jobs' / (stage + '.json'))
    done = False
    err = int(status == 'failed' or job.get('status') == 'failed')
    progress = status + ':' + stage
    progress_path = RUNS / 'pipeline.json'
    if stage == 'bank':
        progress_path = RUNS / 'bank_k5r1' / 'build_state.json'
        bank = load(progress_path)
        progress += ' completed_scenes=%d' % len(bank.get('completed', {}))
    elif stage in ('smoke', 'dev', 'test'):
        progress_path = RUNS / stage / 'progress.json'
        current = load(progress_path)
        progress += ' seed=%s scene=%s/%s' % (
            current.get('seed', '-'), current.get('index', 0), current.get('total', '?'))
    elif stage == 'tests':
        progress_path = RUNS / 'jobs' / 'tests.log'
    if status == 'P2_ready_for_research_review':
        test = load(RUNS / 'test' / 'run.json')
        gates = load(RUNS / 'gates.json')
        evidence = load(RUNS / 'completion_evidence.json')
        done = (test.get('status') == 'completed' and
                evidence.get('artifact_audit_pass') is True and
                gates.get('decision') in ('review_mechanism_required', 'stop_P3_numerical_gate_failed'))
        err = int(not done)
        progress += ' decision=' + str(gates.get('decision', 'missing'))
    age = max(0, int(time.time() - progress_path.stat().st_mtime)) if progress_path.exists() else 0
    stall = bool(pids and not done and not err and age >= 45 * 60)
    try:
        memory = int(subprocess.check_output(['/usr/bin/nvidia-smi', '-i', '7',
            '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
            text=True, timeout=10).strip())
    except (OSError, ValueError, subprocess.SubprocessError):
        memory = -1
    print(json.dumps(dict(pid=','.join(map(str, pids)), alive=int(bool(pids)),
                          progress=progress, loss=None, done=int(done), err_tail=err,
                          stalled=int(stall), ckpt_age_s=age, gpu_mem_mb=memory,
                          miou=None, hm=None, pipeline_status=status,
                          stage_pid=job.get('pid'), stage_status=job.get('status'),
                          scope='already running pipeline only; no P3 or new dispatch')))


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        print(json.dumps(dict(alive=0, done=0, err_tail=1, stalled=0,
                              progress='probe_error:' + str(exc), ckpt_age_s=0,
                              gpu_mem_mb=-1, loss=None, miou=None, hm=None)))
