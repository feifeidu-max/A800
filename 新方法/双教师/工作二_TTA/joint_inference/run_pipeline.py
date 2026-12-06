#!/usr/bin/env python
"""Complete P0/P1/P2 once, stopping on any implementation failure or gate outcome.

This driver does not run P3 without reviewing the complete P2 evidence.
"""
from __future__ import annotations
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_joint_20261106')


def write_status(status, **extra):
    value = dict(status=status, time=time.time(), **extra)
    tmp = ROOT / 'runs' / 'pipeline.json.tmp'
    tmp.write_text(json.dumps(value, indent=2), encoding='utf-8')
    os.replace(str(tmp), str(ROOT / 'runs' / 'pipeline.json'))
    print(json.dumps(value), flush=True)


def wait(stage, deadline):
    path = ROOT / 'runs' / 'jobs' / (stage + '.json')
    while True:
        if time.time() >= deadline:
            raise RuntimeError('P0-P2 24 hour wall budget reached; no further work will launch')
        if path.exists():
            state = json.loads(path.read_text())
            if state['status'] == 'completed':
                return state
            if state['status'] == 'failed':
                raise RuntimeError('Stage %s failed, inspect %s' % (stage, state['log']))
        time.sleep(15)


def run(stage, deadline):
    write_status('stage', stage=stage)
    subprocess.check_call([sys.executable, str(ROOT / 'code' / 'dispatch_stage.py'), stage])
    return wait(stage, deadline)


def main():
    with (ROOT / 'runs' / 'pipeline.lock').open('w') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        bankfile = ROOT / 'runs' / 'jobs' / 'bank.json'
        if not bankfile.exists():
            raise RuntimeError('Start and inspect the support bank explicitly first')
        bank = json.loads(bankfile.read_text())
        deadline = bank['started_unix'] + 24 * 3600
        write_status('waiting_for_bank', deadline=deadline)
        wait('bank', deadline)
        run('tests', deadline)
        run('smoke', deadline)
        run('dev', deadline)
        run('test', deadline)
        write_status('auditing_artifacts')
        subprocess.check_call([sys.executable, str(ROOT / 'code' / 'audit_results.py'),
                               '--runs-root', str(ROOT / 'runs')])
        gate = json.loads((ROOT / 'runs' / 'gates.json').read_text())
        evidence = json.loads((ROOT / 'runs' / 'completion_evidence.json').read_text())
        if not evidence['artifact_audit_pass']:
            raise RuntimeError('Artifact audit failed: ' + str(evidence['uncovered_or_failed']))
        write_status('P2_ready_for_research_review', gate=gate['decision'],
                     automatic_P3=False, numerical_pass=gate['numerical_pass'])


if __name__ == '__main__':
    try:
        main()
    except Exception as exc:
        write_status('failed', error=str(exc))
        raise
