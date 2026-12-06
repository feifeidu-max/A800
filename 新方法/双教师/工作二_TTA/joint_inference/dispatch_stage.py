#!/usr/bin/env python
"""Launch one idempotent stage that survives an SSH disconnect, or inspect it."""
from __future__ import annotations
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_joint_20261106')


def save(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2), encoding='utf-8')
    os.replace(str(tmp), str(path))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage', choices=('tests', 'bank', 'smoke', 'dev', 'test', 'timing_smoke', 'timing'))
    ap.add_argument('--worker', action='store_true')
    ap.add_argument('--status', action='store_true')
    args = ap.parse_args()
    jobs = ROOT / 'runs' / 'jobs'
    jobs.mkdir(parents=True, exist_ok=True)
    statefile = jobs / (args.stage + '.json')
    logfile = jobs / (args.stage + '.log')
    if args.worker:
        info = dict(stage=args.stage, pid=os.getpid(), started_unix=time.time(), status='running', log=str(logfile))
        save(statefile, info)
        snapshot = jobs / (args.stage + '.launch.sh')
        if not snapshot.is_file():
            raise RuntimeError('Immutable stage launch snapshot is missing')
        rc = subprocess.run(['bash', '-s', '--', args.stage],
                            input=snapshot.read_bytes(), check=False).returncode
        info.update(returncode=rc, finished_unix=time.time(), status='completed' if rc == 0 else 'failed')
        save(statefile, info)
        return rc
    with (jobs / 'dispatch.lock').open('w') as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        info = json.loads(statefile.read_text(encoding='utf-8')) if statefile.exists() else None
        receiptfile = jobs / (args.stage + '.submitted.json')
        if info is None and receiptfile.exists() and not args.status:
            receipt = json.loads(receiptfile.read_text(encoding='utf-8'))
            proc = Path('/proc') / str(receipt['pid']) / 'cmdline'
            cmdline = proc.read_bytes() if proc.exists() else b''
            if b'dispatch_stage.py' in cmdline:
                print(json.dumps(receipt, indent=2))
                return 0
            raise RuntimeError('Submitted worker disappeared before status; inspect before retry')
        if args.status:
            print(json.dumps(info or dict(stage=args.stage, status='not_started'), indent=2))
            if logfile.exists():
                lines = logfile.read_text(encoding='utf-8', errors='replace').splitlines()
                for line in lines[-25:]:
                    print(line)
            return 0
        if info and info['status'] == 'completed':
            print(json.dumps(info, indent=2))
            return 0
        if info and info['status'] in ('running', 'submitted'):
            proc = Path('/proc') / str(info['pid']) / 'cmdline'
            cmdline = proc.read_bytes().replace(b'\x00', b' ') if proc.exists() else b''
            if b'dispatch_stage.py' in cmdline and b'--worker' in cmdline:
                print(json.dumps(info, indent=2))
                return 0
            raise RuntimeError('Previous worker vanished; inspect outputs before explicitly resuming')
        if info:
            raise RuntimeError('Previous stage failed; inspect and use a new verified run state before retry')
        launcher = (ROOT / 'code' / 'run_stage.sh').read_bytes()
        subprocess.run(['bash', '-n'], input=launcher, check=True)
        snapshot = jobs / (args.stage + '.launch.sh')
        with snapshot.open('xb') as stream:
            stream.write(launcher)
        with logfile.open('xb') as log:
            child = subprocess.Popen([sys.executable, str(Path(__file__).resolve()), args.stage, '--worker'],
                                     stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                     start_new_session=True, close_fds=True)
        # Worker owns its status. A minimal submitted receipt is separate to avoid races.
        receipt = dict(stage=args.stage, pid=child.pid, submitted_unix=time.time(), log=str(logfile))
        save(jobs / (args.stage + '.submitted.json'), receipt)
        print(json.dumps(receipt, indent=2))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
