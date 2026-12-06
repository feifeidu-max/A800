"""Watch only one explicitly launched stage; no submission or restart actions."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import shlex
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage-dir', required=True)
    parser.add_argument('--worker', required=True)
    parser.add_argument('--python', default='/duqifei/duqifei/.conda/envs/pointcept/bin/python')
    parser.add_argument('--poll', type=int, default=60)
    parser.add_argument('--stall-minutes', type=int, default=60)
    args = parser.parse_args()
    remote = shlex.join([args.python, args.worker, '--stage-dir', args.stage_dir, '--probe'])
    command = ['ssh', '-o', 'ConnectTimeout=30', '-o', 'ServerAliveInterval=15',
               '-o', 'ServerAliveCountMax=2', 'a800', remote]
    previous = None
    unchanged_since = time.monotonic()
    dead_count = 0
    while True:
        try:
            result = subprocess.run(command, capture_output=True, text=True,
                                    encoding='utf-8', errors='replace', timeout=55)
            if result.returncode:
                print('[SUPV] SSH unavailable; retrying without changing remote tasks', flush=True)
                time.sleep(args.poll)
                continue
            data = json.loads(result.stdout.strip().splitlines()[-1])
        except (subprocess.TimeoutExpired, ValueError, IndexError):
            print('[SUPV] Probe unavailable; retrying', flush=True)
            time.sleep(args.poll)
            continue
        status = data['status']['status']
        progress = data.get('progress', '')
        print('[SUPV] alive=%d status=%s progress=%s' %
              (int(data['alive']), status, json.dumps(progress, ensure_ascii=False)), flush=True)
        if status == 'completed':
            print('SUPV-RESULT: COMPLETED returncode=0', flush=True)
            return 0
        if status == 'failed':
            print('SUPV-RESULT: FAILED ' + json.dumps(data['status'], ensure_ascii=False), flush=True)
            return 1
        if not data['alive']:
            dead_count += 1
            if dead_count >= 2:
                print('SUPV-RESULT: FAILED process ended without terminal status', flush=True)
                return 1
        else:
            dead_count = 0
        if progress != previous:
            previous = progress
            unchanged_since = time.monotonic()
        elif time.monotonic() - unchanged_since > args.stall_minutes * 60:
            print('SUPV-RESULT: STALLED no logged progress; remote task untouched', flush=True)
            return 2
        time.sleep(args.poll)


if __name__ == '__main__':
    sys.exit(main())
