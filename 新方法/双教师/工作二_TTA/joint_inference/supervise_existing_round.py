#!/usr/bin/env python
"""One bounded round of silent read-only supervision; wrapper handles re-entry."""
import json
import subprocess
import sys
import time

PROBE = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_joint_20261106/code/supervise_existing_probe.py'
PY = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'


STAGE = sys.argv[1] if len(sys.argv) == 2 else ''
if STAGE and STAGE not in ('tests', 'smoke', 'dev', 'test', 'timing_smoke', 'timing'):
    raise ValueError('Unknown stage')


def probe():
    try:
        result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=20',
                                 '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3',
                                 'a800', PY + ' ' + PROBE + (' ' + STAGE if STAGE else '')],
                                capture_output=True, text=True, timeout=55)
        if result.returncode != 0:
            return None
        return json.loads(result.stdout.strip())
    except (subprocess.SubprocessError, json.JSONDecodeError, OSError):
        return None


def main():
    start = time.monotonic()
    while time.monotonic() - start < 3600:
        state = probe()
        if state is None:
            print('[SUPV] SSH unavailable; re-entry requested', flush=True)
            return 255
        print('[SUPV] track=joint_P0_P2 gpu=7 alive=%s err_tail=%s done=%s age=%ss prog=%s' % (
            state['alive'], state['err_tail'], state['done'], state['ckpt_age_s'], state['progress']), flush=True)
        if state['done'] == 1:
            print('SUPV-RESULT: ALL-DONE existing experiments and artifact audit reached terminal state', flush=True)
            return 0
        if state['err_tail']:
            print('SUPV-RESULT: EXPERIMENT-ABNORMAL ' + state['progress'], flush=True)
            return 1
        if state.get('stalled'):
            print('SUPV-RESULT: FROZEN progress unchanged for 45 minutes', flush=True)
            return 2
        if state['alive'] != 1:
            time.sleep(10)
            second = probe()
            if second is None:
                return 255
            if second['done'] == 1:
                return 0
            if second['alive'] != 1:
                print('SUPV-RESULT: EXPERIMENT-ABNORMAL driver exited without terminal result', flush=True)
                return 1
        time.sleep(60)
    print('[SUPV] Budget expired while healthy; re-entry requested', flush=True)
    return 42


if __name__ == '__main__':
    raise SystemExit(main())
