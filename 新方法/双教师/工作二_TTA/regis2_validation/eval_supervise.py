#!/usr/bin/env python3
"""Read-only local watcher and remote probe for one CPU evaluation attempt."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT_POSIX = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_regis2_validation_20261108'
ROOT = Path(ROOT_POSIX)
STAGE = 'regis2_full_inference_rng2'


def read(path):
    try:
        with path.open(encoding='utf-8') as stream:
            value = json.load(stream)
        return value if isinstance(value, dict) else {}
    except (OSError, ValueError):
        return {}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def process_alive(pid):
    try:
        proc = Path('/proc') / str(int(pid))
        command = (proc / 'cmdline').read_bytes().split(b'\0')
        life = (proc / 'stat').read_text().rsplit(')', 1)[1].split()[0]
        script = (ROOT_POSIX + '/code_eval_dispatch_v1/eval_dispatch.py').encode()
        return proc.stat().st_uid == os.getuid() and life not in ('Z', 'X') and script in command
    except (OSError, ValueError, TypeError, IndexError):
        return False


def probe(attempt):
    name = 'evaluate_attempt{}'.format(attempt)
    job = read(ROOT / 'jobs' / (name + '.json'))
    submitted = read(ROOT / 'jobs' / (name + '.submitted.json'))
    out = ROOT / 'runs' / name
    summary = read(out / 'summary.json')
    seal_path = out / 'evaluation_seal.json'
    expected = summary.get('evaluation_seal_sha256')
    seal = read(seal_path)
    sealed = False
    try:
        sealed = (isinstance(expected, str) and re.fullmatch(r'[0-9a-f]{64}', expected) is not None
                  and not seal_path.is_symlink() and sha(seal_path) == expected
                  and seal.get('schema_version') == 1 and seal.get('status') == 'sealed'
                  and seal.get('stage') == STAGE and job.get('evaluation_seal_sha256') == expected)
    except OSError:
        pass
    terminal = job.get('status') in ('completed', 'failed', 'budget_exhausted')
    done = (job.get('status') == 'completed' and job.get('returncode') == 0
            and summary.get('status') == 'completed' and summary.get('completed') is True
            and summary.get('engineering_passed') is True and summary.get('evaluation_performed') is True
            and summary.get('stage') == STAGE and sealed)
    error = ((terminal and not done) or summary.get('status') in ('failed', 'timeout', 'budget_exhausted'))
    reason = summary.get('error') or job.get('error')
    if error and not reason:
        reason = '任务结束但评价摘要或封存回指未通过'
    started = job.get('started_unix', submitted.get('submitted_unix'))
    elapsed = job.get('elapsed_seconds')
    if not isinstance(elapsed, (int, float)):
        elapsed = max(0., time.time() - started) if isinstance(started, (int, float)) else 0.
    return dict(stage='evaluate', attempt=attempt, done=done, error=error, submitted=bool(job or submitted),
                alive=process_alive(job.get('pid', submitted.get('pid'))), elapsed=elapsed,
                phase='完成' if done else '核验封存及CPU评价', reason=reason,
                evaluation_seal_sha256=expected if sealed else None)


def fetch(attempt):
    command = ('/usr/bin/python3.10 -I -B ' + ROOT_POSIX + '/supervision_eval_v1/eval_supervise.py probe --attempt '
               + str(attempt))
    try:
        response = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', 'a800', command],
                                  capture_output=True, text=True, encoding='utf-8', timeout=45)
        state = json.loads(response.stdout) if response.returncode == 0 else None
        keys = ('done', 'error', 'submitted', 'alive', 'elapsed', 'phase', 'reason')
        if (isinstance(state, dict) and state.get('stage') == 'evaluate' and state.get('attempt') == attempt
                and all(key in state for key in keys)):
            return state
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return None


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('probe', 'watch'))
    parser.add_argument('--attempt', type=int, required=True)
    args = parser.parse_args(argv)
    if args.attempt < 1:
        parser.error('positive attempt required')
    if args.action == 'probe':
        print(json.dumps(probe(args.attempt), ensure_ascii=False), flush=True)
        return 0
    while True:
        state = fetch(args.attempt)
        if state is None:
            print('[监督] SSH暂不可用，60秒后重试', flush=True)
            time.sleep(60)
            continue
        reason = state['reason']
        if isinstance(reason, dict):
            reason = reason.get('message', reason.get('type', '未知'))
        label = '完成' if state['done'] else '异常：' + str(reason)[:140] if state['error'] else '运行中'
        eta = '0秒' if state['done'] else '估算中'
        print('[{}] CPU评价 attempt{} | {} | 已用{:.0f}秒 | 剩余{} | CPU评价不使用GPU | {}'.format(
            time.strftime('%H:%M:%S'), args.attempt, state['phase'], state['elapsed'], eta, label), flush=True)
        if state['done'] or state['error']:
            rc = 0 if state['done'] else 1
            print('[SUPV] FINAL rc=' + str(rc), flush=True)
            return rc
        if not state['submitted']:
            print('[SUPV] FINAL 作业尚未提交', flush=True)
            return 1
        if not state['alive']:
            time.sleep(10)
            again = fetch(args.attempt)
            if again is None:
                print('[监督] SSH暂不可用，60秒后重试', flush=True)
                time.sleep(60)
                continue
            if again['done']:
                print('[SUPV] FINAL rc=0', flush=True)
                return 0
            if again['error'] or not again['alive']:
                print('[SUPV] FINAL 作业未运行或异常', flush=True)
                return 1
        time.sleep(60)


if __name__ == '__main__':
    raise SystemExit(main())
