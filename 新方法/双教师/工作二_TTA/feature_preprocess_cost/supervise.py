#!/usr/bin/env python3
"""只读监督一个人工启动的 GPU7 费用阶段，不启动后续任务。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT_POSIX = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_feature_preprocess_cost_20261108'
ROOT = Path(ROOT_POSIX)
ARMS = ('source_with_features', 'raw', 'cl2')
PHASES = {'load': '加载与身份核验', 'initializing': '初始化', 'verify': '核验', 'scene': '场景处理',
          'extract': '提取特征', 'fragment': '片段前向', 'forward': '片段前向', 'score': '固定评分',
          'mix': '概率融合', 'save': '保存预测', 'seal': '封存核验', 'completed': '完成'}


def read(path):
    try:
        with path.open(encoding='utf-8') as stream:
            obj = json.load(stream)
        return obj if isinstance(obj, dict) else {}
    except (OSError, ValueError):
        return {}


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def name_of(round_index, arm, attempt):
    return 'cost_round{}_{}_attempt{}'.format(round_index, arm, attempt)


def process_alive(pid):
    try:
        proc = Path('/proc') / str(int(pid))
        command = (proc / 'cmdline').read_bytes().split(b'\0')
        status = (proc / 'stat').read_text().rsplit(')', 1)[1].split()[0]
        return (proc.stat().st_uid == os.getuid() and status not in ('Z', 'X')
                and (ROOT_POSIX + '/code_dispatch_v1/dispatch.py').encode() in command)
    except (OSError, ValueError, TypeError, IndexError):
        return False


def gpu_stats():
    try:
        result = subprocess.run(['nvidia-smi', '-i', '7', '--query-gpu=utilization.gpu,memory.used,memory.total,memory.free',
                                 '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10)
        values = [float(item.strip()) for item in result.stdout.strip().split(',')]
        if result.returncode == 0 and len(values) == 4 and values[2] > 0:
            return values
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return None


def valid_completion(arm, round_index, job, summary, out):
    path = out / 'cost_seal.json'
    expected = summary.get('cost_seal_sha256')
    seal = read(path)
    try:
        return (job.get('status') == 'completed' and type(job.get('returncode')) is int and job['returncode'] == 0
                and summary.get('status') == 'completed' and summary.get('completed') is True
                and summary.get('engineering_passed') is True and summary.get('arm') == arm
                and summary.get('round') == round_index and isinstance(expected, str)
                and re.fullmatch(r'[0-9a-f]{64}', expected) is not None and not path.is_symlink()
                and sha(path) == expected == job.get('cost_seal_sha256') and seal.get('schema_version') == 1
                and seal.get('status') == 'sealed' and seal.get('arm') == arm and seal.get('round') == round_index)
    except OSError:
        return False


def probe(arm, round_index, attempt):
    name = name_of(round_index, arm, attempt)
    job = read(ROOT / 'jobs' / (name + '.json'))
    submitted = read(ROOT / 'jobs' / (name + '.submitted.json'))
    out = ROOT / 'runs' / name
    summary, progress = read(out / 'summary.json'), read(out / 'progress.json')
    done = valid_completion(arm, round_index, job, summary, out)
    error = (job.get('status') in ('completed', 'failed', 'budget_exhausted') and not done
             or summary.get('status') in ('failed', 'timeout', 'budget_exhausted'))
    reason = summary.get('primary_error') or summary.get('error') or job.get('error')
    if error and not reason:
        reason = '作业结束但摘要或封存不一致'
    started = job.get('started_unix', submitted.get('submitted_unix'))
    elapsed = job.get('elapsed_seconds')
    if not isinstance(elapsed, (int, float)):
        elapsed = max(0., time.time() - started) if isinstance(started, (int, float)) else 0.
    return dict(arm=arm, round=round_index, attempt=attempt, done=done, error=error,
                submitted=bool(job or submitted), alive=process_alive(job.get('pid', submitted.get('pid'))),
                gpu=gpu_stats(), index=progress.get('index'), total=progress.get('total'),
                phase=progress.get('phase', 'load'), scene=progress.get('scene'),
                fragment_index=progress.get('fragment_index'), fragment_total=progress.get('fragment_total'),
                elapsed=elapsed, reason=reason)


def fetch(arm, round_index, attempt):
    command = ('/usr/bin/python3.10 -I -B ' + ROOT_POSIX + '/supervision_v1/supervise.py probe --arm '
               + arm + ' --round ' + str(round_index) + ' --attempt ' + str(attempt))
    try:
        result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', 'a800', command],
                                capture_output=True, text=True, encoding='utf-8', timeout=45)
        state = json.loads(result.stdout) if result.returncode == 0 else None
        required = ('done', 'error', 'submitted', 'alive', 'gpu', 'index', 'total', 'phase', 'scene',
                    'fragment_index', 'fragment_total', 'elapsed', 'reason')
        if (isinstance(state, dict) and all(key in state for key in required) and state.get('arm') == arm
                and state.get('round') == round_index and state.get('attempt') == attempt):
            return state
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return None


def render(state, previous):
    index, total = state['index'], state['total']
    if not isinstance(index, int) or total != 3 or not 0 <= index <= 3:
        index = None
    if state['done']:
        index = 3
    eta = '0秒' if state['done'] else '估算中'
    if (not state['done'] and previous and index is not None and index > previous['index']
            and state['elapsed'] > previous['elapsed']):
        eta = '约{:.1f}分钟'.format((state['elapsed'] - previous['elapsed']) * (3 - index)
                                 / (index - previous['index']) / 60.)
    resource = 'GPU7利用率和显存未取得'
    if state['gpu'] is not None:
        util, used, memory_total, free = state['gpu']
        resource = 'GPU7 {:.0f}% | 显存{:.2f}/{:.2f}GiB，余{:.2f}GiB'.format(
            util, used / 1024, memory_total / 1024, free / 1024)
    progress = '场景进度估算中' if index is None else '场景{}/3'.format(index)
    fragment = '' if state['fragment_index'] is None else ' | 片段{}{}'.format(
        state['fragment_index'], '/' + str(state['fragment_total']) if state['fragment_total'] is not None else '')
    reason = state['reason']
    if isinstance(reason, dict):
        reason = reason.get('message', reason.get('type', '未知'))
    label = '完成' if state['done'] else '异常：' + str(reason)[:140] if state['error'] else '运行中'
    line = '[{}] 第{}轮 {} | {} | {} {}{} | 已用{:.0f}秒 | 剩余{} | {} | {}'.format(
        time.strftime('%H:%M:%S'), state['round'], state['arm'], PHASES.get(state['phase'], state['phase']),
        progress, state['scene'] or '', fragment, state['elapsed'], eta, resource, label)
    snapshot = previous
    if index is not None and (not previous or index != previous['index']):
        snapshot = dict(index=index, elapsed=state['elapsed'])
    return line, snapshot


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('probe', 'watch'))
    parser.add_argument('--arm', choices=ARMS, required=True)
    parser.add_argument('--round', type=int, choices=(1, 2), required=True)
    parser.add_argument('--attempt', type=int, required=True)
    args = parser.parse_args(argv)
    if args.attempt < 1:
        parser.error('attempt must be positive')
    if args.action == 'probe':
        print(json.dumps(probe(args.arm, args.round, args.attempt), ensure_ascii=False), flush=True)
        return 0
    previous = None
    while True:
        state = fetch(args.arm, args.round, args.attempt)
        if state is None:
            print('[监督] 无法读取指定任务，60秒后重试', flush=True)
            time.sleep(60)
            continue
        line, previous = render(state, previous)
        print(line, flush=True)
        if state['done'] or state['error']:
            return 0 if state['done'] else 1
        if not state['submitted'] or not state['alive']:
            print('[监督] 作业未提交或未运行，请人工检查', flush=True)
            return 1
        time.sleep(60)


if __name__ == '__main__':
    raise SystemExit(main())
