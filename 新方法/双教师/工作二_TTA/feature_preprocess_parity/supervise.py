#!/usr/bin/env python3
"""只读监督人工启动的 GPU7 定位进程。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_feature_preprocess_parity_20261108')
PHASES = {'load': '加载与身份核验', 'initializing': '初始化', 'verify': '核验', 'scene': '场景处理',
          'extract': '提取特征', 'fragment': '片段前向', 'forward': '片段前向', 'score': '固定评分',
          'mix': '概率融合', 'save': '保存证据', 'seal': '封存核验', 'completed': '完成'}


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


def name_of(probe, attempt):
    return 'probe{}_attempt{}'.format(probe, attempt)


def process_alive(pid):
    try:
        proc = Path('/proc') / str(int(pid))
        command = (proc / 'cmdline').read_bytes().split(b'\0')
        status = (proc / 'stat').read_text().rsplit(')', 1)[1].split()[0]
        return (proc.stat().st_uid == os.getuid() and status not in ('Z', 'X')
                and str(ROOT / 'code_dispatch_v1/dispatch.py').encode() in command)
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


def valid_completion(probe, job, summary, out):
    path = out / 'probe_seal.json'
    expected = summary.get('probe_seal_sha256')
    seal = read(path)
    try:
        return (job.get('status') == 'completed' and type(job.get('returncode')) is int and job['returncode'] == 0
                and job.get('probe') == probe and summary.get('status') == 'completed'
                and summary.get('completed') is True and summary.get('probe') == probe
                and isinstance(expected, str) and re.fullmatch(r'[0-9a-f]{64}', expected) is not None
                and not path.is_symlink() and sha(path) == expected == job.get('probe_seal_sha256')
                and type(seal.get('schema_version')) is int and seal['schema_version'] == 1
                and seal.get('status') == 'sealed' and seal.get('stage') == 'parity'
                and seal.get('probe') == probe and seal.get('query_labels_read') is False
                and type(seal.get('parity_passed')) is bool)
    except OSError:
        return False


def probe_state(probe, attempt):
    name = name_of(probe, attempt)
    job = read(ROOT / 'jobs' / (name + '.json'))
    submitted = read(ROOT / 'jobs' / (name + '.submitted.json'))
    out = ROOT / 'runs' / name
    summary, progress = read(out / 'summary.json'), read(out / 'progress.json')
    done = valid_completion(probe, job, summary, out)
    error = (job.get('status') in ('completed', 'failed', 'budget_exhausted') and not done
             or summary.get('status') in ('failed', 'timeout', 'budget_exhausted'))
    reason = summary.get('primary_error') or summary.get('error') or job.get('error')
    if error and not reason:
        reason = '作业结束但摘要或封存不一致'
    started = job.get('started_unix', submitted.get('submitted_unix'))
    elapsed = job.get('elapsed_seconds')
    if not isinstance(elapsed, (int, float)):
        elapsed = max(0., time.time() - started) if isinstance(started, (int, float)) else 0.
    return dict(probe=probe, attempt=attempt, done=done, error=error, submitted=bool(job or submitted),
                alive=process_alive(job.get('pid', submitted.get('pid'))), gpu=gpu_stats(),
                phase=progress.get('phase', 'load'), scene=progress.get('scene', 'scene0552_01'),
                fragment_index=progress.get('fragment_index'), fragment_total=progress.get('fragment_total'),
                elapsed=elapsed, reason=reason, parity_passed=read(out / 'probe_seal.json').get('parity_passed'))


def render(state):
    eta = '0秒' if state['done'] else '估算中'
    fi, ft = state['fragment_index'], state['fragment_total']
    if (not state['done'] and type(fi) is int and type(ft) is int and 0 < fi < ft
            and state['phase'] in ('fragment', 'forward')):
        eta = '最多约{:.0f}秒（外层时限）'.format(max(0., 630 - state['elapsed']))
    resource = 'GPU7利用率和显存未取得'
    if state['gpu'] is not None:
        util, used, total, free = state['gpu']
        resource = 'GPU7 {:.0f}% | 整卡显存{:.2f}/{:.2f}GiB（{:.1f}%），余{:.2f}GiB'.format(
            util, used / 1024, total / 1024, 100 * used / total, free / 1024)
    fragment = '片段估算中' if fi is None else '片段{}{}'.format(fi, '/' + str(ft) if ft is not None else '')
    reason = state['reason']
    if isinstance(reason, dict):
        reason = reason.get('message', reason.get('type', '未知'))
    label = ('定位结果已保存（参考一致：{}）'.format('是' if state['parity_passed'] else '否') if state['done']
             else '异常：' + str(reason)[:140] if state['error'] else '运行中')
    return '[{}] 探针{} | {} | 场景{} | {} | 已用{:.0f}秒 | 剩余{} | {} | {}'.format(
        time.strftime('%H:%M:%S'), state['probe'], PHASES.get(state['phase'], state['phase']),
        state['scene'], fragment, state['elapsed'], eta, resource, label)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('probe', 'watch'))
    parser.add_argument('--probe', type=int, choices=(1, 2), required=True)
    parser.add_argument('--attempt', type=int, required=True)
    args = parser.parse_args(argv)
    if args.attempt < 1:
        parser.error('attempt must be positive')
    if args.action == 'probe':
        print(json.dumps(probe_state(args.probe, args.attempt), ensure_ascii=False), flush=True)
        return 0
    while True:
        state = probe_state(args.probe, args.attempt)
        print(render(state), flush=True)
        if state['done'] or state['error']:
            return 0 if state['done'] else 1
        if not state['submitted'] or not state['alive']:
            print('[监督] 作业未提交或未运行，请人工检查', flush=True)
            return 1
        time.sleep(60)


if __name__ == '__main__':
    raise SystemExit(main())
