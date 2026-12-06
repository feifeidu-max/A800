#!/usr/bin/env python3
"""只读监督一个人工启动的注册验证阶段。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_feature_preprocess_registered_20261108')
GPU_BY_REGIS = {2: 1, 3: 7, 4: 1, 5: 7}
CPU_STAGES = ('select', 'evaluate')
PHASES = {'load': '加载与身份核验', 'initializing': '初始化', 'verify': '核验封存',
          'select': '支持选择', 'scene': '处理扫描', 'extract': '源模型前向与原点聚合',
          'forward': '源模型片段前向', 'score': '固定特征评分', 'mix': '概率融合',
          'save': '保存结果', 'evaluate': 'CPU评价', 'seal': '封存核验',
          'completed': '完成', 'finished': '完成'}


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
        return (proc.stat().st_uid == os.getuid() and life not in ('Z', 'X')
                and str(ROOT / 'code_dispatch_v1/dispatch.py').encode() in command)
    except (OSError, ValueError, TypeError, IndexError):
        return False


def gpu_stats(gpu):
    try:
        result = subprocess.run(['nvidia-smi', '-i', str(gpu),
            '--query-gpu=utilization.gpu,memory.used,memory.total,memory.free', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=10)
        values = [float(item.strip()) for item in result.stdout.strip().split(',')]
        if result.returncode == 0 and len(values) == 4 and values[2] > 0:
            return values
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return None


def render(state, previous):
    index, total = state.get('index'), state.get('total')
    if type(index) is not int or type(total) is not int or total <= 0 or not 0 <= index <= total:
        index = total = None
    if state['done'] and total is not None:
        index = total
    eta = '0秒' if state['done'] else '估算中'
    if (not state['done'] and previous and index is not None and total == previous.get('total')
            and type(previous.get('index')) is int and index > previous['index']
            and state['elapsed'] > previous.get('elapsed', state['elapsed'])):
        rate = (state['elapsed'] - previous['elapsed']) / (index - previous['index'])
        eta = '约{:.1f}分钟'.format(max(0., rate * (total - index)) / 60.)
    gpu = GPU_BY_REGIS[state['regis']]
    resource = 'CPU阶段不使用GPU' if state['stage'] in CPU_STAGES else 'GPU{}利用率/整卡显存未取得'.format(gpu)
    if state['stage'] not in CPU_STAGES and state.get('gpu') is not None:
        util, used, memory_total, free = state['gpu']
        resource = 'GPU{} {:.0f}% | 整卡显存{:.2f}/{:.2f}GiB（{:.1f}%），余{:.2f}GiB'.format(
            gpu, util, used / 1024, memory_total / 1024, 100 * used / memory_total, free / 1024)
    progress = '进度估算中' if index is None else '{}/{}（{:.1f}%）'.format(index, total, 100. * index / total)
    detail = ''.join(' | ' + str(value) for value in (state.get('scene'), state.get('branch')) if value)
    if state.get('fragment_index') is not None:
        detail += ' | 片段{}'.format(state['fragment_index'])
        if state.get('fragment_total') is not None:
            detail += '/{}'.format(state['fragment_total'])
    reason = state.get('reason')
    if isinstance(reason, dict):
        reason = reason.get('message', reason.get('type', '未知'))
    label = '完成' if state['done'] else '异常：' + str(reason)[:140] if state['error'] else '运行中'
    line = '[{}] 注册{} {} 种子{} {} {}{} | 已用{:.0f}秒 | 剩余{} | {} | {}'.format(
        time.strftime('%H:%M:%S'), state['regis'], state['stage'], state.get('seed', '-'),
        PHASES.get(state.get('phase'), state.get('phase', '未知')), progress, detail, state['elapsed'], eta,
        resource, label)
    snapshot = previous
    if index is not None and (not previous or previous.get('total') != total or previous.get('index') != index):
        snapshot = dict(index=index, total=total, elapsed=state['elapsed'])
    return line, snapshot


def name_of(regis, stage, seed, attempt):
    if stage in ('smoke', 'full'):
        return 'regis{}_{}_seed{}_attempt{}'.format(regis, stage, seed, attempt)
    return 'regis{}_{}_attempt{}'.format(regis, stage, attempt)


def valid_completion(regis, stage, seed, job, summary, out):
    filename = 'selection_seal.json' if stage == 'select' else 'evaluation_seal.json' if stage == 'evaluate' else 'prediction_seal.json'
    key = filename.replace('.json', '_sha256')
    path = out / filename
    expected = summary.get(key)
    seal = read(path)
    actual_stage = 'feature_preprocess_registered_rng2' if stage == 'evaluate' else stage
    try:
        return (job.get('status') == 'completed' and type(job.get('returncode')) is int and job['returncode'] == 0
                and job.get('regis') == regis and job.get('stage') == stage and job.get('seed') == seed
                and summary.get('status') == 'completed' and summary.get('completed') is True
                and summary.get('engineering_passed') is True and summary.get('automatic_next_stage') is False
                and summary.get('regis') == regis and summary.get('stage') == actual_stage
                and isinstance(expected, str) and re.fullmatch(r'[0-9a-f]{64}', expected) is not None
                and not path.is_symlink() and sha(path) == expected == job.get(key)
                and type(seal.get('schema_version')) is int and seal['schema_version'] == 1
                and seal.get('status') == 'sealed' and seal.get('regis') == regis and seal.get('stage') == actual_stage
                and (stage not in ('smoke', 'full') or seal.get('seed') == summary.get('seed') == seed))
    except OSError:
        return False


def probe(regis, stage, seed, attempt):
    name = name_of(regis, stage, seed, attempt)
    job = read(ROOT / 'jobs' / (name + '.json'))
    submitted = read(ROOT / 'jobs' / (name + '.submitted.json'))
    out = ROOT / 'runs' / name
    summary, progress = read(out / 'summary.json'), read(out / 'progress.json')
    done = valid_completion(regis, stage, seed, job, summary, out)
    error = ((job.get('status') in ('completed', 'failed', 'budget_exhausted') and not done)
             or summary.get('status') in ('failed', 'timeout', 'budget_exhausted'))
    reason = summary.get('primary_error') or summary.get('error') or job.get('error')
    if error and not reason:
        reason = '作业结束但摘要或封存不一致'
    started = job.get('started_unix', submitted.get('submitted_unix'))
    elapsed = job.get('elapsed_seconds')
    if not isinstance(elapsed, (int, float)):
        elapsed = max(0., time.time() - started) if isinstance(started, (int, float)) else 0.
    return dict(regis=regis, stage=stage, seed=seed, attempt=attempt, done=done, error=error,
                submitted=bool(job or submitted), alive=process_alive(job.get('pid', submitted.get('pid'))),
                gpu=None if stage in CPU_STAGES else gpu_stats(GPU_BY_REGIS[regis]), index=progress.get('index'),
                total=progress.get('total'), phase=progress.get('phase', 'load'), scene=progress.get('scene'),
                branch=progress.get('branch'), fragment_index=progress.get('fragment_index'),
                fragment_total=progress.get('fragment_total'), elapsed=elapsed, reason=reason)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('probe', 'watch'))
    parser.add_argument('--regis', type=int, choices=(2, 3, 4, 5), required=True)
    parser.add_argument('--stage', choices=('select', 'smoke', 'full', 'evaluate'), required=True)
    parser.add_argument('--seed', type=int, choices=(20261106, 20261107))
    parser.add_argument('--attempt', type=int, required=True)
    args = parser.parse_args(argv)
    if (args.attempt < 1 or (args.stage in ('select', 'evaluate') and args.seed is not None)
            or (args.stage in ('smoke', 'full') and args.seed is None)
            or (args.stage == 'smoke' and args.seed != 20261106)):
        parser.error('invalid stage, seed or attempt')
    if args.action == 'probe':
        print(json.dumps(probe(args.regis, args.stage, args.seed, args.attempt), ensure_ascii=False), flush=True)
        return 0
    previous = None
    while True:
        state = probe(args.regis, args.stage, args.seed, args.attempt)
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
