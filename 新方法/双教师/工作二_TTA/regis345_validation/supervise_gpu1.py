#!/usr/bin/env python3
"""Read-only Chinese monitor for one registration 3/4/5 validation job."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT_POSIX = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_regis345_validation_20261108'
ROOT = Path(ROOT_POSIX)
STAGES = ('support-smoke', 'support-full', 'select', 'smoke', 'full', 'evaluate')
REGISTRATIONS, SEEDS = (3, 4, 5), (20261106, 20261107)
PHASES = {'load': '加载与身份核验', 'verify': '核对封存', 'support_plan': '构造授权支持计划',
          'support_scene': '提取支持扫描', 'support_scene_complete': '支持扫描完成', 'select': '支持留房选择',
          'scene': '读取查询扫描', 'fragment': '源模型片段前向', 'scene_predictions': '扫描预测封存',
          'seal': '封存核验', 'completed': '完成', 'finished': '完成', 'evaluate': '核验封存及CPU评价'}
BRANCHES = {'source': '双教师源', 'zero_update': '零强度控制', 'linear': '线性控制',
            'random_linear': '随机线性控制', 'random_relu': '校准随机ReLU'}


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
        for part in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def name_of(regis, stage, seed, attempt):
    if stage == 'evaluate':
        return 'regis{}_evaluate_attempt{}'.format(regis, attempt)
    return 'regis{}_{}_seed{}_attempt{}'.format(regis, stage.replace('-', '_'), seed, attempt)


def process_alive(pid):
    try:
        proc = Path('/proc') / str(int(pid))
        command = (proc / 'cmdline').read_bytes().split(b'\0')
        life = (proc / 'stat').read_text().rsplit(')', 1)[1].split()[0]
        return (proc.stat().st_uid == os.getuid() and life not in ('Z', 'X')
                and (ROOT_POSIX + '/code_dispatch_gpu1_v1/dispatch_gpu1.py').encode() in command)
    except (OSError, ValueError, TypeError, IndexError):
        return False


def gpu_stats():
    try:
        result = subprocess.run(['nvidia-smi', '-i', '1',
            '--query-gpu=utilization.gpu,memory.used,memory.total,memory.free', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=10)
        values = [float(item.strip()) for item in result.stdout.strip().split(',')]
        if result.returncode == 0 and len(values) == 4 and values[2] > 0:
            return values
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return None


def recent_support_progress(log):
    try:
        with log.open('rb') as stream:
            stream.seek(0, os.SEEK_END)
            stream.seek(max(0, stream.tell() - 65536))
            lines = stream.read().decode('utf-8', errors='replace').splitlines()
        for line in reversed(lines):
            match = re.search(r'\[REGIS(?:[3452])?-SUPPORT\] support_scene(?:_complete)?\s+(\d*)\s*/\s*(\d+)\s+(\S+)', line)
            if match:
                return int(match.group(1) or 0), int(match.group(2)), match.group(3)
    except (OSError, ValueError):
        pass
    return None, None, None


def valid_completion(regis, stage, job, summary, out):
    if not (job.get('status') == 'completed' and job.get('returncode') == 0
            and summary.get('status') == 'completed' and summary.get('completed') is True
            and summary.get('engineering_passed') is True):
        return False
    if stage != 'evaluate':
        return summary.get('regis') == regis
    seal_path = out / 'evaluation_seal.json'
    expected = summary.get('evaluation_seal_sha256')
    seal = read(seal_path)
    try:
        return (summary.get('regis') == regis and summary.get('stage') == 'regis{}_full_inference_rng2'.format(regis)
                and summary.get('evaluation_performed') is True and isinstance(expected, str)
                and re.fullmatch(r'[0-9a-f]{64}', expected) is not None and not seal_path.is_symlink()
                and sha(seal_path) == expected == job.get('evaluation_seal_sha256')
                and seal.get('schema_version') == 1 and seal.get('status') == 'sealed'
                and seal.get('stage') == summary['stage'] and seal.get('regis') == regis)
    except OSError:
        return False


def probe(regis, stage, seed, attempt):
    name = name_of(regis, stage, seed, attempt)
    job, submitted = read(ROOT / 'jobs' / (name + '.json')), read(ROOT / 'jobs' / (name + '.submitted.json'))
    out = ROOT / 'runs' / name
    summary, progress = read(out / 'summary.json'), read(out / 'progress.json')
    terminal = job.get('status') in ('completed', 'failed', 'budget_exhausted')
    done = valid_completion(regis, stage, job, summary, out)
    error = (terminal and not done) or summary.get('status') in ('failed', 'timeout', 'budget_exhausted')
    reason = summary.get('primary_error') or summary.get('error') or job.get('error')
    if error and not reason:
        reason = '作业结束但摘要或评价封存不一致'
    started = job.get('started_unix', submitted.get('submitted_unix'))
    elapsed = job.get('elapsed_seconds')
    if not isinstance(elapsed, (int, float)):
        elapsed = max(0., time.time() - started) if isinstance(started, (int, float)) else 0.
    index, total, scene = progress.get('index'), progress.get('total'), progress.get('scene')
    if stage.startswith('support-') and progress.get('regis') == regis and (index is None or total is None):
        last_index, last_total, last_scene = recent_support_progress(ROOT / 'jobs' / (name + '.log'))
        index = last_index if index is None else index
        total = last_total if total is None else total
        scene = last_scene if scene is None else scene
    if progress and progress.get('regis') != regis:
        index = total = scene = None
    fragment = progress.get('fragment_index')
    if fragment is None:
        fragment = progress.get('fragment')
    return dict(regis=regis, stage=stage, seed=seed, attempt=attempt, done=done, error=error,
                submitted=bool(job or submitted), alive=process_alive(job.get('pid', submitted.get('pid'))),
                gpu=None if stage == 'evaluate' else gpu_stats(), index=index, total=total,
                phase=progress.get('phase', 'evaluate' if stage == 'evaluate' else 'load'), scene=scene,
                branch=progress.get('branch'), fragment_index=fragment, fit_count=progress.get('fit_count'),
                elapsed=elapsed, reason=reason)


def fetch(regis, stage, seed, attempt):
    command = ('/usr/bin/python3.10 -I -B ' + ROOT_POSIX + '/supervision_gpu1_v1/supervise_gpu1.py probe --regis '
               + str(regis) + ' --stage ' + stage + ' --seed ' + str(seed) + ' --attempt ' + str(attempt))
    try:
        result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', 'a800', command],
                                capture_output=True, text=True, encoding='utf-8', timeout=45)
        state = json.loads(result.stdout) if result.returncode == 0 else None
        required = ('done', 'error', 'submitted', 'alive', 'gpu', 'index', 'total', 'phase', 'scene', 'branch',
                    'fragment_index', 'fit_count', 'elapsed', 'reason')
        if (isinstance(state, dict) and all(key in state for key in required) and state.get('regis') == regis
                and state.get('stage') == stage and state.get('seed') == seed and state.get('attempt') == attempt):
            return state
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return None


def render(state, previous):
    index, total = state['index'], state['total']
    if not isinstance(index, int) or not isinstance(total, int) or total <= 0 or not 0 <= index <= total:
        index = total = None
    if state['done'] and total is not None:
        index = total
    eta = '0秒' if state['done'] else '估算中'
    if (not state['done'] and previous and index is not None and total == previous.get('total')
            and isinstance(previous.get('index'), int) and index > previous['index']
            and state['elapsed'] > previous.get('elapsed', state['elapsed'])):
        rate = (state['elapsed'] - previous['elapsed']) / (index - previous['index'])
        eta = '约{:.1f}分钟'.format(max(0., rate * (total - index)) / 60.)
    resource = 'CPU评价不使用GPU' if state['stage'] == 'evaluate' else 'GPU1利用率/整卡显存未取得'
    if state['stage'] != 'evaluate' and state['gpu'] is not None:
        util, used, memory_total, free = state['gpu']
        resource = 'GPU1 {:.0f}% | 整卡显存{:.2f}/{:.2f}GiB（{:.1f}%），余{:.2f}GiB'.format(
            util, used / 1024, memory_total / 1024, 100 * used / memory_total, free / 1024)
    progress = '进度估算中' if index is None else '{}/{}（{:.1f}%）'.format(index, total, 100. * index / total)
    detail = ''
    if state['scene']:
        detail += ' | ' + str(state['scene'])
    if state['branch']:
        detail += ' | ' + BRANCHES.get(state['branch'], str(state['branch']))
    if state['fragment_index'] is not None:
        detail += ' | 当前片段{}'.format(state['fragment_index'])
    if state['fit_count'] is not None:
        detail += ' | 已求解{}'.format(state['fit_count'])
    reason = state['reason']
    if isinstance(reason, dict):
        reason = reason.get('message', reason.get('type', '未知'))
    label = '完成' if state['done'] else '异常：' + str(reason)[:140] if state['error'] else '运行中'
    line = '[{}] regis{} {} 种子{} {} {}{} | 已用{:.0f}秒 | 当前阶段剩余{} | {} | {}'.format(
        time.strftime('%H:%M:%S'), state['regis'], state['stage'], state['seed'],
        PHASES.get(state['phase'], state['phase']), progress, detail, state['elapsed'], eta, resource, label)
    snapshot = previous
    if index is not None:
        snapshot = dict(index=index, total=total, elapsed=state['elapsed'])
        if previous and previous.get('total') == total and previous.get('index') == index:
            snapshot = previous
    return line, snapshot


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('probe', 'watch'))
    parser.add_argument('--regis', type=int, choices=REGISTRATIONS, required=True)
    parser.add_argument('--stage', choices=STAGES, required=True)
    parser.add_argument('--seed', type=int, choices=SEEDS, default=SEEDS[0])
    parser.add_argument('--attempt', type=int, required=True)
    args = parser.parse_args(argv)
    if args.attempt < 1 or (args.stage != 'full' and args.seed != SEEDS[0]):
        parser.error('invalid attempt or seed for phase')
    if args.action == 'probe':
        print(json.dumps(probe(args.regis, args.stage, args.seed, args.attempt), ensure_ascii=False), flush=True)
        return 0
    previous = None
    while True:
        state = fetch(args.regis, args.stage, args.seed, args.attempt)
        if state is None:
            print('[监督] SSH暂不可用，60秒后重试', flush=True)
            time.sleep(60)
            continue
        line, previous = render(state, previous)
        print(line, flush=True)
        if state['done'] or state['error']:
            rc = 0 if state['done'] else 1
            print('[SUPV] FINAL rc=' + str(rc), flush=True)
            return rc
        if not state['submitted']:
            print('[SUPV] FINAL 作业尚未提交', flush=True)
            return 1
        if not state['alive']:
            time.sleep(10)
            again = fetch(args.regis, args.stage, args.seed, args.attempt)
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
