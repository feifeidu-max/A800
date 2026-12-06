#!/usr/bin/env python3
"""Read-only Chinese monitor for a support-HM selection stage."""
import importlib.util
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

ROOT_POSIX = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_support_hm_selection_20261109'
ROOT = Path(ROOT_POSIX)
STAGES = ('select', 'smoke', 'dev12', 'dev24', 'evaluate12', 'evaluate24')
GPU_STAGES = ('smoke', 'dev12', 'dev24')
PHASES = {'load': '加载与身份核验', 'initializing': '初始化', 'verify': '核验封存',
          'select': '支持候选选择', 'preprocess': '固定特征预处理', 'oof': '留房间OOF拟合',
          'fold': '留房间OOF拟合', 'calibrate': 'OOF温度校准', 'temperature': 'OOF温度校准',
          'scene': '缓存扫描预测', 'score': '预处理特征评分', 'mix': '概率融合',
          'evaluate': 'CPU评价', 'seal': '封存核验', 'completed': '完成', 'finished': '完成'}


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


def name_of(stage, attempt):
    return '{}_attempt{}'.format(stage, attempt)


def process_alive(pid):
    try:
        proc = Path('/proc') / str(int(pid))
        command = (proc / 'cmdline').read_bytes().split(b'\0')
        life = (proc / 'stat').read_text().rsplit(')', 1)[1].split()[0]
        return (proc.stat().st_uid == os.getuid() and life not in ('Z', 'X')
                and (ROOT_POSIX + '/code_dispatch_v1/dispatch.py').encode() in command)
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


def cpu_stats():
    try:
        load = os.getloadavg()[0]
        values = {}
        for line in Path('/proc/meminfo').read_text().splitlines():
            key, _, value = line.partition(':')
            if key in ('MemTotal', 'MemAvailable'):
                values[key] = int(value.split()[0])
        return dict(load1=load, memory_total_kib=values['MemTotal'],
                    memory_available_kib=values['MemAvailable'])
    except (OSError, ValueError, KeyError, IndexError, AttributeError):
        return None


def valid_completion(stage, job, summary, out):
    try:
        if (job.get('status') != 'completed' or type(job.get('returncode')) is not int
                or job['returncode'] != 0 or job.get('stage') != stage
                or job.get('attempt') != int(out.name.rsplit('attempt', 1)[1])):
            return False
        launch_path = ROOT / 'jobs' / (out.name + '.launch.json')
        if launch_path.is_symlink() or (out / 'summary.json').is_symlink():
            return False
        spec = read(launch_path).get('spec')
        if not isinstance(spec, dict) or spec.get('stage') != stage or spec.get('attempt') != job['attempt']:
            return False
        dispatcher = ROOT / 'code_dispatch_v1/dispatch.py'
        manifest_path = Path(spec['manifest_path'])
        if (manifest_path != ROOT / 'plans_v1/code_manifest_v1.json'
                or dispatcher.is_symlink() or manifest_path.is_symlink()
                or sha(manifest_path) != spec['manifest_sha256']):
            return False
        manifest = read(manifest_path)
        if sha(dispatcher) != manifest.get('dispatcher_sha256'):
            return False
        module_spec = importlib.util.spec_from_file_location('_support_hm_dispatch_monitor', str(dispatcher))
        module = importlib.util.module_from_spec(module_spec)
        module_spec.loader.exec_module(module)
        if sha(dispatcher) != manifest.get('dispatcher_sha256'):
            return False
        key, expected = module.completed_stage(spec)
        return expected == job.get(key) == summary.get(key)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, ImportError):
        return False


def probe(stage, attempt):
    name = name_of(stage, attempt)
    job = read(ROOT / 'jobs' / (name + '.json'))
    submitted = read(ROOT / 'jobs' / (name + '.submitted.json'))
    out = ROOT / 'runs' / name
    summary, progress = read(out / 'summary.json'), read(out / 'progress.json')
    terminal = job.get('status') in ('completed', 'failed', 'budget_exhausted')
    done = valid_completion(stage, job, summary, out)
    error = (terminal and not done) or summary.get('status') in ('failed', 'timeout', 'budget_exhausted')
    reason = summary.get('primary_error') or summary.get('error') or job.get('error')
    if error and not reason:
        reason = '作业结束但摘要或封存不一致'
    started = job.get('started_unix', submitted.get('submitted_unix'))
    elapsed = job.get('elapsed_seconds')
    if not isinstance(elapsed, (int, float)):
        elapsed = max(0., time.time() - started) if isinstance(started, (int, float)) else 0.
    return dict(stage=stage, attempt=attempt, done=done, error=error, submitted=bool(job or submitted),
                alive=process_alive(job.get('pid', submitted.get('pid'))),
                gpu=gpu_stats() if stage in GPU_STAGES else None, cpu=cpu_stats(), index=progress.get('index'),
                total=progress.get('total'), phase=progress.get('phase', 'load'), scene=progress.get('scene'),
                branch=progress.get('branch'), fit_count=progress.get('fit_count'),
                fold=progress.get('fold'), fold_total=progress.get('fold_total'), elapsed=elapsed, reason=reason)


def fetch(stage, attempt):
    command = ('/usr/bin/python3.10 -I -B ' + ROOT_POSIX + '/supervision_v1/supervise.py probe --stage '
               + stage + ' --attempt ' + str(attempt))
    try:
        result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', 'a800', command],
                                capture_output=True, text=True, encoding='utf-8', timeout=45)
        state = json.loads(result.stdout) if result.returncode == 0 else None
        required = ('done', 'error', 'submitted', 'alive', 'gpu', 'cpu', 'index', 'total', 'phase', 'scene', 'branch',
                    'fit_count', 'elapsed', 'reason')
        if (isinstance(state, dict) and all(key in state for key in required)
                and state.get('stage') == stage and state.get('attempt') == attempt):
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
    if (not state['done'] and previous and state['phase'] == previous.get('phase')
            and index is not None and total == previous.get('total')
            and isinstance(previous.get('index'), int) and index > previous['index']
            and state['elapsed'] > previous.get('elapsed', state['elapsed'])):
        rate = (state['elapsed'] - previous['elapsed']) / (index - previous['index'])
        eta = '约{:.1f}分钟'.format(max(0., rate * (total - index)) / 60.)
    resource = 'CPU阶段不使用GPU' if state['stage'] not in GPU_STAGES else 'GPU1利用率/整卡显存未取得'
    if state['stage'] in GPU_STAGES and state['gpu'] is not None:
        util, used, memory_total, free = state['gpu']
        resource = 'GPU1 {:.0f}% | 整卡显存{:.2f}/{:.2f}GiB（{:.1f}%），余{:.2f}GiB'.format(
            util, used / 1024, memory_total / 1024, 100 * used / memory_total, free / 1024)
    cpu = state.get('cpu')
    if isinstance(cpu, dict):
        resource += ' | 整机1分钟负载{:.2f} 内存可用{:.1f}/{:.1f}GiB'.format(
            cpu['load1'], cpu['memory_available_kib'] / 1048576., cpu['memory_total_kib'] / 1048576.)
    else:
        resource += ' | CPU/内存未取得'
    progress = '进度估算中' if index is None else '{}/{}（{:.1f}%）'.format(index, total, 100. * index / total)
    detail = ''.join(' | ' + str(value) for value in (state['scene'], state['branch']) if value)
    if state.get('fold') is not None:
        detail += ' | 折{}'.format(state['fold'])
        if state.get('fold_total') is not None:
            detail += '/{}'.format(state['fold_total'])
    if state.get('fit_count') is not None:
        detail += ' | 拟合{}'.format(state['fit_count'])
    reason = state['reason']
    if isinstance(reason, dict):
        reason = reason.get('message', reason.get('type', '未知'))
    label = '完成' if state['done'] else '异常：' + str(reason)[:140] if state['error'] else '运行中'
    line = '[{}] {} {} {}{} | 已用{:.0f}秒 | 当前阶段剩余{} | {} | {}'.format(
        time.strftime('%H:%M:%S'), state['stage'], PHASES.get(state['phase'], state['phase']),
        progress, detail, state['elapsed'], eta, resource, label)
    snapshot = previous
    if index is not None:
        snapshot = dict(index=index, total=total, elapsed=state['elapsed'], phase=state['phase'])
        if (previous and previous.get('phase') == state['phase']
                and previous.get('total') == total and previous.get('index') == index):
            snapshot = previous
    return line, snapshot


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('probe', 'watch'))
    parser.add_argument('--stage', choices=STAGES, required=True)
    parser.add_argument('--attempt', type=int, required=True)
    args = parser.parse_args(argv)
    if args.attempt < 1:
        parser.error('positive attempt required')
    if args.action == 'probe':
        print(json.dumps(probe(args.stage, args.attempt), ensure_ascii=False), flush=True)
        return 0
    previous = None
    while True:
        state = fetch(args.stage, args.attempt)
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
            again = fetch(args.stage, args.attempt)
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
