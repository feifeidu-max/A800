"""Compact read-only supervisor: progress, ETA and GPU7 memory; never dispatch."""
from __future__ import annotations
import argparse
from datetime import datetime
import json
import math
import shlex
import shutil
import subprocess
import sys
import time


def duration(seconds):
    if seconds is None or not math.isfinite(float(seconds)):
        return '估算中'
    seconds = max(0, int(round(seconds)))
    hours, rest = divmod(seconds, 3600)
    minutes, seconds = divmod(rest, 60)
    if hours:
        return '%d小时%02d分' % (hours, minutes)
    return '%d分%02d秒' % (minutes, seconds)


def format_status(data):
    progress = data['progress']
    done, total = progress.get('done'), progress.get('total')
    parts = ['[%s] %s' % (datetime.fromtimestamp(data['sampled_unix']).strftime('%H:%M:%S'), progress['label'])]
    if done is not None and total:
        parts[-1] += ' %d/%d%s（%.1f%%）' % (done, total, progress.get('unit', ''), 100.*done/total)
    fragment = progress.get('fragment')
    if fragment:
        parts.append('当前片段 %d/%d' % (fragment['done'], fragment['total']))
    if progress.get('detail'):
        parts.append(progress['detail'])
    parts.append('已用 ' + duration(data['elapsed_seconds']))
    terminal = {'completed': '已完成', 'failed': '异常退出'}
    if data['status'] in terminal:
        parts.append(terminal[data['status']])
    else:
        eta = progress.get('eta_seconds')
        parts.append('剩余约 ' + duration(eta) if eta is not None else '剩余时间估算中')
        if not data['alive']:
            parts.append('进程已退出，确认中')
    gpu = data.get('gpu', {})
    if gpu.get('unavailable') or 'used_mib' not in gpu:
        parts.extend(['GPU7 利用率未取得', '显存未取得'])
    else:
        parts.append('GPU7 %.0f%%' % gpu['utilization_percent'])
        parts.append('显存 %.2f/%.2f GiB（%.1f%%），余 %.2f GiB' %
                     (gpu['used_mib']/1024, gpu['total_mib']/1024,
                      100.*gpu['used_mib']/gpu['total_mib'], gpu['free_mib']/1024))
    return ' | '.join(parts)


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='replace')
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage-dir', required=True)
    parser.add_argument('--probe-script', required=True)
    parser.add_argument('--python', default='/duqifei/duqifei/.conda/envs/pointcept/bin/python')
    parser.add_argument('--poll', type=int, default=60)
    parser.add_argument('--stall-minutes', type=int, default=60)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    if not all(value.startswith('/duqifei/') for value in (args.python, args.probe_script, args.stage_dir)):
        raise ValueError('Remote paths converted by MSYS; launch with MSYS_NO_PATHCONV=1')
    remote = shlex.join([args.python, '-I', args.probe_script, '--stage-dir', args.stage_dir])
    ssh_args = ['ssh', '-o', 'ConnectTimeout=30', '-o', 'ServerAliveInterval=15',
                '-o', 'ServerAliveCountMax=2', 'a800', remote]
    command = [shutil.which('bash'), '-lc', shlex.join(ssh_args)]
    previous = None
    unchanged_since = time.monotonic()
    dead_count = 0
    print('监督已接入既有任务，每%d秒更新；剩余时间为当前阶段估算，显存为GPU7整卡实时值。' % args.poll, flush=True)
    while True:
        try:
            result = subprocess.run(command, capture_output=True, text=True,
                                    encoding='utf-8', errors='replace', timeout=55)
            if result.returncode:
                print('[监督] 远端探针暂不可用（rc=%s），稍后重试。' % result.returncode, flush=True)
                if args.once:
                    print(result.stderr[-600:].strip(), flush=True)
                    return 1
                time.sleep(args.poll)
                continue
            data = json.loads(result.stdout.strip().splitlines()[-1])
        except (subprocess.TimeoutExpired, ValueError, IndexError):
            print('[监督] 连接暂不可用，稍后重试。', flush=True)
            if args.once:
                return 1
            time.sleep(args.poll)
            continue
        print(format_status(data), flush=True)
        if data['status'] == 'completed':
            print('[监督终态] 本阶段完成（rc=%s）。' % data.get('returncode'), flush=True)
            return 0
        if data['status'] == 'failed':
            print('[监督终态] 运行失败（rc=%s）：%s' %
                  (data.get('returncode'), data.get('error') or '详见该阶段远端日志'), flush=True)
            return 1
        if not data['alive']:
            dead_count += 1
            if dead_count >= 2:
                print('[监督终态] 进程结束但未写入完成标记。', flush=True)
                return 1
        else:
            dead_count = 0
        p = data['progress']
        progress = (p.get('done'), p.get('fragment'), p.get('detail'))
        if progress != previous or (data.get('log_age_seconds') is not None and data['log_age_seconds'] < args.poll):
            previous = progress
            unchanged_since = time.monotonic()
        elif time.monotonic() - unchanged_since > args.stall_minutes * 60:
            print('[监督终态] 日志长时间无进展；远端任务保持原状。', flush=True)
            return 2
        if args.once:
            return 0
        time.sleep(args.poll)


if __name__ == '__main__':
    sys.exit(main())
