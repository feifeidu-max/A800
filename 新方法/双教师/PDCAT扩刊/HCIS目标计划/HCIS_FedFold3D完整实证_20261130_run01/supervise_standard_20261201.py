#!/usr/bin/env python3
"""Print one concise Chinese status line per track; never launch experiment work."""
import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

TZ = timezone(timedelta(hours=8))


def duration(seconds):
    if not isinstance(seconds, (int, float)):
        return '估算中'
    value = max(0, int(seconds))
    if value >= 3600:
        return '%d小时%02d分%02d秒' % (value // 3600, value % 3600 // 60, value % 60)
    return '%d分%02d秒' % (value // 60, value % 60)


def percentage(done, total):
    return '%.1f%%' % (100.0 * done / total) if total else '估算中'


def resources(index, data):
    sample = data.get(str(index)) or {}
    util = sample.get('util')
    activity = 'GPU%d %s' % (index, ('%d%%' % util) if isinstance(util, int) else '未取得')
    used, total, free = [sample.get(key) for key in ('used', 'total', 'free')]
    if all(isinstance(value, (int, float)) for value in (used, total, free)) and total > 0:
        memory = '整卡显存 %.2f/%.2f GiB（%.1f%%），余 %.2f GiB' % (
            used / 1024, total / 1024, 100.0 * used / total, free / 1024)
    else:
        memory = '整卡显存 未取得'
    return activity + ' | ' + memory


def format_track(track, stamp, gpu):
    stage = track['stage']
    queue = '注册 %d/%d（%s）' % (track['complete'], track['total'], percentage(track['complete'], track['total']))
    progress = '%s·%s %d/%d场（%s）' % (
        stage['label'], stage['phase'], stage['done'], stage['total'], percentage(stage['done'], stage['total']))
    state = track['state']
    if state == 'done':
        status = '完成（预测与评分通过）'
        remaining = '剩余 0分00秒'
    elif state == 'waiting':
        status = '等待'
        remaining = '剩余 估算中（前置任务未结束）'
    elif state in ('failed', 'incomplete'):
        status = '异常' if state == 'failed' else '未完成'
        remaining = '剩余 估算中'
    else:
        status = '运行中'
        remaining = '该阶段剩余约 ' + duration(stage['eta']) if stage['eta'] is not None else '该阶段剩余 估算中'
    result = '[%s] %s | %s；%s | 已用 %s | %s | %s | %s' % (
        stamp, track['label'], queue, progress, duration(stage['elapsed']), remaining,
        resources(track['gpu'], gpu), status)
    if track.get('reason'):
        result += '：' + track['reason']
    return result


def validate(snapshot, group):
    if snapshot.get('schema') != 'hcis_readonly_supervision_standard_v1':
        raise ValueError('监督快照格式错误')
    wanted = {'gpu5'} if group == 'gpu5' else {'aligned', 'hop3d'}
    tracks = snapshot.get('tracks', [])
    if {row.get('id') for row in tracks} != wanted or len(tracks) != len(wanted):
        raise ValueError('监督轨道缺失或重复')
    for row in tracks:
        if row['state'] not in ('done', 'running', 'waiting', 'failed', 'incomplete'):
            raise ValueError('监督状态未知')
        if row['state'] == 'done' and row['complete'] != row['total']:
            raise ValueError('完成状态未覆盖全部注册')
    return tracks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', required=True)
    parser.add_argument('--group', choices=('gpu5', 'gpu6'), required=True)
    parser.add_argument('--evidence', required=True, type=Path)
    parser.add_argument('--poll', type=float, default=60)
    parser.add_argument('--max-runtime', type=float, default=3600)
    parser.add_argument('--stall-seconds', type=float, default=5400)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    if not args.probe.startswith('/chencen005/users/duqifei/') or any(c not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_./-' for c in args.probe):
        raise SystemExit('监督探针路径无效')
    args.evidence.mkdir(parents=True, exist_ok=True)
    evidence_path = args.evidence / (args.group + '.jsonl')
    began = time.monotonic()
    state_path = args.evidence / (args.group + '_progress.json')
    try:
        saved = json.loads(state_path.read_bytes())
        progress, last_sample = saved['progress'], saved['last_sample']
    except (OSError, KeyError, ValueError):
        progress, last_sample = {}, None
    dead = {}
    env = dict(os.environ, MSYS_NO_PATHCONV='1')
    while True:
        started = time.monotonic()
        command = ['ssh', '-o', 'ConnectTimeout=20', '-o', 'ServerAliveInterval=15',
                   '-o', 'ServerAliveCountMax=2', 'a800',
                   '/usr/bin/python3 -I -B %s --group %s' % (args.probe, args.group)]
        try:
            cp = subprocess.run(command, capture_output=True, timeout=55, env=env)
        except (OSError, subprocess.TimeoutExpired):
            print('[%s] 监督连接中断，自动重连；远端实验继续运行' % datetime.now(TZ).strftime('%H:%M:%S'), flush=True)
            return 255
        if cp.returncode == 255:
            print('[%s] 监督连接中断，自动重连；远端实验继续运行' % datetime.now(TZ).strftime('%H:%M:%S'), flush=True)
            return 255
        try:
            if cp.returncode != 0:
                raise ValueError('只读探针退出码 %d' % cp.returncode)
            snapshot = json.loads(cp.stdout.decode('utf-8'))
            tracks = validate(snapshot, args.group)
        except (KeyError, TypeError, ValueError) as exc:
            with (args.evidence / (args.group + '_probe_error.log')).open('ab') as log:
                log.write(cp.stdout + b'\n' + cp.stderr + b'\n')
            print('[%s] 监督探针异常：%s；详细输出已保存在监督日志' % (
                datetime.now(TZ).strftime('%H:%M:%S'), exc), flush=True)
            return 1
        with evidence_path.open('a', encoding='utf-8') as log:
            log.write(json.dumps(snapshot, ensure_ascii=False, allow_nan=False) + '\n')
        stamp = datetime.fromtimestamp(snapshot['time'], TZ).strftime('%H:%M:%S')
        for track in tracks:
            print(format_track(track, stamp, snapshot['gpu']), flush=True)
        failed = [track for track in tracks if track['state'] in ('failed', 'incomplete')]
        for track in failed:
            if track['id'] not in dead:
                dead[track['id']] = time.monotonic()
        if failed:
            if args.once or any(time.monotonic() - dead[row['id']] >= 10 for row in failed):
                print('[%s] 监督终态：存在异常／未完成轨道（退出码1）' % stamp, flush=True)
                return 1
            time.sleep(10)
            continue
        dead.clear()
        if all(track['state'] == 'done' for track in tracks):
            print('[%s] 监督终态：所监督轨道全部通过（退出码0）' % stamp, flush=True)
            return 0
        current = time.time()
        for track in tracks:
            key = track['id']
            token = json.dumps(track['token'], sort_keys=True)
            old = progress.get(key)
            if old is None or old[0] != token or track['state'] in ('waiting', 'done') or (last_sample is not None and current - last_sample > 180):
                progress[key] = (token, current)
            elif current - old[1] >= args.stall_seconds:
                print('[%s] %s 连续90分钟无实质进展（退出码2）' % (stamp, track['label']), flush=True)
                return 2
        last_sample = current
        pending_state = state_path.with_suffix('.pending')
        pending_state.write_text(json.dumps({'progress': progress, 'last_sample': last_sample}), encoding='utf-8')
        pending_state.replace(state_path)
        if args.once:
            return 42
        if time.monotonic() - began >= args.max_runtime:
            return 42
        time.sleep(max(1, args.poll - (time.monotonic() - started)))


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    raise SystemExit(main())
