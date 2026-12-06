#!/usr/bin/env python3
"""Read-only standard probe for one manually admitted E6 night step."""
import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import re
import subprocess
import time

STAGE = Path('/chencen005/users/duqifei/hcis_fedfold_full_20261130_run01.k27jyP')
HERE = Path(__file__).resolve().parent
PATTERNS = {'support': re.compile(r'SUPPORT (\d+)/(\d+)'),
            'dual': re.compile(r'support scenes (\d+)/(\d+)'),
            'query': re.compile(r'QUERY (\d+)/(\d+)'),
            'rooms': re.compile(r'ROOMS (\d+)/(\d+)')}
TZ = timezone(timedelta(hours=8))


def duration(seconds):
    if not isinstance(seconds, (int, float)):
        return '估算中'
    value = max(0, int(seconds))
    if value >= 3600:
        return '%d小时%02d分%02d秒' % (value // 3600, value % 3600 // 60, value % 60)
    return '%d分%02d秒' % (value // 60, value % 60)


def gpu_line(index, state):
    sample = state.get(str(index)) or {}
    util = sample.get('util')
    activity = 'GPU%d %s' % (index, ('%d%%' % util) if isinstance(util, int) else '未取得')
    used, total, free = [sample.get(key) for key in ('used', 'total', 'free')]
    if all(isinstance(value, int) for value in (used, total, free)) and total > 0:
        memory = '整卡显存 %.2f/%.2f GiB（%.1f%%），余 %.2f GiB' % (
            used / 1024, total / 1024, 100.0 * used / total, free / 1024)
    else:
        memory = '整卡显存 未取得'
    return activity + ' | ' + memory


def alive(pid):
    return pid is not None and Path('/proc/%d' % pid).is_dir()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=('gpu5', 'gpu6'), required=True)
    parser.add_argument('--bind-current', action='store_true')
    args = parser.parse_args()
    record = json.loads((HERE / 'spec.json').read_bytes())
    pidfile = HERE / 'driver.pid'
    if args.bind_current:
        pid = int(pidfile.read_text().strip())
        command = (Path('/proc') / str(pid) / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
        if not alive(pid) or Path('/proc/%d' % pid).stat().st_uid != os.getuid() or record['marker'] not in command:
            raise SystemExit('night step driver identity not verified')
        print(json.dumps({'probe': str(Path(__file__).resolve()), 'pid': pid, 'job': record['job']}))
        return
    job = STAGE / record['job']
    log = job / 'worker.log'
    text = ''
    if log.is_file():
        with log.open('rb') as stream:
            stream.seek(max(0, log.stat().st_size - 200000))
            text = stream.read().decode('utf-8', errors='replace')
    pattern = PATTERNS[record['progress']]
    found = None
    for line in text.splitlines():
        match = pattern.search(line)
        if match:
            found = match
    done, total = (int(found.group(1)), int(found.group(2))) if found else (0, record['scenes'])
    started = job / 'launch_identity.json'
    elapsed = time.time() - started.stat().st_mtime if started.is_file() else None
    eta = (total - done) * elapsed / done if done and elapsed else None
    artifact = job / 'result' / record['artifact']
    finished = job / 'finished.json'
    pid = int(pidfile.read_text().strip()) if pidfile.is_file() else None
    if finished.is_file():
        code = json.loads(finished.read_bytes()).get('exit_code')
        if code == 0 and artifact.is_file():
            state, phase, reason = 'done', '完成', ''
            done, eta = total, 0
        else:
            state, phase = 'failed', '异常'
            reason = '退出码 %s' % code if code != 0 else '缺少 %s' % record['artifact']
    elif not alive(pid):
        state, phase, reason = 'failed', '异常', '驱动已退出且无 finished.json'
    else:
        state, phase, reason = 'running', ('查询' if record['progress'] == 'query' else '支持'), ''
    state_gpu = {}
    try:
        cp = subprocess.run(['nvidia-smi', '-i', str(record['gpu']),
                             '--query-gpu=index,utilization.gpu,memory.used,memory.total,memory.free',
                             '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=15)
        if cp.returncode == 0:
            for line in cp.stdout.splitlines():
                parts = [x.strip() for x in line.split(',')]
                if len(parts) == 5:
                    state_gpu[parts[0]] = dict(util=int(parts[1]) if parts[1].isdigit() else None,
                                               used=int(parts[2]) if parts[2].isdigit() else None,
                                               total=int(parts[3]) if parts[3].isdigit() else None,
                                               free=int(parts[4]) if parts[4].isdigit() else None)
    except (OSError, subprocess.SubprocessError):
        pass
    stamp = datetime.now(TZ).strftime('%H:%M:%S')
    remaining = '剩余 0分00秒' if state == 'done' else ('该阶段剩余约 ' + duration(eta) if eta is not None else '该阶段剩余 估算中')
    line = '[%s] %s | %s·%s %d/%d场（%.1f%%） | 已用 %s | %s | %s | %s' % (
        stamp, record['label'], record['stage_label'], phase, done, total,
        100.0 * done / total if total else 0.0, duration(elapsed), remaining,
        gpu_line(int(record['gpu']), state_gpu),
        ('完成（预测封条已生成）' if record['progress'] == 'query' else '完成（支持封条已生成）') if state == 'done'
        else ('异常' if state == 'failed' else '运行中'))
    if reason:
        line += '：' + reason
    print(line, flush=True)
    print('KEY ' + json.dumps([record['job'], phase, done, total, int(log.stat().st_mtime) if log.is_file() else 0],
                              ensure_ascii=True), flush=True)
    if state == 'done':
        print('FINAL 0', flush=True)
    elif state == 'failed':
        print('FINAL 1', flush=True)


if __name__ == '__main__':
    main()
