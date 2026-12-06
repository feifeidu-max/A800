#!/usr/bin/env python3
"""Read-only supervisor probe v2: GPU5 retry chain and GPU6 E6-query/HOP3D chain."""
import hashlib
import json
import os
import re
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

P = Path('/chencen005/users/duqifei/hcis_fedfold_full_20261130_run01.k27jyP')
ROOMS = re.compile(r'ROOMS (\d+)/(\d+).*wall=([0-9.]+)s')
QUERY = re.compile(r'QUERY (\d+)/(\d+)')
RETRY_PID = 3967909
GPU6_PID = None  # filled from pidfile written at launch


def now():
    return datetime.now(timezone(timedelta(hours=8)))


def text(path):
    try:
        return Path(path).read_text(encoding='utf-8', errors='replace')
    except OSError:
        return ''


def alive(pid):
    return pid is not None and os.path.isdir('/proc/%d' % pid)


def last_match(pattern, blob):
    found = None
    for line in blob.splitlines():
        m = pattern.search(line)
        if m:
            found = m
    return found


def rooms(log):
    m = last_match(ROOMS, text(log))
    if not m:
        return None
    done, total, wall = int(m.group(1)), int(m.group(2)), float(m.group(3))
    rate = wall / done if done else None
    return done, total, wall, (total - done) * rate if rate else None


def hm(seconds):
    if seconds is None:
        return '估算中'
    seconds = int(seconds)
    if seconds >= 3600:
        return '%d小时%02d分' % (seconds // 3600, seconds % 3600 // 60)
    return '%d分%02d秒' % (seconds // 60, seconds % 60)


def pct(done, total):
    return '%.1f%%' % (100.0 * done / total) if total else '-'


def gpus():
    try:
        out = subprocess.run(['nvidia-smi', '-i', '5,6', '--query-gpu=index,utilization.gpu,memory.used,'
                              'memory.total,memory.free', '--format=csv,noheader,nounits'],
                             check=True, capture_output=True, text=True, timeout=15).stdout
    except Exception:
        return {}
    stats = {}
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(',')]
        if len(parts) == 5:
            stats[parts[0]] = dict(util=int(parts[1]), used=int(parts[2]), total=int(parts[3]), free=int(parts[4]))
    return stats


def gline(stats, index):
    s = stats.get(str(index))
    if not s:
        return 'GPU%s 未取得 | 显存 未取得' % index
    return 'GPU%s %d%% | 显存 %.1f/%.1f GiB（%.1f%%），余 %.1f GiB' % (
        index, s['util'], s['used'] / 1024.0, s['total'] / 1024.0,
        100.0 * s['used'] / s['total'] if s['total'] else 0.0, s['free'] / 1024.0)


def main():
    stamp = now().strftime('%H:%M:%S')
    stats = gpus()
    lines, keys, failed = [], [], []
    pid6 = None
    try:
        pid6 = int(text(P / 'gpu6_e6_driver.pid').strip())
    except ValueError:
        pass

    done_b = (P / 'gpu5_retry_tail/completed.json').is_file()
    if done_b:
        lines.append('[%s] GPU5-retry | 已完成 | %s' % (stamp, gline(stats, 5)))
        keys.append('B:done')
    else:
        stage, prog = None, None
        for name in ('full_dualteacher_sc200_k5_r3_retry', 'full_dualteacher_sc200_k5_r5_retry', 'r1_accel_gpu5'):
            if (P / name).is_dir():
                stage, prog = name, rooms(P / name / 'worker.log')
        if prog:
            lines.append('[%s] GPU5-retry | %s %d/%d 场（%s） | 已用 %s | 剩余约 %s | %s' % (
                stamp, stage.replace('full_dualteacher_sc200_k5_', ''), prog[0], prog[1], pct(prog[0], prog[1]),
                hm(prog[2]), hm(prog[3]), gline(stats, 5)))
            keys.append('B:%s:%d' % (stage, prog[0]))
        else:
            lines.append('[%s] GPU5-retry | 等待或启动中 | %s' % (stamp, gline(stats, 5)))
            keys.append('B:wait')
    if not alive(RETRY_PID) and not done_b:
        failed.append('GPU5 retry driver exited without completed.json')

    done_c = (P / 'gpu6_e6_query_hop3d_tail/completed.json').is_file()
    if done_c:
        lines.append('[%s] GPU6-tail | 已完成 | %s' % (stamp, gline(stats, 6)))
        keys.append('C:done')
    else:
        detail, key = '启动中', 'C:start'
        qlog = P / 'phase1_scpp_query_five_gpu6/worker.log'
        if (P / 'gpu6_e6_query_hop3d_tail/hop3d.json').is_file():
            detail, key = 'HOP3D 队列启动中', 'C:hop0'
            for r in range(1, 6):
                for ds in ('sc200', 'scpp'):
                    job = 'full_hop3d_%s_k5_r%d' % (ds, r)
                    prog = rooms(P / job / 'worker.log')
                    if prog:
                        detail = 'HOP3D %s %d/%d 场（%s）' % (job.replace('full_hop3d_', ''),
                                                              prog[0], prog[1], pct(prog[0], prog[1]))
                        key = 'C:%s:%d' % (job, prog[0])
        elif qlog.is_file():
            m = last_match(QUERY, text(qlog))
            if m:
                detail, key = 'Phase1 五头查询 %s/%s 场' % (m.group(1), m.group(2)), 'C:q%s' % m.group(1)
            else:
                detail, key = 'Phase1 五头查询启动中', 'C:q0'
        elif (P / 'gpu6_e6_query_hop3d_tail/pairing.json').is_file():
            detail, key = '三源配对完成，待查询', 'C:pair'
        elif (P / 'gpu6_e6_query_hop3d_tail/pairing.log').is_file():
            detail, key = '三源严格配对中', 'C:pairing'
        lines.append('[%s] GPU6-tail | %s | %s' % (stamp, detail, gline(stats, 6)))
        keys.append(key)
    if pid6 is not None and not alive(pid6) and not done_c:
        failed.append('GPU6 tail driver exited without completed.json')

    for line in lines:
        print(line)
    print('PROGRESS_KEY ' + hashlib.md5('|'.join(keys).encode('ascii')).hexdigest())
    print('ALL_DONE ' + ('true' if all(k.endswith('done') for k in keys) else 'false'))
    for item in failed:
        print('FAILED ' + item)


if __name__ == '__main__':
    main()
