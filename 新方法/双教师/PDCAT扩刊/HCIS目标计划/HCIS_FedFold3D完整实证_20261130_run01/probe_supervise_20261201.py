#!/usr/bin/env python3
"""Read-only supervisor probe for the two GPU queues on a800 (UTC+8 status lines)."""
import hashlib
import json
import os
import re
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

P = Path('/chencen005/users/duqifei/hcis_fedfold_full_20261130_run01.k27jyP')
ROOMS = re.compile(r'ROOMS (\d+)/(\d+).*wall=([0-9.]+)s')
SUPPORT = re.compile(r'SUPPORT (\d+)/(\d+)')
QUERY = re.compile(r'QUERY (\d+)/(\d+)')


def now():
    return datetime.now(timezone(timedelta(hours=8)))


def text(path):
    try:
        return Path(path).read_text(encoding='utf-8', errors='replace')
    except OSError:
        return ''


def alive(pid):
    return os.path.isdir('/proc/%d' % pid)


def last_match(pattern, blob, groups=3):
    found = None
    for line in blob.splitlines():
        m = pattern.search(line)
        if m:
            found = m
    return found


def rooms_progress(log):
    m = last_match(ROOMS, text(log))
    if not m:
        return None
    done, total, wall = int(m.group(1)), int(m.group(2)), float(m.group(3))
    rate = wall / done if done else None
    eta = (total - done) * rate if rate else None
    return done, total, wall, eta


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


def gpu_line(stats, index):
    s = stats.get(str(index))
    if not s:
        return 'GPU%s 未取得 | 显存 未取得' % index
    return 'GPU%s %d%% | 显存 %.1f/%.1f GiB（%.1f%%），余 %.1f GiB' % (
        index, s['util'], s['used'] / 1024.0, s['total'] / 1024.0,
        100.0 * s['used'] / s['total'] if s['total'] else 0.0, s['free'] / 1024.0)


def job_progress(job):
    return rooms_progress(P / job / 'worker.log')


def main():
    stamp = now().strftime('%H:%M:%S')
    stats = gpus()
    lines, keys, failed = [], [], []

    # A: SC200 r5 under the original pool
    done_a = (P / 'full_query_batch_res35/completed.json').is_file()
    a = job_progress('full_dualteacher_sc200_k5_r5')
    if done_a:
        lines.append('[%s] SC200-r5 | 已完成 | %s' % (stamp, gpu_line(stats, 5)))
        keys.append('A:done')
    elif a:
        done, total, wall, eta = a
        lines.append('[%s] SC200-r5 | %d/%d 场（%s） | 已用 %s | 剩余约 %s | %s' % (
            stamp, done, total, pct(done, total), hm(wall), hm(eta), gpu_line(stats, 5)))
        keys.append('A:%d/%d' % (done, total))
    else:
        lines.append('[%s] SC200-r5 | 启动中 | %s' % (stamp, gpu_line(stats, 5)))
        keys.append('A:start')
    if not alive(2826911) and not done_a:
        failed.append('SC200-r5 pool exited without completed.json')

    # B: SC200 retry + r1 accel
    done_b = (P / 'gpu5_retry_tail/completed.json').is_file()
    if done_b:
        lines.append('[%s] SC200-retry | 已完成 | %s' % (stamp, gpu_line(stats, 5)))
        keys.append('B:done')
    else:
        stage = None
        for r in (3, 5):
            job = 'full_dualteacher_sc200_k5_r%d_retry' % r
            if (P / job).is_dir():
                stage = (job, job_progress(job))
        if (P / 'r1_accel_gpu5').is_dir():
            stage = ('r1_accel_gpu5', job_progress('r1_accel_gpu5'))
        if stage and stage[1]:
            done, total, wall, eta = stage[1]
            lines.append('[%s] SC200-retry | %s %d/%d 场（%s） | 已用 %s | 剩余约 %s | %s' % (
                stamp, stage[0], done, total, pct(done, total), hm(wall), hm(eta), gpu_line(stats, 5)))
            keys.append('B:%s:%d/%d' % (stage[0], done, total))
        else:
            lines.append('[%s] SC200-retry | 等待 r5 结束或启动中 | %s' % (stamp, gpu_line(stats, 5)))
            keys.append('B:wait')
    if not alive(3967909) and not done_b:
        failed.append('SC200-retry driver exited without completed.json')

    # C: SCPP E6 chain on GPU6
    done_c = (P / 'e6_scpp_tail_gpu6/completed.json').is_file()
    if done_c:
        lines.append('[%s] SCPP-E6 | 已完成 | %s' % (stamp, gpu_line(stats, 6)))
        keys.append('C:done')
    else:
        detail, key = '等待 SCPP 五注册结束', 'C:wait'
        support_log = P / 'phase1_scpp_support_five/worker.log'
        query_log = P / 'phase1_scpp_query_five_gpu5/worker.log'
        if query_log.is_file():
            m = last_match(QUERY, text(query_log), 2)
            if m:
                detail, key = '五头查询 %s/%s 场' % (m.group(1), m.group(2)), 'C:q%s' % m.group(1)
            else:
                detail, key = '五头查询启动中', 'C:q0'
        elif support_log.is_file():
            m = last_match(SUPPORT, text(support_log), 2)
            if m:
                detail, key = 'Phase1 支持 %s/%s 块' % (m.group(1), m.group(2)), 'C:s%s' % m.group(1)
            else:
                detail, key = 'Phase1 支持启动中', 'C:s0'
        elif (P / 'e6_scpp_tail_gpu6/e6_scpp_pairing.json').is_file():
            detail, key = '三源严格配对完成，待查询', 'C:pair'
        lines.append('[%s] SCPP-E6 | %s | %s' % (stamp, detail, gpu_line(stats, 6)))
        keys.append(key)
    if not alive(3967910) and not done_c:
        failed.append('SCPP-E6 driver exited without completed.json')

    # D: HOP3D queue on GPU6
    done_d = (P / 'full_query_batch_res57/completed.json').is_file()
    if done_d:
        lines.append('[%s] HOP3D | 已完成 | %s' % (stamp, gpu_line(stats, 6)))
        keys.append('D:done')
    else:
        detail, key = '等待 SCPP-E6 完成', 'D:wait'
        for r in range(1, 6):
            for ds in ('sc200', 'scpp'):
                job = 'full_hop3d_%s_k5_r%d' % (ds, r)
                if (P / job).is_dir():
                    prog = job_progress(job)
                    if prog:
                        detail = '%s 场（%s）' % ('%d/%d' % (prog[0], prog[1]), pct(prog[0], prog[1]))
                        key = 'D:%s:%d' % (job, prog[0])
        lines.append('[%s] HOP3D | %s | %s' % (stamp, detail, gpu_line(stats, 6)))
        keys.append(key)
    if not alive(3968092) and not done_d:
        failed.append('HOP3D queue exited without completed.json')

    for line in lines:
        print(line)
    print('PROGRESS_KEY ' + hashlib.md5('|'.join(keys).encode('ascii')).hexdigest())
    print('ALL_DONE ' + ('true' if all(k.endswith('done') for k in keys) else 'false'))
    for item in failed:
        print('FAILED ' + item)


if __name__ == '__main__':
    main()
