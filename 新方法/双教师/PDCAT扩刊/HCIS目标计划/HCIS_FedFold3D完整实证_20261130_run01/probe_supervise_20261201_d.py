#!/usr/bin/env python3
"""Read-only supervisor probe v4: GPU6 accel supplement then HOP3D resume."""
import hashlib
import os
import re
import subprocess
from datetime import datetime, timedelta, timezone
from pathlib import Path

P = Path('/chencen005/users/duqifei/hcis_fedfold_full_20261130_run01.k27jyP')
ROOMS = re.compile(r'ROOMS (\d+)/(\d+).*wall=([0-9.]+)s')


def now():
    return datetime.now(timezone(timedelta(hours=8)))


def text(path):
    try:
        return Path(path).read_text(encoding='utf-8', errors='replace')
    except OSError:
        return ''


def alive(pid):
    return pid is not None and os.path.isdir('/proc/%d' % pid)


def pid_of(name):
    try:
        return int(text(P / name).strip())
    except ValueError:
        return None


def rooms(log):
    found = None
    for line in text(log).splitlines():
        m = ROOMS.search(line)
        if m:
            found = m
    if not found:
        return None
    done, total, wall = int(found.group(1)), int(found.group(2)), float(found.group(3))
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


def gpu(index):
    try:
        out = subprocess.run(['nvidia-smi', '-i', str(index), '--query-gpu=utilization.gpu,memory.used,'
                              'memory.total,memory.free', '--format=csv,noheader,nounits'],
                             check=True, capture_output=True, text=True, timeout=15).stdout
        u, used, total, free = [int(x.strip()) for x in out.split(',')]
        return 'GPU%d %d%% | 显存 %.1f/%.1f GiB（%.1f%%），余 %.1f GiB' % (
            index, u, used / 1024.0, total / 1024.0, 100.0 * used / total if total else 0.0, free / 1024.0)
    except Exception:
        return 'GPU%d 未取得 | 显存 未取得' % index


def main():
    stamp = now().strftime('%H:%M:%S')
    lines, keys, failed = [], [], []

    done_a = (P / 'gpu6_accel_supplement/completed.json').is_file()
    if done_a:
        lines.append('[%s] ACCEL101 | 已完成 | %s' % (stamp, gpu(6)))
        keys.append('A:done')
    else:
        detail, key = '启动或预检中', 'A:start'
        for r in (2, 3, 4, 5):
            job = 'aligned101_dualteacher_sc200_k5_r%d' % r
            prog = rooms(P / job / 'worker.log')
            if prog:
                detail = 'r%d %d/%d 场（%s）' % (r, prog[0], prog[1], pct(prog[0], prog[1]))
                key = 'A:%d:%d' % (r, prog[0])
        lines.append('[%s] ACCEL101 | %s | %s' % (stamp, detail, gpu(6)))
        keys.append(key)
    pid_a = pid_of('gpu6_accel_driver.pid')
    if pid_a is not None and not alive(pid_a) and not done_a:
        failed.append('ACCEL101 driver exited without completed.json')

    done_b = (P / 'hop3d_resume_res57/completed.json').is_file()
    if done_b:
        lines.append('[%s] HOP3D-resume | 已完成 | %s' % (stamp, gpu(6)))
        keys.append('B:done')
    else:
        detail, key = '等待 ACCEL101 完成', 'B:wait'
        for r in range(2, 6):
            for ds in ('sc200', 'scpp'):
                job = 'full_hop3d_%s_k5_r%d' % (ds, r)
                prog = rooms(P / job / 'worker.log')
                if prog:
                    detail = '%s %d/%d 场（%s）' % (job.replace('full_hop3d_', ''), prog[0], prog[1],
                                                   pct(prog[0], prog[1]))
                    key = 'B:%s:%d' % (job, prog[0])
        lines.append('[%s] HOP3D-resume | %s | %s' % (stamp, detail, gpu(6)))
        keys.append(key)
    pid_b = pid_of('gpu6_hop3d_resume.pid')
    if pid_b is not None and not alive(pid_b) and not done_b:
        failed.append('HOP3D resume driver exited without completed.json')

    for line in lines:
        print(line)
    print('PROGRESS_KEY ' + hashlib.md5('|'.join(keys).encode('ascii')).hexdigest())
    print('ALL_DONE ' + ('true' if all(k.endswith('done') for k in keys) else 'false'))
    for item in failed:
        print('FAILED ' + item)


if __name__ == '__main__':
    main()
