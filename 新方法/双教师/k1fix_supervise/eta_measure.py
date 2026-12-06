# -*- coding: utf-8 -*-
"""按实测吞吐估算五折 k1fix 训练的完成时间（不依赖日志自带的 Remain）。

做法：间隔 360s 采两次训练进度（epoch/iter），用全局迭代数之差算速度，再外推剩余迭代，
最后加上末次全验证集评测的实测耗时（约 29 分钟）。
"""
import re
import subprocess
import sys
import time
from datetime import datetime, timedelta

FOLDS = ["regis1", "regis2", "regis3", "regis4", "regis5"]
LOGD = "~/fewshot/HOP3D/dual_teacher_v4/launch_logs_k1fix"
SAMPLE_GAP = 360  # seconds
EVAL_HOURS = 29 / 60.0

PAT = re.compile(r"Train: \[(\d+)/80\]\[(\d+)/600\]")


def sample():
    remote = ("date '+%s'; for r in {folds}; do "
              "echo -n \"$r \"; grep -o 'Train: \\[[0-9]*/80\\]\\[[0-9]*/600\\]' {logd}/train_$r.log | tail -1; "
              "done").format(folds=" ".join(FOLDS), logd=LOGD)
    out = subprocess.run(["ssh", "-o", "ConnectTimeout=30", "a800", remote],
                         capture_output=True, text=True, timeout=120).stdout
    lines = [l.strip() for l in out.splitlines() if l.strip()]
    epoch_ts = int(lines[0])
    prog = {}
    for l in lines[1:]:
        m = PAT.search(l)
        if not m:
            continue
        name = l.split()[0]
        prog[name] = (int(m.group(1)), int(m.group(2)))
    return epoch_ts, prog


t0, p0 = sample()
print("采样1 (服务器时间 %s):" % datetime.fromtimestamp(t0).strftime("%m-%d %H:%M:%S"))
for r in FOLDS:
    print("   %s epoch %d iter %d" % (r, p0[r][0], p0[r][1]))

time.sleep(SAMPLE_GAP)

t1, p1 = sample()
print("采样2 (服务器时间 %s)，间隔 %ds:" % (datetime.fromtimestamp(t1).strftime("%m-%d %H:%M:%S"), t1 - t0))

print()
print("%-8s %10s %12s %10s %12s %s" % ("fold", "已跑iter", "实测速度", "剩余iter", "剩余时间", "预计完成"))
results = []
for r in FOLDS:
    e0, i0 = p0[r]
    e1, i1 = p1[r]
    g0 = (e0 - 1) * 600 + i0
    g1 = (e1 - 1) * 600 + i1
    dt = t1 - t0
    rate = (g1 - g0) / dt  # iters per second
    total = 80 * 600
    remain_iters = total - g1
    hours = remain_iters / rate / 3600.0 + EVAL_HOURS
    done_at = datetime.fromtimestamp(t1) + timedelta(hours=hours)
    results.append((r, g1, rate, remain_iters, hours, done_at))
    print("%-8s %10d %9.1f it/min %10d %9.1f h   %s" % (
        r, g1, rate * 60, remain_iters, hours, done_at.strftime("%m-%d %H:%M")))

slow = max(results, key=lambda x: x[4])
print()
print("全部完成（以最慢轨 %s 计）: %s" % (slow[0], slow[5].strftime("%Y-%m-%d %H:%M")))
