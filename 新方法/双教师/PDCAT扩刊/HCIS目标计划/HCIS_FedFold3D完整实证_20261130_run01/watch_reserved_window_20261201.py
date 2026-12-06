#!/usr/bin/env python3
"""Observe a previously authorized reservation window; never start GPU work."""
import argparse
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time

BOOKINGS = {
    74: (5, 'GPU-a9259000-9518-f407-b46e-d1331b8d7018', '2026-12-01 19:00', '2026-12-02 03:00'),
    75: (6, 'GPU-08c18383-d265-e4b2-8b59-0a3b4b7e836e', '2026-12-01 20:00', '2026-12-02 04:00'),
}
REMOTE = '''import json,pathlib,subprocess
book=str(pathlib.Path.home()/'.local/bin/gpu-book')
def call(args):
 return json.loads(subprocess.run([book,*args],check=True,capture_output=True,text=True,timeout=20).stdout)
clock=call(['gpus']);mine=call(['mine'])
rows={}
cp=subprocess.run(['nvidia-smi','-i','5,6','--query-gpu=index,uuid,utilization.gpu,memory.used,memory.total,memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True,timeout=15)
if cp.returncode==0:
 for line in cp.stdout.splitlines():
  parts=[x.strip() for x in line.split(',')]
  if len(parts)==6:
   rows[parts[0]]=dict(uuid=parts[1],util=int(parts[2]) if parts[2].isdigit() else None,used=int(parts[3]) if parts[3].isdigit() else None,total=int(parts[4]) if parts[4].isdigit() else None,free=int(parts[5]) if parts[5].isdigit() else None)
print(json.dumps(dict(clock={k:clock.get(k) for k in ('ok','stale','sampled_at')},mine_ok=mine.get('ok'),reservations=[r for r in mine.get('reservations',[]) if r['id'] in (74,75)],gpu=rows)))
'''
TZ = timezone(timedelta(hours=8))


def duration(value):
    value = max(0, int(value))
    if value >= 3600:
        return '%d小时%02d分%02d秒' % (value // 3600, value % 3600 // 60, value % 60)
    return '%d分%02d秒' % (value // 60, value % 60)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--reservation-id', type=int, choices=tuple(BOOKINGS), required=True)
    parser.add_argument('--evidence', type=Path, required=True)
    args = parser.parse_args()
    gpu, uuid, start, end = BOOKINGS[args.reservation_id]
    args.evidence.mkdir(parents=True, exist_ok=True)
    marker = args.evidence / 'watch_started.json'
    if not marker.exists():
        with marker.open('x', encoding='utf-8') as stream:
            json.dump({'started_at': time.time()}, stream)
    watched = json.loads(marker.read_bytes())['started_at']
    began = time.monotonic()
    env = dict(os.environ, MSYS_NO_PATHCONV='1')
    while True:
        tick = time.monotonic()
        command = ['ssh', '-o', 'ConnectTimeout=20', '-o', 'ServerAliveInterval=15',
                   '-o', 'ServerAliveCountMax=2', 'a800', '/usr/bin/python3 -I -B -']
        try:
            cp = subprocess.run(command, input=REMOTE.encode('utf-8'), capture_output=True, env=env, timeout=55)
            if cp.returncode == 255:
                return 255
            if cp.returncode != 0:
                raise ValueError('只读预约探针异常')
            doc = json.loads(cp.stdout.decode('utf-8'))
            clock = doc['clock']
            if not clock['ok'] or clock['stale'] or not doc['mine_ok']:
                return 255
            now = datetime.strptime(clock['sampled_at'], '%Y-%m-%d %H:%M')
            found = [r for r in doc['reservations'] if r['id'] == args.reservation_id]
            if len(found) != 1:
                raise ValueError('已预约时段不存在')
            row = found[0]
            if (row['user'], row['gpus'], row['start'], row['end']) != ('duqifei', [gpu], start, end):
                raise ValueError('预约归属、显卡或时段已变化')
            if row['status'] not in ('pending', 'active', 'running', 'in_progress'):
                raise ValueError('预约状态已变化')
            opens = datetime.strptime(start, '%Y-%m-%d %H:%M')
            closes = datetime.strptime(end, '%Y-%m-%d %H:%M')
            ready = opens <= now < closes
            if now >= closes:
                raise ValueError('预约窗口已过')
        except (OSError, subprocess.TimeoutExpired):
            return 255
        except (KeyError, ValueError, TypeError) as exc:
            print('[%s] 预约#%d监督异常：%s（退出码1）' % (
                datetime.now(TZ).strftime('%H:%M:%S'), args.reservation_id, exc), flush=True)
            return 1
        sample = doc['gpu'].get(str(gpu), {})
        if sample.get('uuid') not in (None, uuid):
            print('显卡物理UUID与预约绑定不同（退出码1）', flush=True)
            return 1
        util = sample.get('util')
        activity = ('GPU%d %d%%' % (gpu, util)) if isinstance(util, int) else ('GPU%d 未取得' % gpu)
        used, total, free = [sample.get(k) for k in ('used', 'total', 'free')]
        if all(isinstance(v, int) for v in (used, total, free)) and total > 0:
            memory = '整卡显存 %.2f/%.2f GiB（%.1f%%），余 %.2f GiB' % (
                used / 1024, total / 1024, 100.0 * used / total, free / 1024)
        else:
            memory = '整卡显存 未取得'
        state = '窗口已到，等待手动启动' if ready else '等待预约窗口'
        print('[%s] 预约#%d 就绪 %d/1（%.1f%%） | 已等 %s | 距窗口约 %s | %s | %s | %s' % (
            now.strftime('%H:%M:%S'), args.reservation_id, int(ready), 100.0 if ready else 0.0,
            duration(time.time() - watched), duration((opens - now).total_seconds()), activity, memory, state), flush=True)
        with (args.evidence / 'samples.jsonl').open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(doc, ensure_ascii=False) + '\n')
        if ready:
            return 0
        if time.monotonic() - began >= 3600:
            return 42
        time.sleep(max(1, 60 - (time.monotonic() - tick)))


if __name__ == '__main__':
    sys.stdout.reconfigure(encoding='utf-8')
    raise SystemExit(main())
