"""Local re-entrant blocking supervisor using remote receipt PID and exact progress."""
import argparse
from collections import deque
import datetime
import json
import subprocess
import sys
import time

REMOTE_PY = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
ROOT = '/chencen005/users/duqifei/work2_readout_objective_20261112_v1'


def duration(value):
    value = max(0, int(value))
    return '%d分%02d秒' % (value // 60, value % 60)


def round_supervise(receipt, budget=3600):
    begin = time.monotonic()
    samples = deque(maxlen=12)
    dead = 0
    while time.monotonic() - begin < budget:
        command = [ 'ssh', '-o', 'ConnectTimeout=25', '-o', 'ServerAliveInterval=15', 'a800',
                    REMOTE_PY + ' -I -B ' + ROOT + '/scripts/probe.py ' + receipt ]
        try:
            process = subprocess.run(command, text=True, capture_output=True, timeout=55)
        except subprocess.TimeoutExpired:
            return 255
        if process.returncode == 255:
            return 255
        if process.returncode != 0:
            print('监督探针异常；详情保留于远端日志', flush=True)
            return 2
        try:
            data = json.loads(process.stdout)
        except (ValueError, TypeError):
            return 255
        total, done = data['total'], data['done']
        elapsed = float(data['elapsed'])
        samples.append((elapsed, done))
        eta = '估算中'
        if len(samples) >= 2:
            dt = samples[-1][0] - samples[0][0]
            dn = samples[-1][1] - samples[0][1]
            if dt > 0 and dn > 0 and total:
                eta = '约 ' + duration((total - done) * dt / dn)
        gpu = data.get('gpu')
        if gpu:
            used, limit, free = gpu[1] / 1024, gpu[2] / 1024, gpu[3] / 1024
            resource = 'GPU7 %.0f%% | 显存 %.2f/%.2f GiB（%.1f%%），余 %.2f GiB（整卡）' % (
                gpu[0], used, limit, 100 * used / limit, free)
        else:
            resource = 'GPU7利用率/显存未取得'
        percent = 100 * done / total if total else 0
        state = '完成' if data['success'] else '失败' if data['failed'] else '运行中'
        print('[%s] %s %s %s/%s（%.1f%%） | 已用 %s | 剩余 %s | %s | %s' % (
            datetime.datetime.now().strftime('%H:%M:%S'), data['stage'], data['key'],
            done, total or '?', percent, duration(elapsed), eta, resource, state), flush=True)
        if data['failed']:
            return 1
        if data['success']:
            return 0
        if not data['alive']:
            dead += 1
            if dead >= 3:
                print('精确PID已退出且无完成封存，终态2', flush=True)
                return 2
        else:
            dead = 0
        time.sleep(60)
    return 42


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--receipt', required=True)
    args = parser.parse_args()
    while True:
        code = round_supervise(args.receipt)
        if code in (42, 255):
            if code == 255:
                print('SSH暂断，监督自动重入；远端任务保持运行', flush=True)
                time.sleep(10)
            continue
        return code


if __name__ == '__main__':
    raise SystemExit(main())
