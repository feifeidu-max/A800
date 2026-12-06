"""Read-only live terminal for original-method delivery snapshots."""

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import re
import subprocess
import sys
import time

BASE = Path('/chencen005/users/duqifei/pdcat_ext_train_v1/supplement_v60')
UTC8 = timezone(timedelta(hours=8))
PHASES = {'init': '初始化原版模型', 'support_prototypes': '提取注册支持原型',
          'evaluation_smoke': '检查原评估入口（固定单场景）',
          'loading_batch': '加载真实批次', 'auditing': '核验损失与状态',
          'completed': '真实批次诊断完成', 'failed': '诊断失败',
          'pending': '等待状态记录', 'verification_failed': '损失或状态核验未通过'}


def sample(names):
    import os
    states = []
    for name in names:
        root = BASE / 'runs' / name
        path = root / 'state.json'
        state = json.loads(path.read_bytes()) if path.exists() else {'status': 'pending'}
        state['run'] = name
        pid = state.get('pid')
        try:
            cmd = (Path('/proc') / str(pid) / 'cmdline').read_bytes().split(bytes([0]))
            state['alive'] = any(item.endswith(b'/run_delivery_snapshot.py') for item in cmd)
        except OSError:
            state['alive'] = False
        if state['status'] == 'completed':
            valid = json.loads((root / 'verification.json').read_bytes())
            checks = list(valid['checks'].values())
            for i in range(state['batches_total']):
                batch = json.loads((root / ('batch_%02d.json' % (i + 1))).read_bytes())
                checks.extend(batch[k] for k in ('loss_agrees', 'target_replay_equal', 'pseudo_mask_replay_equal'))
            if state.get('eval_smoke_requested'):
                evaluation = json.loads((root / 'evaluation_smoke/verification.json').read_bytes())
                checks.extend((evaluation['core_metrics_finite'], evaluation['model_state_restored']))
            if not all(checks):
                state['status'] = 'verification_failed'
        states.append(state)
    metrics = {}
    try:
        output = subprocess.check_output(['nvidia-smi', '-i', '0,2',
            '--query-gpu=index,utilization.gpu,memory.used,memory.total,memory.free',
            '--format=csv,noheader,nounits'], timeout=8, text=True)
        for line in output.splitlines():
            gpu, util, used, total, free = (int(value) for value in line.split(','))
            metrics[str(gpu)] = [util, used, total, free]
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    return {'now': datetime.now(UTC8).isoformat(), 'states': states, 'metrics': metrics}


def duration(seconds):
    minutes, seconds = divmod(max(0, int(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return '%d小时%02d分' % (hours, minutes) if hours else '%d分%02d秒' % (minutes, seconds)


def watch(names):
    code = Path(__file__).read_bytes()
    remote = 'python3 -I -B - --remote' + ''.join(' --run ' + name for name in names)
    command = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', 'a800', remote]
    previous = {}
    failures = 0
    missing = set()
    while True:
        tick = time.monotonic()
        try:
            result = subprocess.run(command, input=code, capture_output=True, timeout=22, check=True)
            data = json.loads(result.stdout)
        except (OSError, ValueError, subprocess.SubprocessError):
            failures += 1
            if failures in (1, 10, 30):
                print('诊断终端暂未取得快照，自动重连；远端任务未被改动。', flush=True)
            if failures >= 45:
                return 2
        else:
            failures = 0
            now = datetime.fromisoformat(data['now'])
            gone = set()
            for state in data['states']:
                gpu = state.get('gpu')
                status = state['status']
                n, total = state.get('batches_done', 0), state.get('batches_total', 2)
                age = duration((now - datetime.fromisoformat(state['started_at'])).total_seconds()) if state.get('started_at') else '估算中'
                eta = '剩余估算中'
                prior = previous.get(state['run'])
                if status == 'completed':
                    eta = '完成，参数更新 0 次'
                elif prior and n > prior[1] and n < total:
                    eta = '本阶段剩余约 ' + duration((now-prior[0]).total_seconds()*(total-n)/(n-prior[1]))
                if prior is None or n != prior[1]:
                    previous[state['run']] = (now, n)
                reading = data['metrics'].get(str(gpu))
                resource = 'GPU %s 利用率及显存未取得' % gpu
                if reading:
                    util, used, capacity, free = reading
                    resource = ('GPU%d %d%% | 整卡显存 %.2f/%.2f GiB（%.1f%%），余 %.2f GiB' %
                                (gpu, util, used/1024, capacity/1024, 100*used/capacity, free/1024))
                label = PHASES.get(status, status)
                dataset = 'ScanNet++' if state.get('dataset') == 'scpp' else 'ScanNet200'
                print('[%s] %s %s-shot %s | %d/%d 批次（%.1f%%） | 已用 %s | %s | %s' %
                      (now.strftime('%H:%M:%S'), dataset, state.get('shot', '?'), label,
                       n, total, 100*n/total, age, eta, resource), flush=True)
                if status in ('failed', 'verification_failed'):
                    print(str(state.get('error') or '查看保存的原损失、回放损失和状态核验记录。')[:240], flush=True)
                    return 1
                if status not in ('completed', 'pending') and not state.get('alive'):
                    gone.add(state['run'])
            if gone & missing:
                print('连续两轮未找到状态对应的诊断进程；未停止或重启任何作业。', flush=True)
                return 1
            missing = gone
            if all(state['status'] == 'completed' for state in data['states']):
                print('本批原版真实批次回放通过；这不是完整训练或新的 HM 结果。', flush=True)
                return 0
        time.sleep(max(0, 60 - (time.monotonic() - tick)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', action='append', required=True)
    parser.add_argument('--remote', action='store_true')
    args = parser.parse_args()
    if any(re.fullmatch(r'delivery_(?:sc200|scpp)_k[15]_r2_[A-Za-z0-9_-]+', n) is None for n in args.run):
        parser.error('run must identify an isolated original-method delivery diagnostic')
    if args.remote:
        print(json.dumps(sample(args.run)))
        return 0
    return watch(args.run)


if __name__ == '__main__':
    sys.exit(main())
