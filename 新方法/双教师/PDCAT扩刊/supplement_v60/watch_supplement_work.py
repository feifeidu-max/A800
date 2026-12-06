"""Read-only live supervision for the four selected v60 supplements."""

import argparse
from datetime import datetime, timedelta, timezone
import json
from pathlib import Path
import subprocess
import time

BASE = Path('/chencen005/users/duqifei/pdcat_ext_train_v1/supplement_v60')
TZ = timezone(timedelta(hours=8))
METHODS = ('baseline_hop3d_control', 'original_dual_teacher')
LABELS = {'baseline_hop3d_control': '重建基线', 'original_dual_teacher': '原双教师'}
FAILED = {'failed', 'failed_verification', 'needs_attention', 'needs_reservation_extension'}


def sample(task, method=None):
    records = []
    if task == 'seeds':
        methods = (method,) if method else METHODS
        paths = [BASE / 'control' / ('sc200_k5_r2_' + name + '_seed_20261127') / 'state.json' for name in methods]
    else:
        paths = [BASE / 'banks' / ('csr_off_sc200_k%d_r2_v1' % shot) / 'progress.json' for shot in (1, 5)]
    for path in paths:
        d = json.loads(path.read_bytes()) if path.is_file() else {'status': 'pending'}
        pid = d.get('pid')
        try:
            cmd = (Path('/proc') / str(pid) / 'cmdline').read_bytes()
            d['alive'] = (b'run_seed_control.py' if task == 'seeds' else b'prepare_csr_counterfactual_bank.py') in cmd
        except OSError:
            d['alive'] = False
        if task == 'csr' and d['status'] == 'completed':
            manifest = json.loads((path.parent / 'manifest.json').read_bytes())
            if not (d.get('complete') is True and d['scenes_done'] == d['scenes_total'] == d['labels_exact_scenes']
                    and manifest['supplement']['original_all_labels_exact'] is True):
                d['status'] = 'failed_verification'
        records.append(d)
    gpu = {}
    cards = sorted({d['gpu'] for d in records if type(d.get('gpu')) is int and 0 <= d['gpu'] < 8})
    if task == 'seeds' and cards:
        try:
            output = subprocess.check_output(['nvidia-smi', '-i', ','.join(map(str, cards)),
                '--query-gpu=index,utilization.gpu,memory.used,memory.total,memory.free',
                '--format=csv,noheader,nounits'], timeout=8, text=True)
            for line in output.splitlines():
                fields = [int(value) for value in line.split(',')]
                gpu[str(fields[0])] = fields[1:]
        except (OSError, ValueError, subprocess.SubprocessError):
            pass
    return dict(now=datetime.now(TZ).isoformat(), records=records, gpu=gpu)


def duration(seconds):
    minutes, seconds = divmod(max(0, int(seconds)), 60)
    hours, minutes = divmod(minutes, 60)
    return '%d小时%02d分' % (hours, minutes) if hours else '%d分%02d秒' % (minutes, seconds)


def render(data, task):
    now = datetime.fromisoformat(data['now'])
    for d in data['records']:
        status = d['status']
        if task == 'csr':
            done, total = d.get('scenes_done', 0), d.get('scenes_total', 1201)
            phase = '已完成' if status == 'completed' else '复现原锚点并准备 CSR-off'
            eta = d.get('eta_seconds')
            print('[%s] CPU %s-shot %s | %d/%d 场景（%.1f%%） | 原标签一致 %d | 已用 %s | %s' %
                  (now.strftime('%H:%M:%S'), d.get('shot', '?'), phase, done, total, 100*done/total,
                   d.get('labels_exact_scenes', 0), duration(d.get('elapsed_seconds', 0)),
                   '剩余约 ' + duration(eta) if eta is not None and status != 'completed' else '完成' if status == 'completed' else '剩余估算中'), flush=True)
        else:
            method = LABELS.get(d.get('method'), '待取得状态')
            progress = d.get('training_progress', {})
            restored = d.get('resumed_from_epoch')
            if status == 'waiting_for_reservation_start':
                start = d.get('lease_start', '')[:16].replace('T', ' ')
                phase = '等待预约 #%s 于 %s 生效' % (d.get('reservation_id', '?'), start)
                if not restored:
                    phase += ' | 0/80轮（0.0%） | 已用0分00秒 | 训练剩余估算中'
            elif status == 'waiting_for_gpu':
                phase = '预约已生效，等待已有任务释放'
            elif status == 'running' and progress.get('epoch'):
                e, i, total = progress['epoch'], progress['iter'], progress['iters_per_epoch']
                phase = '轮 %d/80，微批 %d/%d（%.1f%%）' % (e, i, total, 100*((e-1)*total+i)/(80*total))
                if progress.get('last_loss') is not None:
                    phase += ' | 损失 %.5f' % progress['last_loss']
                eta = progress.get('eta_seconds')
                phase += ' | 训练阶段剩余约 ' + duration(eta) if eta is not None else ' | 剩余估算中'
                phase += '（最终评估另计）'
            elif status == 'running':
                phase = '加载模型和支持原型，剩余估算中'
            else:
                phase = {'initializing': '核验输入', 'completed': '80轮及最终评估完成'}.get(status, status)
            if restored and status in ('waiting_for_reservation_start', 'waiting_for_gpu'):
                phase = '已保存 %d/80轮（%.1f%%） | %s | 本次续训已用0分00秒，剩余估算中' % (restored, 100*restored/80, phase)
            elif restored:
                phase = '从第%d轮检查点接续 | %s' % (restored, phase)
            if d.get('training_started_at'):
                elapsed = duration((now-datetime.fromisoformat(d['training_started_at'])).total_seconds())
                phase += (' | 本次续训已用 ' if restored else ' | 已用 ') + elapsed
            gpu = d.get('gpu')
            reading = data['gpu'].get(str(gpu))
            resource = 'GPU%s 利用率及显存未取得' % gpu
            if reading:
                util, used, total, free = reading
                resource = 'GPU%d %d%% | 整卡显存 %.2f/%.2f GiB（%.1f%%），余 %.2f GiB' % (
                    gpu, util, used/1024, total/1024, 100*used/total, free/1024)
            print('[%s] ScanNet200 5-shot %s，seed20261127 | %s | %s' %
                  (now.strftime('%H:%M:%S'), method, phase, resource), flush=True)
        if status in FAILED:
            print(str(d.get('error') or d.get('reason') or '核验未通过，详细记录保留在该任务日志中。')[:250], flush=True)


def watch(task, method=None):
    payload = Path(__file__).read_bytes()
    remote = 'python3 -I -B - --remote --task ' + task
    if method:
        remote += ' --method ' + method
    cmd = ['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=8', 'a800',
           remote]
    missing = set()
    failures = 0
    while True:
        tick = time.monotonic()
        try:
            p = subprocess.run(cmd, input=payload, capture_output=True, timeout=22, check=True)
            d = json.loads(p.stdout)
            render(d, task)
        except (OSError, ValueError, subprocess.SubprocessError):
            failures += 1
            if failures in (1, 10, 30):
                print('监督暂未取得快照，自动重连；远端任务继续独立运行。', flush=True)
            if failures >= 120:
                return 2
        else:
            failures = 0
            if any(r['status'] in FAILED for r in d['records']):
                return 1
            if any(r.get('extension_needed') for r in d['records']):
                print('预计训练将接近预约截止，需要提前续订；本终端未停止训练。', flush=True)
                return 2
            absent = {i for i, r in enumerate(d['records']) if r['status'] not in ('completed', 'pending') and not r.get('alive')}
            if absent & missing:
                print('连续两次未找到对应进程，需要核查；本终端未修改远端任务。', flush=True)
                return 2
            missing = absent
            if all(r['status'] == 'completed' for r in d['records']):
                print('本批补充任务完成，等待结果核验。', flush=True)
                return 0
        time.sleep(max(0, 60 - (time.monotonic() - tick)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=('seeds', 'csr'), required=True)
    parser.add_argument('--method', choices=METHODS)
    parser.add_argument('--remote', action='store_true')
    args = parser.parse_args()
    if args.method and args.task != 'seeds':
        parser.error('--method applies only to --task seeds')
    if args.remote:
        print(json.dumps(sample(args.task, args.method)))
        return 0
    return watch(args.task, args.method)


if __name__ == '__main__':
    raise SystemExit(main())
