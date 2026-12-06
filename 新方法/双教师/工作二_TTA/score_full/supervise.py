#!/usr/bin/env python3
"""Read-only Chinese watcher for one fixed full-validation stage and RNG seed."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_score_full_20261108'


def read(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return {}


def probe(stage, seed, attempt):
    root = Path(ROOT)
    name = stage + '_seed' + str(seed) + '_attempt' + str(attempt)
    job = read(root / 'jobs' / (name + '.json'))
    out = root / 'runs' / name
    summary, progress = read(out / 'summary.json'), read(out / 'progress.json')
    done = job.get('status') == 'completed' and job.get('returncode') == 0 and summary.get('completed') is True
    error = job.get('status') in ('failed', 'budget_exhausted') or summary.get('status') in ('failed', 'timeout', 'budget_exhausted')
    alive = False
    try:
        proc = Path('/proc') / str(int(job.get('pid', 0)))
        command = (proc / 'cmdline').read_bytes().split(b'\0')
        life = (proc / 'stat').read_text().rsplit(')', 1)[1].split()[0]
        alive = proc.stat().st_uid == os.getuid() and life not in ('Z', 'X') and (ROOT + '/code_dispatch_v1/dispatch.py').encode() in command
    except (OSError, ValueError):
        pass
    gpu = None
    try:
        result = subprocess.run(['nvidia-smi', '-i', '7', '--query-gpu=utilization.gpu,memory.used,memory.total,memory.free',
                                 '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=10)
        if result.returncode == 0:
            gpu = [float(x.strip()) for x in result.stdout.strip().split(',')]
    except (OSError, ValueError, subprocess.SubprocessError):
        pass
    total = progress.get('total', 1 if stage == 'smoke' else 312)
    return dict(done=done, error=error, alive=alive, gpu=gpu, index=total if done else progress.get('index', 0), total=total,
                phase=progress.get('phase', 'load'), scene=progress.get('scene'), branch=progress.get('branch'),
                fragment_index=progress.get('fragment_index'), fragment_total=progress.get('fragment_total'),
                elapsed=job.get('elapsed_seconds', max(0., time.time()-job.get('started_unix', time.time()))),
                reason=summary.get('primary_error') or summary.get('error') or job.get('error', '未知'))


def fetch(stage, seed, attempt):
    command = '/usr/bin/python3.10 -I -B ' + ROOT + '/supervision_v1/supervise.py probe --stage ' + stage + ' --seed ' + str(seed) + ' --attempt ' + str(attempt)
    try:
        result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', 'a800', command],
                                capture_output=True, text=True, encoding='utf-8', timeout=45)
        return json.loads(result.stdout) if result.returncode == 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('probe', 'watch'))
    parser.add_argument('--stage', choices=('smoke', 'full'), required=True)
    parser.add_argument('--seed', type=int, choices=(20261106, 20261107), required=True)
    parser.add_argument('--attempt', type=int, default=1)
    args = parser.parse_args()
    if args.action == 'probe':
        print(json.dumps(probe(args.stage, args.seed, args.attempt)))
        return 0
    phases = dict(load='加载冻结双教师', verify='核对源和完整清单', scene='读取房间几何',
                  extract='源模型前向与原点聚合', forward='源模型片段前向', score='固定判别分数',
                  mix='固定概率融合', save='保存原点预测', scene_predictions='场景预测封存',
                  seal='核验完整封存', completed='完成', finished='完成')
    branches = dict(source='双教师源', zero_update='零强度控制', linear='原线性控制',
                    random_linear='随机线性控制', random_relu='校准随机ReLU')
    previous = None
    while True:
        state = fetch(args.stage, args.seed, args.attempt)
        if state is None:
            print('[监督] SSH暂不可用，60秒后重试', flush=True)
            time.sleep(60)
            continue
        eta = '0秒' if state['done'] else '估算中'
        if not state['done'] and previous and state['index'] > previous['index']:
            rate = (state['elapsed']-previous['elapsed'])/(state['index']-previous['index'])
            eta = '约{:.1f}分钟'.format(max(0., rate*(state['total']-state['index']))/60)
        resource = 'GPU7利用率/显存未取得'
        if state['gpu'] is not None:
            util, used, total, free = state['gpu']
            resource = 'GPU7 {:.0f}% | 整卡显存{:.2f}/{:.2f}GiB（{:.1f}%），余{:.2f}GiB'.format(util, used/1024, total/1024, 100*used/total, free/1024)
        detail = ''
        if state['scene']:
            detail += ' | ' + state['scene']
        if state['branch']:
            detail += ' | ' + branches.get(state['branch'], state['branch'])
        if state['fragment_index'] is not None:
            detail += ' | 当前片段{}'.format(state['fragment_index'])
            if state['fragment_total']:
                detail += '/{}'.format(state['fragment_total'])
        reason = state['reason']
        if isinstance(reason, dict):
            reason = reason.get('message', reason.get('type', '未知'))
        label = '完成' if state['done'] else '异常：' + str(reason)[:140] if state['error'] else '运行中'
        print('[{}] 推理种子{} {} {}/{}（{:.1f}%）{} | 已用{:.0f}秒 | 当前阶段剩余{} | {} | {}'.format(
            time.strftime('%H:%M:%S'), args.seed, phases.get(state['phase'], state['phase']), state['index'], state['total'],
            100*state['index']/state['total'] if state['total'] else 0, detail, state['elapsed'], eta, resource, label), flush=True)
        if state['done'] or state['error']:
            rc = 0 if state['done'] else 1
            print('[SUPV] FINAL rc=' + str(rc), flush=True)
            return rc
        if not state['alive']:
            time.sleep(10)
            again = fetch(args.stage, args.seed, args.attempt)
            if again and again['done']:
                print('[SUPV] FINAL rc=0', flush=True)
                return 0
            if again and not again['alive']:
                print('[SUPV] FINAL driver未运行', flush=True)
                return 1
        previous = state
        time.sleep(60)


if __name__ == '__main__':
    raise SystemExit(main())
