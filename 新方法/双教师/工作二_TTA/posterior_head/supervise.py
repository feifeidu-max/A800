#!/usr/bin/env python3
"""Read-only terminal supervision for N11-A on GPU7."""
import argparse
import importlib.util
import json
from pathlib import Path
import subprocess
import time

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_posterior_head_20261107'
PYTHON = '/duqifei/duqifei/.conda/envs/pointcept/bin/python'
PROBE_HELPER = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_attention_20261107/supervision/supervise.py'


def probe(attempt, stage='smoke'):
    spec = importlib.util.spec_from_file_location('_n11_readonly_probe', PROBE_HELPER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.ROOT = ROOT
    state = module.probe(stage, attempt)
    if stage in ('projected', 'support'):
        import os
        job = module.read(Path(ROOT) / 'jobs' / (stage + '_attempt' + str(attempt) + '.json'))
        directory = 'code_projected_v1' if stage == 'projected' else 'code_support_v1'
        script = 'dispatch_projected.py' if stage == 'projected' else 'dispatch_support.py'
        try:
            process = Path('/proc') / str(int(job.get('pid', 0)))
            command = (process / 'cmdline').read_bytes().split(b'\0')
            life = (process / 'stat').read_text().rsplit(')', 1)[1].split()[0]
            state['alive'] = (process.stat().st_uid == os.getuid()
                and (ROOT + '/' + directory + '/' + script).encode() in command
                and life not in ('Z', 'X'))
        except (OSError, ValueError):
            state['alive'] = False
    return state


def fetch(attempt, stage='smoke'):
    try:
        command = (PYTHON + ' -I -B ' + ROOT + '/supervision/supervise.py probe --attempt ' + str(attempt)
                   + ' --stage ' + stage)
        result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15',
            '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=3', 'a800', command],
            capture_output=True, text=True, timeout=55)
        return json.loads(result.stdout) if result.returncode == 0 else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=('probe', 'watch'))
    parser.add_argument('--attempt', type=int, default=1)
    parser.add_argument('--stage', choices=('smoke', 'projected', 'support'), default='smoke')
    args = parser.parse_args()
    if args.attempt < 1:
        raise ValueError('Positive attempt required')
    if args.mode == 'probe':
        print(json.dumps(probe(args.attempt, args.stage)))
        return 0
    previous = None
    names = {'initializing': '初始化', 'start': '初始化', 'freeze_inputs': '冻结输入',
             'source_forward': '捕获实际末层输入', 'capture': '捕获实际末层输入',
             'bind_frozen_inputs': '核验冻结输入', 'load_frozen_source': '加载冻结源模型',
             'prepare_official_fragments': '准备完整官方片段',
             'source_capture': '捕获实际末层输入', 'fragment_verified': '片段重演已核验',
             'fragment': '逐片段重演', 'source_fragment': '逐片段重演',
             'finished': '完成', 'completed': '完成'}
    while True:
        state = fetch(args.attempt, args.stage)
        if state is None:
            print('[监督] SSH暂不可用，稍后重试', flush=True)
            time.sleep(10)
            continue
        now, index, total = time.monotonic(), state['index'], state['total']
        eta = '估算中'
        if previous and previous[0] == state['phase'] and index > previous[1] and total > index:
            eta = '约{:.0f}秒'.format((now-previous[2])*(total-index)/(index-previous[1]))
        resource = 'GPU7利用率/显存：未取得'
        if state['gpu'] is not None:
            util, used, capacity, free = state['gpu']
            resource = 'GPU7 {:.0f}% | 整卡显存{:.2f}/{:.2f}GiB（{:.1f}%），余{:.2f}GiB'.format(
                util, used/1024, capacity/1024, 100*used/capacity, free/1024)
        label = '完成' if state['done'] else ('异常：'+str(state['reason'])[:160] if state['error'] else '运行中')
        percent = '{:.1f}%'.format(index*100/total) if total else '估算中'
        phase = state['phase']
        scene = state.get('scene') or ''
        if args.stage in ('projected', 'support') and ':' in phase:
            scene, phase = phase.split(':', 1)
        phase_label = {'source': '捕获与投影', 'verified': '片段重演已核验',
                       'sealed': '场景已封存', 'bind_fixed_inputs': '核验冻结输入'}.get(phase, names.get(phase, phase))
        print('[{}] N11 {} {}/{}（{}） {} | 已用{:.0f}秒 | 当前阶段剩余{} | {} | {}'.format(
            time.strftime('%H:%M:%S'), phase_label, index, total,
            percent, scene, state['elapsed'], eta, resource, label), flush=True)
        previous = (state['phase'], index, now)
        if state['done'] or state['error']:
            rc = 0 if state['done'] else 1
            print('[SUPV] FINAL rc='+str(rc), flush=True)
            return rc
        if not state['alive']:
            time.sleep(10)
            again = fetch(args.attempt, args.stage)
            if again and again['done']:
                print('[SUPV] FINAL rc=0', flush=True)
                return 0
            if again and not again['alive']:
                print('[SUPV] FINAL driver未运行', flush=True)
                return 1
        time.sleep(60)


if __name__ == '__main__':
    raise SystemExit(main())
