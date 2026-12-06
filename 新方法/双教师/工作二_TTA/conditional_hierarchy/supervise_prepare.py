#!/usr/bin/env python3
"""Read-only supervision of the original isolated environment preparation."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_conditional_hierarchy_20261107'
PYTHON = '/usr/bin/python3.10'


def probe():
    path = Path(ROOT)/'jobs/prepare_attempt1.json'
    try: state = json.loads(path.read_text())
    except (OSError, ValueError): return dict(status='unknown', alive=False, elapsed=0, phase='等待准备回执')
    state['elapsed'] = (state.get('elapsed_seconds', 0) if state['status'] in ('completed', 'failed')
                        else max(0, time.time()-state['started_unix']))
    state['alive'] = False
    try:
        proc = Path('/proc')/str(int(state['pid']))
        command = (proc/'cmdline').read_bytes().split(b'\0')
        life = (proc/'stat').read_text().rsplit(')', 1)[1].split()[0]
        state['alive'] = (proc.stat().st_uid == os.getuid() and life not in ('Z', 'X')
            and (ROOT+'/prepare_v1/prepare_env.py').encode() in command and b'worker' in command)
    except (OSError, ValueError, KeyError): pass
    return state


def fetch():
    try:
        reply = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', 'a800',
            PYTHON+' -I -B '+ROOT+'/prepare_supervision_v1/supervise_prepare.py probe'],
            capture_output=True, text=True, encoding='utf-8', timeout=40)
        return json.loads(reply.stdout) if reply.returncode == 0 else None
    except (OSError, ValueError, subprocess.SubprocessError): return None


def main():
    parser = argparse.ArgumentParser(); parser.add_argument('mode', choices=('probe', 'watch')); args = parser.parse_args()
    if args.mode == 'probe': print(json.dumps(probe())); return 0
    phases = {'核对固定公开资产':0, '创建独立Python环境':0, '安装固定Torch运行时':1,
              '安装固定推理依赖':2, '安装已核验原版包':3, '核对独立环境元数据':4, '环境准备完成':5}
    while True:
        state = fetch()
        if state is None:
            print('[监督] SSH暂不可用，稍后重试', flush=True); time.sleep(10); continue
        done, failed = state['status'] == 'completed', state['status'] == 'failed'
        label = '完成' if done else ('异常：'+state.get('error', '未知')[:140] if failed else '运行中')
        phase = state.get('phase', '初始化'); index = phases.get(phase, 0)
        print('[{}] N12 {} {}/5（{:.0f}%） | 已用{:.0f}秒 | 当前阶段剩余估算中 | CPU4线程上限 | GPU不使用，显存不适用 | {}'.format(
            time.strftime('%H:%M:%S'), phase, index, 100*index/5, state['elapsed'], label), flush=True)
        if done or failed:
            rc = 0 if done else 1; print('[SUPV] FINAL rc='+str(rc), flush=True); return rc
        if not state['alive']:
            time.sleep(10); again = fetch()
            if again and again.get('status') == 'completed': print('[SUPV] FINAL rc=0', flush=True); return 0
            if again and not again['alive']: print('[SUPV] FINAL 准备进程未运行', flush=True); return 1
        time.sleep(60)


if __name__ == '__main__': raise SystemExit(main())
