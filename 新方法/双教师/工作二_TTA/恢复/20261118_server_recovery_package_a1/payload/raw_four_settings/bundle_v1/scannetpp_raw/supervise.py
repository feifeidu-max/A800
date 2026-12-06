"""Read-only remote stage supervision; it never submits another stage."""
import argparse
import json
from pathlib import Path
import subprocess
import time

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_raw_four_settings_20261109'


def snapshot(names):
    code = '''import json,os,subprocess
from pathlib import Path
root=Path(ROOT_VALUE)
rows=[]
for name in NAMES_VALUE:
    job=root/'jobs'/name
    statepath=job/'state.json'
    state=json.loads(statepath.read_text()) if statepath.is_file() else {'status':'initializing'}
    submitted=json.loads((job/'submitted.json').read_text())
    pid=state.get('driver_pid',submitted['pid'])
    try: os.kill(pid,0); alive=True
    except ProcessLookupError: alive=False
    progress=root/'runs'/name/'progress.json'
    detail=json.loads(progress.read_text()) if progress.is_file() else {}
    row=dict(name=name,state=state,progress=detail,alive=alive)
    gpu=state.get('gpu')
    if gpu is not None:
        command=['nvidia-smi','-i',str(gpu),'--query-gpu=utilization.gpu,memory.used,memory.total,memory.free','--format=csv,noheader,nounits']
        result=subprocess.run(command,capture_output=True,text=True,timeout=8)
        if result.returncode==0: row['gpu']=[int(v.strip()) for v in result.stdout.strip().split(',')]
    rows.append(row)
print(json.dumps(rows))
'''.replace('ROOT_VALUE', repr(ROOT)).replace('NAMES_VALUE', repr(names))
    result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', 'a800', '/usr/bin/python3.10 -I -B -'],
                            input=code, encoding='utf-8', text=True, capture_output=True, timeout=40)
    if result.returncode:
        raise ConnectionError('SSH read-only probe unavailable')
    return json.loads(result.stdout)


def duration(seconds):
    return '%d分%02d秒' % (int(seconds)//60, int(seconds)%60)


def display(row):
    progress, state = row['progress'], row['state']
    done, total = progress.get('complete', 0), progress.get('total', 0)
    elapsed = progress.get('elapsed', state.get('elapsed_seconds', 0))
    portion = '%d/%d（%.1f%%）' % (done, total, done / total * 100) if total else '初始化'
    eta = '约' + duration(elapsed * (total-done) / done) if done and total > done else ('0分00秒' if total and done == total else '估算中')
    resources = 'GPU资源未取得'
    if 'gpu' in row:
        util, used, capacity, free = row['gpu']
        resources = 'GPU%d %d%% | 整卡显存 %.2f/%.2f GiB（%.1f%%），余 %.2f GiB' % (state['gpu'], util, used/1024, capacity/1024, used/capacity*100, free/1024)
    elif state.get('gpu') is None:
        resources = 'CPU4'
    label = {'smoke':'源预检', 'support':'支持建库', 'select':'支持选参', 'query':'完整预测', 'evaluate':'独立评价'}.get(state.get('stage'), '初始化')
    status = {'complete':'完成', 'failed':'异常', 'running':'运行', 'initializing':'初始化'}.get(state['status'], state['status'])
    message = '[%s] %s %s %s | 已用 %s | 剩余%s | %s | %s' % (time.strftime('%H:%M:%S'), row['name'].split('_s')[0], label, portion, duration(elapsed), eta, resources, status)
    if state.get('error'):
        message += '：' + state['error'][:180]
    print(message, flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--job', action='append', required=True)
    parser.add_argument('--once', action='store_true')
    args = parser.parse_args()
    while True:
        try:
            rows = snapshot(args.job)
        except (ConnectionError, subprocess.TimeoutExpired):
            print('[%s] 只读监督连接暂不可用，60秒后重入' % time.strftime('%H:%M:%S'), flush=True)
            if args.once:
                return 255
            time.sleep(60)
            continue
        for row in rows:
            display(row)
        if any(row['state']['status'] == 'failed' or (not row['alive'] and row['state']['status'] != 'complete') for row in rows):
            return 1
        if all(row['state']['status'] == 'complete' for row in rows):
            return 0
        if args.once:
            return 42
        time.sleep(60)


if __name__ == '__main__':
    raise SystemExit(main())
