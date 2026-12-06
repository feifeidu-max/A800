#!/usr/bin/env python3
"""Read only the admitted experiment processes, progress logs and scoring receipts."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import time

STAGE = Path('/chencen005/users/duqifei/hcis_fedfold_full_20261130_run01.k27jyP')
ROOM = re.compile(r'ROOMS (\d+)/(\d+).*?wall=([0-9.]+)s')


def load(path):
    try:
        return json.loads(path.read_bytes())
    except (OSError, ValueError):
        return None


def bounded_text(path, size=131072):
    try:
        with path.open('rb') as stream:
            stream.seek(max(0, path.stat().st_size - size))
            return stream.read().decode('utf-8', errors='replace')
    except OSError:
        return ''


def signature(path):
    try:
        stat = path.stat()
        return [stat.st_size, stat.st_mtime_ns]
    except OSError:
        return None


def process_identity(pid):
    try:
        os.kill(pid, 0)
        root = Path('/proc') / str(pid)
        raw = (root / 'stat').read_text()
        fields = raw[raw.rfind(')') + 2:].split()
        command = (root / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
        return {'alive': fields[0] != 'Z', 'start_ticks': fields[19],
                'uid': root.stat().st_uid, 'command': command}
    except (OSError, ValueError, IndexError):
        return {'alive': False}


def driver_state(binding):
    try:
        pid = int(Path(binding['pidfile']).read_text().strip())
    except (OSError, ValueError):
        return False, '监督 PID 文件不可读'
    current = process_identity(pid)
    if not current['alive']:
        return False, '驱动已退出'
    if (current['uid'] != binding['uid'] or current['start_ticks'] != binding['start_ticks']
            or binding['expected_command'] not in current['command']):
        return False, '驱动身份与接入记录不符'
    return True, ''


def stages():
    retry = []
    for reg in (3, 5):
        scope = 'dualteacher_sc200_k5_r%d' % reg
        retry.append({'label': 'r%d 重跑' % reg, 'scope': scope, 'job': 'full_' + scope + '_retry',
                      'evaluations': ['gpu5_retry_tail/' + scope + '_evaluation'], 'scenes': 312})
    retry.append({'label': 'r1 对齐查询', 'scope': 'dualteacher_sc200_k5_r1', 'job': 'r1_accel_gpu5',
                  'evaluations': ['gpu5_retry_tail/r1_101_evaluation'], 'scenes': 312})
    aligned = []
    for reg in range(2, 6):
        scope = 'dualteacher_sc200_k5_r%d' % reg
        aligned.append({'label': 'r%d 对齐查询' % reg, 'scope': scope, 'job': 'aligned101_' + scope,
                        'evaluations': ['gpu6_accel_supplement/' + scope + '_evaluation'], 'scenes': 312})
    hop = []
    for dataset in ('sc200', 'scpp'):
        for reg in range(1, 6):
            scope = 'hop3d_%s_k5_r%d' % (dataset, reg)
            hop.append({'label': '%s r%d' % ('SC200' if dataset == 'sc200' else 'SC++', reg),
                        'scope': scope, 'job': 'full_' + scope, 'scenes': 312 if dataset == 'sc200' else 50,
                        'evaluations': ['hop3d_resume_res57/' + scope + '_evaluation',
                                        'full_query_batch_res57/' + scope + '_evaluation']})
    return {
        'gpu5': {'label': '双教师 SC200 核验', 'gpu': 5, 'stages': retry,
                 'terminal': 'gpu5_retry_tail/completed.json'},
        'aligned': {'label': '双教师 SC200 对齐补跑', 'gpu': 6, 'stages': aligned,
                    'terminal': 'gpu6_accel_supplement/completed.json'},
        'hop3d': {'label': 'HOP3D 对照', 'gpu': 6, 'stages': hop,
                  'terminal': 'hop3d_resume_res57/completed.json'},
    }


def stage_status(spec, now):
    job = STAGE / spec['job']
    receipt = load(job / 'finished.json')
    launch = job / 'launch_identity.json'
    result = job / 'result'
    row_path = result / 'run_rows.jsonl'
    rows = []
    for line in bounded_text(row_path, 2 * 1024**2).splitlines():
        try:
            value = json.loads(line)
            if isinstance(value, dict) and isinstance(value.get('scene'), str):
                rows.append(value)
        except ValueError:
            pass
    matches = list(ROOM.finditer(bounded_text(job / 'worker.log')))
    done = max(len(rows), int(matches[-1].group(1)) if matches else 0)
    total = spec['scenes']
    elapsed = max(0, now - launch.stat().st_mtime) if launch.is_file() else None
    if receipt and isinstance(receipt.get('wall_seconds'), (int, float)):
        elapsed = receipt['wall_seconds']
    eta = None
    times = []
    for row in rows[-12:]:
        values = [row.get(k) for k in ('geometry_seconds', 'extract_seconds', 'readout_seconds')]
        if all(isinstance(v, (int, float)) and v >= 0 for v in values) and sum(values) > 0:
            times.append(sum(values))
    if done < total and len(times) >= 3:
        eta = (total - done) * sum(times) / len(times)
    elif done < total and len(matches) >= 2:
        delta = int(matches[-1].group(1)) - int(matches[-2].group(1))
        seconds = float(matches[-1].group(3)) - float(matches[-2].group(3))
        if delta > 0 and seconds > 0:
            eta = (total - done) * seconds / delta
    elif done >= 3 and matches:
        eta = max(0, total - done) * float(matches[-1].group(3)) / int(matches[-1].group(1))
    state = 'pending'
    phase = '尚未启动'
    reason = ''
    if launch.is_file():
        state, phase = 'running', '初始化' if done == 0 else '查询'
    if receipt is not None and receipt.get('exit_code') != 0:
        state, phase = 'failed', '异常'
        reason = '作业退出码 %s' % receipt.get('exit_code', '缺失')
    seal_path = result / 'prediction_seal.json'
    seal = load(seal_path)
    if state != 'failed' and seal is not None:
        if seal.get('status') != 'sealed' or seal.get('scope') != spec['scope']:
            state, phase, reason = 'failed', '异常', '预测封条状态或注册身份不符'
        elif len(seal.get('rows', [])) != total:
            state, phase, reason = 'failed', '异常', '预测场景数量不完整'
        else:
            done = total
            state, phase, eta = 'running', '独立评分／校验', None
            finished_path = job / 'finished.json'
            phase_start = finished_path.stat().st_mtime if finished_path.is_file() else seal_path.stat().st_mtime
            elapsed = max(0, now - phase_start)
            seal_sha = hashlib.sha256(seal_path.read_bytes()).hexdigest()
            for relative in spec['evaluations']:
                directory = STAGE / relative
                evaluation, evaluation_seal = load(directory / 'eval.json'), load(directory / 'evaluation_seal.json')
                if evaluation is None or evaluation_seal is None:
                    continue
                run = next((r for r in evaluation.get('runs', []) if r.get('scope') == spec['scope']), None)
                if (evaluation.get('status') in ('completed', 'complete')
                        and evaluation_seal.get('status') == 'sealed' and run
                        and run.get('prediction_seal_sha256') == seal_sha
                        and receipt is not None and receipt.get('exit_code') == 0):
                    state, phase, eta = 'done', '评分通过', 0
                    elapsed = receipt.get('wall_seconds')
                    break
                state, phase, reason = 'failed', '异常', '评分收据与预测封条不匹配'
    token = [spec['job'], state, phase, done, signature(row_path)]
    return {'label': spec['label'], 'job': spec['job'], 'state': state, 'phase': phase, 'done': done,
            'total': total, 'elapsed': elapsed, 'eta': eta, 'reason': reason, 'token': token}


def track_status(key, spec, binding, now):
    rows = [stage_status(item, now) for item in spec['stages']]
    complete = sum(row['state'] == 'done' for row in rows)
    running = next((row for row in rows if row['state'] == 'running'), None)
    failed = next((row for row in rows if row['state'] == 'failed'), None)
    live, live_reason = driver_state(binding)
    terminal_path = STAGE / spec['terminal']
    terminal = load(terminal_path)
    state = 'running' if live else 'failed'
    reason = ''
    if failed:
        state, reason = 'failed', failed['label'] + '：' + failed['reason']
    if terminal is not None:
        records = terminal.get('records', [])
        cutoff = any(r.get('action') == 'cutoff' for r in records)
        bad = any((r.get('predict_rc') not in (None, 0) or r.get('evaluation_rc') not in (None, 0)) for r in records)
        if terminal.get('status') in ('complete', 'completed') and complete == len(rows) and not cutoff and not bad:
            state = 'done'
        elif cutoff:
            state, reason = 'incomplete', '截止停跑，仍有未完成注册'
        elif terminal.get('status') == 'needs_review' or bad:
            state, reason = 'failed', '驱动报告异常或评分失败'
        elif not live:
            state, reason = 'incomplete', '终态文件存在，但完成证据未覆盖全部注册'
    elif not live:
        state, reason = 'failed', live_reason + '，未生成终态记录'
    if state == 'done':
        selected = rows[-1]
    else:
        selected = running or failed or next((row for row in rows if row['state'] != 'done'), rows[-1])
    if selected['state'] == 'pending' and live and state == 'running':
        state = 'waiting'
        selected = dict(selected, phase='等待前置任务／预检', elapsed=max(0, now - binding['started_at']), eta=None)
    elif complete == len(rows) and live and state == 'running':
        selected = dict(selected, phase='汇总／一致性校验', eta=None)
    token = [state, complete, selected['token'], signature(terminal_path)]
    return {'id': key, 'label': spec['label'], 'gpu': spec['gpu'], 'state': state, 'reason': reason,
            'complete': complete, 'total': len(rows), 'stage': selected, 'token': token, 'driver_alive': live}


def gpu_status():
    result = {}
    try:
        cp = subprocess.run(['nvidia-smi', '-i', '5,6',
                             '--query-gpu=index,utilization.gpu,memory.used,memory.total,memory.free',
                             '--format=csv,noheader,nounits'], capture_output=True, text=True, timeout=15, check=True)
        for line in cp.stdout.splitlines():
            fields = [part.strip() for part in line.split(',')]
            if len(fields) != 5:
                continue
            values = [int(part) if part.isdigit() else None for part in fields]
            result[str(values[0])] = dict(zip(('util', 'used', 'total', 'free'), values[1:]))
    except (OSError, subprocess.SubprocessError):
        pass
    return result


def bind_current():
    import pwd
    root = Path(__file__).resolve().parent
    uid = os.getuid()
    if pwd.getpwuid(uid).pw_name != 'duqifei' or root.parent != STAGE:
        raise SystemExit('只允许在新建的独立监督目录记录当前身份')
    wanted = {'gpu5': (3967909, 'drive_sc200_retry_gpu5.py'),
              'aligned': (int((STAGE / 'gpu6_accel_driver.pid').read_text()), 'drive_sc200_accel_supplement.py'),
              'hop3d': (int((STAGE / 'gpu6_hop3d_resume.pid').read_text()), 'run_hop3d_resume_57.py')}
    boot = time.time() - float(Path('/proc/uptime').read_text().split()[0])
    hz = os.sysconf('SC_CLK_TCK')
    records = {}
    for key, (pid, expected) in wanted.items():
        identity = process_identity(pid)
        if not identity['alive'] or identity['uid'] != uid or expected not in identity['command']:
            raise SystemExit('当前驱动身份未通过核对：' + key)
        pidfile = root / (key + '.pid')
        with pidfile.open('x') as stream:
            stream.write(str(pid) + '\n')
        records[key] = {'pidfile': str(pidfile), 'uid': uid, 'start_ticks': identity['start_ticks'],
                        'expected_command': expected, 'started_at': boot + int(identity['start_ticks']) / hz}
    with (root / 'bindings.json').open('x') as stream:
        json.dump(records, stream)
    print(json.dumps({'probe': str(Path(__file__).resolve()), 'tracks': list(records)}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--group', choices=('gpu5', 'gpu6'))
    parser.add_argument('--bind-current', action='store_true')
    args = parser.parse_args()
    if args.bind_current:
        return bind_current()
    if args.group is None:
        parser.error('--group is required for a read-only probe')
    bindings = load(Path(__file__).with_name('bindings.json'))
    if bindings is None:
        raise SystemExit('监督身份记录缺失')
    now = time.time()
    definitions = stages()
    keys = ('gpu5',) if args.group == 'gpu5' else ('aligned', 'hop3d')
    tracks = [track_status(key, definitions[key], bindings[key], now) for key in keys]
    print(json.dumps({'schema': 'hcis_readonly_supervision_standard_v1', 'time': now,
                      'tracks': tracks, 'gpu': gpu_status()}, ensure_ascii=True, allow_nan=False))


if __name__ == '__main__':
    main()
