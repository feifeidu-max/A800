"""Read-only compact stage telemetry. Never loads models, labels or CUDA."""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import re
import subprocess
import time


def read_json(path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding='utf-8'))
    except (FileNotFoundError, NotADirectoryError, json.JSONDecodeError):
        return {} if default is None else default


def option(argv, name):
    return argv[argv.index(name) + 1] if name in argv else None


def log_events(path):
    if not path.exists():
        return [], [], None
    with path.open('rb') as handle:
        handle.seek(max(0, path.stat().st_size - 262144))
        lines = handle.read().decode('utf-8', errors='replace').splitlines()
    events = []
    for line in lines:
        if line.startswith('{'):
            try:
                event = json.loads(line)
                if isinstance(event, dict) and 'stage' in event:
                    events.append(event)
            except json.JSONDecodeError:
                pass
        elif line.startswith('[score] ') or line.startswith('[score-registry] '):
            match = re.match(r'\[score(?:-registry)?\] (\d+)/(\d+)', line)
            if match:
                events.append(dict(stage='score', completed=int(match.group(1)), total=int(match.group(2))))
    return events, lines[-8:], max(0., time.time() - path.stat().st_mtime)


def cache_progress(manifest, events, elapsed):
    entries = manifest.get('entries', [])
    total = manifest.get('budget', {}).get('entries', 90)
    completed = len(entries)
    last = events[-1] if events else {}
    fragment = None
    if last.get('stage') == 'support_fragments' and completed < total:
        # The manifest can commit just after the log tail was read: discard a
        # fragment event belonging to the already committed chunk.
        completed_logs = [e for e in events if e.get('stage') == 'support_cache']
        logged = completed_logs[-1]['entry'] if completed_logs else 0
        if logged == completed:
            fragment = {'done': last['completed'], 'total': last['total']}
    fraction = fragment['done'] / max(fragment['total'], 1) if fragment else 0.
    durations = [e.get('statistics', {}).get('elapsed_seconds') for e in entries[-20:]]
    durations = [float(x) for x in durations if isinstance(x, (int, float)) and x > 0]
    mean = sum(durations)/len(durations) if durations else None
    eta = max(0., total - completed - fraction) * mean if mean is not None else None
    return dict(label='支持缓存', done=completed, total=total, unit='块', fragment=fragment,
                active=completed + 1 if completed < total else None, eta_seconds=eta,
                eta_basis='最近至多20个支持块的平均耗时', mean_unit_seconds=mean)


def train_progress(manifest, events, elapsed):
    runs = manifest.get('runs', [])
    completed = sum(r.get('steps', 0) for r in runs)
    last = next((e for e in reversed(events) if e.get('stage') == 'head_training'), {})
    ids = {(r.get('seed'), r.get('arm')) for r in runs}
    current = last.get('step', 0) if (last.get('seed'), last.get('arm')) not in ids else 0
    done = completed + current
    eta = elapsed / done * max(0, 3600-done) if done else None
    return dict(label='新类头训练', done=done, total=3600, unit='步', eta_seconds=eta,
                detail=('%s / 种子%s / %s步' % (last['arm'], last['seed'], last['step'])) if last else '',
                eta_basis='当前阶段已完成步数与实际用时')


def query_progress(manifest, events, elapsed):
    done = len(manifest.get('scenes', []))
    start = next((e for e in reversed(events) if e.get('stage') in ('query_scene_start', 'scene_start')), {})
    last = next((e for e in reversed(events) if e.get('stage') in ('query_fragment', 'registry_query')), {})
    fraction = 0.
    fragment = None
    if start.get('scene_index', 0) > done and last.get('scene') == start.get('scene'):
        fragment = {'done': last['fragment'], 'total': last['fragments']}
        fraction = fragment['done']/max(fragment['total'], 1)
    effective = done + fraction
    eta = elapsed / effective * max(0., 50-effective) if effective else None
    return dict(label='场景预测', done=done, total=50, unit='场景', fragment=fragment,
                eta_seconds=eta, eta_basis='已完成场景及当前片段比例的实际用时')


def gpu_status():
    try:
        text = subprocess.check_output(['nvidia-smi', '-i', '7',
            '--query-gpu=utilization.gpu,memory.used,memory.total,memory.free',
            '--format=csv,noheader,nounits'], text=True, timeout=12)
        fields = [float(x.strip()) for x in text.strip().split(',')]
        return dict(index=7, utilization_percent=fields[0], used_mib=fields[1],
                    total_mib=fields[2], free_mib=fields[3], scope='whole_gpu')
    except (OSError, ValueError, subprocess.SubprocessError):
        return dict(index=7, unavailable=True)


def probe(stage):
    now = time.time()
    status = read_json(stage / 'status.json', {'status': 'starting'})
    request = read_json(stage / 'request.json')
    argv = request.get('argv', [])
    pid = status.get('worker_pid')
    alive = False
    if pid:
        try:
            command = Path('/proc/%d/cmdline' % pid).read_bytes()
            alive = b'stage_worker.py' in command and str(stage).encode() in command
        except (FileNotFoundError, PermissionError):
            pass
    events, lines, age = log_events(stage / 'stdout.log')
    elapsed = max(0., status.get('finished_unix', now) - status.get('started_unix', now))
    output = option(argv, '--output') or option(argv, '--out')
    manifest = read_json(Path(output) / ('training_summary.json' if any('run_head_training.py' in v for v in argv)
                                        else 'manifest.json')) if output else {}
    if any('build_trial_caches.py' in v for v in argv):
        current = read_json(Path(output) / 'progress.json') if output else {}
        progress = dict(label='十组支持缓存', done=current.get('completed_unique_pairs', 0),
            total=current.get('total_unique_pairs', 496), unit='条', eta_seconds=current.get('eta_seconds'),
            detail='实验组 %d/10 / %s' % (current.get('completed_experiments', 0), current.get('active_experiment') or '收尾'))
    elif any('build_support_cache.py' in v for v in argv):
        progress = cache_progress(manifest, events, elapsed)
    elif any('run_head_training.py' in v for v in argv):
        progress = train_progress(manifest, events, elapsed)
    elif any('train_registered_trials.py' in v for v in argv):
        current = read_json(Path(output) / 'progress.json') if output else {}
        active = current.get('active') or {}
        progress = dict(label='固定配置训练', done=current.get('completed', 0), total=current.get('total', 60),
            unit='模型', eta_seconds=current.get('eta_seconds'),
            detail='%s / %s步' % (active.get('id', '收尾'), current.get('active_step', 0)))
    elif any('run_query_predictions.py' in v or 'run_frozen_head_predictions.py' in v for v in argv):
        progress = query_progress(manifest, events, elapsed)
    elif any('run_development.py' in v or 'run_linear_development.py' in v for v in argv):
        current = read_json(Path(output) / 'progress.json') if output else {}
        active = current.get('active') or {}
        detail = '%s / 折%s / 种子%s / %s步' % (active.get('candidate', ''), active.get('fold_id', ''),
                    active.get('seed', ''), current.get('active_step') or 0) if active else ''
        progress = dict(label='支持内部开发', done=current.get('completed', 0),
            total=current.get('total', 48), unit='组', eta_seconds=current.get('eta_seconds'), detail=detail)
    elif any('support_diagnostics.py' in v for v in argv):
        last = next((e for e in reversed(events) if e.get('stage') == 'support_diagnostics'), {})
        done = last.get('completed', 0)
        progress = dict(label='支持分数诊断', done=done, total=90, unit='块',
                        eta_seconds=(elapsed/done*(90-done)) if done else None)
    elif any('run_fixed_multiscene_probe.py' in v for v in argv):
        current = read_json(Path(output) / 'multiscene_probe.json') if output else {}
        references = current.get('formal_reference', {}).get('first_three', [])
        total = sum(row.get('fragment_count', 0) for row in references) or None
        complete = current.get('scenes', [])
        done = sum(row.get('fragments', 0) for row in complete)
        last = next((e for e in reversed(events) if e.get('stage') == 'fixed_multiscene_fragment'), {})
        fragment = None
        if last and last.get('scene_index') == len(complete):
            fragment = dict(done=last['completed'], total=last['total'])
            done += last['completed']
        progress = dict(label='固定算法三场景验证', done=done, total=total, unit='片段', fragment=fragment,
            eta_seconds=elapsed / done * max(0, total-done) if done and total else None,
            detail='%d/3场景完成 / 每片段两次源前向' % len(complete))
    elif any('diagnose_single_model_replay.py' in v for v in argv):
        current = read_json(Path(output) / 'diagnostic.json') if output else {}
        last = next((e for e in reversed(events) if e.get('stage') == 'diagnose_fragment'), {})
        done = current.get('completed_fragments', last.get('fragment', 0))
        total = current.get('fragments_expected', last.get('total', 53))
        progress = dict(label='首场景数值诊断', done=done, total=total, unit='片段',
            eta_seconds=elapsed/done * max(0, total-done) if done else None,
            detail=current.get('outcome') or '同特征三路与重复源前向')
    elif any('benchmark_single_model.py' in v for v in argv):
        complete = [e for e in events if e.get('stage') == 'single_model_cost']
        done = complete[-1].get('completed', 0) if complete else 0
        start = next((e for e in reversed(events) if e.get('stage') == 'single_model_cost_start'), {})
        last = next((e for e in reversed(events) if e.get('stage') == 'registry_query'), {})
        fragment, fraction = None, 0.
        if start.get('scene_index', 0) > done and last.get('scene') == start.get('scene'):
            fragment = dict(done=last['fragment'], total=last['fragments'])
            fraction = fragment['done'] / max(fragment['total'], 1)
        effective = done + fraction
        progress = dict(label='单模型部署成本', done=done, total=3, unit='场景', fragment=fragment,
            eta_seconds=elapsed / effective * max(0., 3-effective) if effective else None,
            detail=option(argv, '--model-id') or '')
    elif any('score_predictions.py' in v or 'score_frozen_heads.py' in v for v in argv):
        last = next((e for e in reversed(events) if e.get('stage') == 'score'), {})
        done = last.get('completed', 0)
        progress = dict(label='独立计分', done=done, total=50, unit='场景',
                        eta_seconds=(elapsed/done * (50-done)) if done else None,
                        detail='预测完整性预检' if not done else '')
    else:
        progress = dict(label='阶段验收', done=None, total=None, eta_seconds=None)
    if status.get('status') == 'completed':
        progress['eta_seconds'] = 0.
    errors = [s.strip() for s in lines if ('Error:' in s or 'Exception:' in s or 'Traceback' in s)]
    return dict(status=status.get('status'), returncode=status.get('returncode'), alive=alive,
                worker_pid=pid, sampled_unix=now, elapsed_seconds=elapsed, log_age_seconds=age,
                progress=progress, gpu=gpu_status(), error=errors[-1][:400] if errors else None,
                stage_dir=str(stage))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--stage-dir', required=True)
    args = parser.parse_args()
    print(json.dumps(probe(Path(args.stage_dir).resolve()), ensure_ascii=False))


if __name__ == '__main__':
    main()
