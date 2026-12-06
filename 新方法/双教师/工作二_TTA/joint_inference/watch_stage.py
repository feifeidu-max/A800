#!/usr/bin/env python
from __future__ import annotations
import argparse
import json
from pathlib import Path
import time

ROOT = Path('/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_joint_20261106/runs')


def inspect(stage):
    job = ROOT / 'jobs' / (stage + '.json')
    state = json.loads(job.read_text()) if job.exists() else dict(status='not_started')
    result = dict(state)
    if stage == 'bank':
        build = ROOT / 'bank_k5r1' / 'build_state.json'
        if build.exists():
            content = json.loads(build.read_text())
            done = content.get('completed', {})
            durations = [v['metadata']['timings']['total_s'] for v in done.values()]
            result.update(completed_scenes=len(done), completed_extract_seconds=sum(durations),
                          mean_extract_seconds=sum(durations) / max(len(durations), 1),
                          recent_scenes=list(done)[-3:])
    else:
        progress = ROOT / stage / 'progress.json'
        if progress.exists():
            result['progress'] = json.loads(progress.read_text())
    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('stage')
    ap.add_argument('--wait', action='store_true')
    ap.add_argument('--max-seconds', type=int, default=86400)
    args = ap.parse_args()
    start = time.time()
    previous = None
    while True:
        state = inspect(args.stage)
        digest = (state.get('status'), state.get('completed_scenes'),
                  str(state.get('progress')))
        if previous != digest:
            print(json.dumps(state, ensure_ascii=False), flush=True)
            previous = digest
        if not args.wait or state.get('status') in ('completed', 'failed'):
            raise SystemExit(0 if state.get('status') != 'failed' else 1)
        if time.time() - start > args.max_seconds:
            raise SystemExit(2)
        time.sleep(15)


if __name__ == '__main__':
    main()
