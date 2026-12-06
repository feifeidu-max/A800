#!/usr/bin/env python3
"""Read one completed owned stage, without launching or evaluating anything."""
import argparse
import json
import subprocess

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_shrinkage_discriminant_20261109'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=('select', 'smoke', 'dev12', 'dev24', 'evaluate12', 'evaluate24'))
    parser.add_argument('--attempt', type=int, default=1)
    args = parser.parse_args()
    if args.attempt < 1:
        raise ValueError('positive attempt required')
    code = '''import hashlib, json
from pathlib import Path
root = Path(ROOT_VALUE)
stage = STAGE_VALUE
name = stage + '_attempt' + str(ATTEMPT_VALUE)
out = root / 'runs' / name
def read(path):
    return json.loads(path.read_text(encoding='utf-8'))
summary = read(out / 'summary.json')
job = read(root / 'jobs' / (name + '.json'))
assert job['status'] == 'completed' and job['returncode'] == 0
assert summary['completed'] is True and summary['engineering_passed'] is True
filename = 'selection_seal.json' if stage == 'select' else 'evaluation_seal.json' if stage.startswith('evaluate') else 'prediction_seal.json'
seal_path = out / filename
seal_sha = hashlib.sha256(seal_path.read_bytes()).hexdigest()
assert summary[filename.replace('.json', '_sha256')] == job[filename.replace('.json', '_sha256')] == seal_sha
seal = read(seal_path)
result = dict(stage=stage, seal_sha256=seal_sha, sealed_members=len(seal['files']), summary=summary, job_elapsed_seconds=job.get('elapsed_seconds'))
if stage == 'select':
    value = read(out / 'selection.json')
    result['winner'] = value['winner']
    result['variants'] = {v: {k: value['variants'][v][k] for k in ('alpha', 'lambda_rel', 'rho', 'temperature', 'baseline_nll', 'selected_nll', 'improvement') if k in value['variants'][v]} for v in ('raw', 'shrinkage', 'isotropic')}
if stage.startswith('evaluate'):
    value = read(out / 'evaluation.json')
    result['aggregate'] = {b: dict(metrics={k: item['metrics'][k] for k in ('base_iou','novel_iou','hm','accuracy')}, delta_pp_vs_original_linear=item['delta_pp_vs_original_linear']) for b, item in value['aggregate'].items()}
print(json.dumps(result, ensure_ascii=False))
'''.replace('ROOT_VALUE', repr(ROOT)).replace('STAGE_VALUE', repr(args.stage)).replace('ATTEMPT_VALUE', repr(args.attempt))
    result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', 'a800',
                             '/usr/bin/python3.10 -I -B -'], input=code, text=True,
                            encoding='utf-8', capture_output=True, timeout=45)
    print(result.stdout, end='')
    if result.stderr:
        print(result.stderr, end='')
    if result.returncode:
        raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
