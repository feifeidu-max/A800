#!/usr/bin/env python3
"""Read one completed full-validation stage without accessing query targets."""
import argparse
import re
import subprocess

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_feature_preprocess_full_20261108'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-name', required=True)
    args = parser.parse_args()
    if re.fullmatch(r'(?:(?:smoke|full)_seed2026110[67]|evaluate(?:_seed20261106)?)_attempt[1-9][0-9]*', args.run_name) is None:
        raise ValueError('unexpected owned run name')
    code = '''import hashlib, json
from pathlib import Path
root = Path(ROOT_VALUE)
name = NAME_VALUE
out = root / 'runs' / name
def read(path):
    return json.loads(path.read_text(encoding='utf-8'))
summary = read(out / 'summary.json')
job = read(root / 'jobs' / (name + '.json'))
assert job['status'] == 'completed' and job['returncode'] == 0
assert summary['completed'] is True and summary['engineering_passed'] is True
filename = 'evaluation_seal.json' if name.startswith('evaluate_') else 'prediction_seal.json'
seal_path = out / filename
seal_sha = hashlib.sha256(seal_path.read_bytes()).hexdigest()
assert summary[filename.replace('.json', '_sha256')] == job[filename.replace('.json', '_sha256')] == seal_sha
seal = read(seal_path)
result = dict(run_name=name, seal_sha256=seal_sha, sealed_members=len(seal['files']), summary=summary,
              job_elapsed_seconds=job.get('elapsed_seconds'))
if name.startswith('evaluate_'):
    value = read(out / 'evaluation.json')
    result['mean_metrics'] = value['mean_metrics']
    result['by_seed'] = {s: {b: {k: a['metrics'][k] for k in ('base_iou','novel_iou','hm','accuracy')}
                            for b, a in r['aggregate'].items()} for s, r in value['by_seed'].items()}
print(json.dumps(result, ensure_ascii=False))
'''.replace('ROOT_VALUE', repr(ROOT)).replace('NAME_VALUE', repr(args.run_name))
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
