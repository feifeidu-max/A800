#!/usr/bin/env python3
"""Read one completed owned cost arm without evaluating targets or launching work."""
import argparse
import subprocess

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_feature_preprocess_cost_20261108'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arm', required=True, choices=('source_with_features', 'raw', 'cl2'))
    parser.add_argument('--round', required=True, type=int, choices=(1, 2))
    parser.add_argument('--attempt', type=int, default=1)
    args = parser.parse_args()
    if args.attempt < 1:
        raise ValueError('positive attempt required')
    name = 'cost_round{}_{}_attempt{}'.format(args.round, args.arm, args.attempt)
    code = '''import hashlib, json
from pathlib import Path
root = Path(ROOT_VALUE)
name = NAME_VALUE
def read(path):
    return json.loads(path.read_text(encoding='utf-8'))
out = root / 'runs' / name
job = read(root / 'jobs' / (name + '.json'))
summary = read(out / 'summary.json')
assert job['status'] == 'completed' and job['returncode'] == 0
assert summary['completed'] is True and summary['engineering_passed'] is True
seal_path = out / 'cost_seal.json'
seal_sha = hashlib.sha256(seal_path.read_bytes()).hexdigest()
assert summary['cost_seal_sha256'] == job['cost_seal_sha256'] == seal_sha
seal = read(seal_path)
cost = read(out / 'cost.json')
print(json.dumps(dict(run_name=name, seal_sha256=seal_sha, sealed_members=len(seal['files']), summary=summary,
                      online_seconds=sum(x['online_wall_seconds'] for x in cost['scenes']),
                      scene_cost=cost['scenes'], elapsed_before_seal_seconds=cost.get('elapsed_before_seal_seconds')), ensure_ascii=False))
'''.replace('ROOT_VALUE', repr(ROOT)).replace('NAME_VALUE', repr(name))
    result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', 'a800',
                             '/usr/bin/python3.10 -I -B -'], input=code, text=True, encoding='utf-8', capture_output=True, timeout=45)
    print(result.stdout, end='')
    if result.stderr:
        print(result.stderr, end='')
    if result.returncode:
        raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
