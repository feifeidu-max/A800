#!/usr/bin/env python3
"""Collect one terminal probe without loading arrays or launching another stage."""
import argparse
import json
from pathlib import Path
import subprocess

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_feature_preprocess_parity_20261108'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--probe', type=int, choices=(1, 2), required=True)
    parser.add_argument('--attempt', type=int, default=1)
    parser.add_argument('--capture-json', type=Path, required=True)
    args = parser.parse_args()
    if args.attempt < 1 or args.capture_json.exists():
        raise ValueError('positive attempt and fresh capture required')
    code = '''import hashlib, json
from pathlib import Path
root = Path(ROOT_VALUE)
name = NAME_VALUE
out = root/'runs'/name
read = lambda p: json.loads(p.read_text(encoding='utf-8'))
sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
job, summary = read(root/'jobs'/(name+'.json')), read(out/'summary.json')
assert job['status'] == 'completed' and job['returncode'] == 0
assert summary['completed'] is True and summary['engineering_passed'] is True
seal_path = out/'probe_seal.json'
value = sha(seal_path)
assert job['probe_seal_sha256'] == summary['probe_seal_sha256'] == value
seal = read(seal_path)
assert seal['status'] == 'sealed' and seal['stage'] == 'parity' and seal['probe'] == PROBE_VALUE
assert seal['query_labels_read'] is False and isinstance(seal['parity_passed'], bool)
assert set(seal['files']) == {'source.npz','raw.npz','final.npz','input_identity.json','runtime.json','trace.json','cost.json'}
for member, expected in seal['files'].items():
    path = out/member
    assert path.is_file() and not path.is_symlink() and sha(path) == expected
trace = read(out/'trace.json')
assert sha(seal_path) == value
print(json.dumps(dict(probe=PROBE_VALUE, run_name=name, seal_sha256=value, sealed_member_count=7,
    parity_passed=seal['parity_passed'], summary=summary, job_elapsed_seconds=job.get('elapsed_seconds'),
    reference=trace['reference'], cpu_gpu_score_max_abs=trace['cpu_gpu_first16_score_max_abs'],
    invalid_feature_count=trace['invalid_feature_count'], fragments=len(trace['fragments']),
    model_before=trace['model_before'], model_after=trace['model_after'],
    geometry_unchanged=trace['geometry_before']==trace['geometry_after'], query_labels_read=False), ensure_ascii=False))
'''.replace('ROOT_VALUE', repr(ROOT)).replace('NAME_VALUE', repr('probe{}_attempt{}'.format(args.probe, args.attempt))).replace('PROBE_VALUE', repr(args.probe))
    result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', 'a800',
                             '/usr/bin/python3.10 -I -B -'], input=code, text=True, encoding='utf-8',
                            capture_output=True, timeout=45)
    args.capture_json.parent.mkdir(parents=True, exist_ok=True)
    with args.capture_json.open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(dict(returncode=result.returncode, stdout=result.stdout, stderr=result.stderr), stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(result.stdout, end='')
    if result.stderr:
        print(result.stderr, end='')
    if result.returncode:
        raise SystemExit(result.returncode)


if __name__ == '__main__':
    main()
