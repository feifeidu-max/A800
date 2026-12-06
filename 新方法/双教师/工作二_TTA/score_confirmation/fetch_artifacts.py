#!/usr/bin/env python3
"""Fetch only small sealed confirmation artifacts; leave full probabilities remote."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

REMOTE = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_score_confirmation_20261108'
LOCAL = Path(__file__).resolve().parent.parent / '实验记录' / '20261108_score_confirmation'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=('full', 'evaluate'))
    args = parser.parse_args()
    prediction = args.kind == 'full'
    folder = args.kind + '_attempt1'
    seal_name = 'prediction_seal.json' if prediction else 'evaluation_seal.json'
    remote = REMOTE + '/runs/' + folder
    target = LOCAL / folder
    if target.exists():
        raise ValueError('fresh local artifact directory required')
    raw = subprocess.check_output(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', 'a800',
        '/usr/bin/python3.10 -I -B -c "from pathlib import Path; import sys; sys.stdout.buffer.write(Path(\''
        + remote + '/' + seal_name + '\').read_bytes())"'], timeout=30)
    seal = json.loads(raw)
    if seal.get('schema_version') != 1 or seal.get('status') != 'sealed':
        raise ValueError('complete seal required')
    members = seal['files']
    if any(not re.fullmatch(r'[A-Za-z0-9_.-]+', name) for name in members):
        raise ValueError('unsafe sealed member name')
    omitted = [name for name in members if prediction and name.startswith('probabilities_')]
    names = [name for name in members if name not in omitted]
    target.mkdir(parents=True, exist_ok=False)
    (target / seal_name).write_bytes(raw)
    names.append('summary.json')
    env = os.environ.copy()
    env['MSYS_NO_PATHCONV'] = '1'
    for start in range(0, len(names), 25):
        group = names[start:start + 25]
        subprocess.run(['scp'] + ['a800:' + remote + '/' + name for name in group] + [str(target)],
                       check=True, env=env, timeout=90)
    checked = {}
    for name, expected in members.items():
        if name in omitted:
            continue
        actual = hashlib.sha256((target / name).read_bytes()).hexdigest()
        if actual != expected:
            raise ValueError('download SHA mismatch: ' + name)
        checked[name] = actual
    info = dict(kind=args.kind, local_sealed_members_verified=len(checked),
                remote_sealed_member_count=len(members), omitted_probability_files=omitted,
                seal_sha256=hashlib.sha256(raw).hexdigest(), members=checked)
    with (LOCAL / (folder + '_download.json')).open('x', encoding='utf-8') as stream:
        json.dump(info, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    if prediction:
        jobs = LOCAL / 'jobs'
        jobs.mkdir(exist_ok=False)
        subprocess.run(['scp'] + ['a800:' + REMOTE + '/jobs/full_attempt1' + suffix for suffix in
                       ('.json', '.launch.json', '.submitted.json')] + [str(jobs)],
                       check=True, env=env, timeout=30)
    print(json.dumps({key: value for key, value in info.items() if key != 'members'}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
