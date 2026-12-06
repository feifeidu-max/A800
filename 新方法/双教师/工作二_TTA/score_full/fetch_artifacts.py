#!/usr/bin/env python3
"""Retrieve complete full-run artifacts into a new directory and verify each SHA."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shlex
import subprocess
import tarfile

REMOTE = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_score_full_20261108'
LOCAL = Path(__file__).resolve().parent.parent / '实验记录' / '20261108_score_full'
SEALS = {'full_seed20261106_attempt1': '4dd3faf4302d65e838e77b86dbcdb844275fed5cdf4b6ab059bd3261908e4d12',
         'full_seed20261107_attempt1': '1aaab72622c922823c25c70fe495d43969dea94a95df9151cd6cba949bc75339',
         'evaluate_attempt1': '9d179d3f442cb7c7764339ed6e85b0a640923185e08f963b8f183dccc101cc18'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('run', choices=tuple(SEALS))
    args = parser.parse_args()
    folder = LOCAL / (args.run + '_fetch1')
    if folder.exists():
        raise ValueError('fresh download directory required')
    folder.mkdir(parents=True, exist_ok=False)
    bundle = folder / 'bundle.tar.gz'
    command = 'tar -czf - -C ' + shlex.quote(REMOTE + '/runs/' + args.run) + ' .'
    with bundle.open('xb') as stream:
        result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', 'a800', command],
                                stdout=stream, stderr=subprocess.PIPE, timeout=120)
    if result.returncode:
        (folder / 'transport_error.txt').write_bytes(result.stderr)
        raise RuntimeError('artifact transport failed; remote run retained')
    seal_name = 'evaluation_seal.json' if args.run.startswith('evaluate') else 'prediction_seal.json'
    with tarfile.open(bundle, 'r:gz') as archive:
        files = {}
        for member in archive.getmembers():
            if member.isdir() and member.name in ('.', './'):
                continue
            name = member.name[2:] if member.name.startswith('./') else member.name
            if not member.isfile() or not re.fullmatch(r'[A-Za-z0-9_.-]+', name) or name in files or member.size > 200_000_000:
                raise ValueError('unsafe artifact member')
            files[name] = member
        if sum(member.size for member in files.values()) > 2_000_000_000:
            raise ValueError('artifact size exceeds fixed bound')
        raw = archive.extractfile(files[seal_name]).read()
        if hashlib.sha256(raw).hexdigest() != SEALS[args.run]:
            raise ValueError('result seal differs from completed run')
        seal = json.loads(raw)
        mutable = {'summary.json'} if args.run.startswith('evaluate') else {'summary.json', 'run.json', 'progress.json'}
        if set(files) != set(seal['files']) | mutable | {seal_name}:
            raise ValueError('artifact inventory mismatch')
        target = folder / 'artifacts'
        target.mkdir(exist_ok=False)
        for name, member in files.items():
            data = archive.extractfile(member).read()
            if name in seal['files'] and hashlib.sha256(data).hexdigest() != seal['files'][name]:
                raise ValueError('sealed member SHA mismatch: ' + name)
            (target / name).write_bytes(data)
    info = dict(run=args.run, seal_sha256=SEALS[args.run], sealed_members_verified=len(seal['files']),
                probability_arrays_saved=False, query_gt_read=False, restarted_remote_experiment=False)
    (folder / 'download.json').write_text(json.dumps(info, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(info, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
