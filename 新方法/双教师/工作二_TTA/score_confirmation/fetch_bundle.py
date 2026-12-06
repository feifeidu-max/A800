#!/usr/bin/env python3
"""Retrieve a sealed result using one SSH stream, with bounded transport retries."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import re
import shlex
import subprocess
import tarfile
import time

REMOTE = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_score_confirmation_20261108'
LOCAL = Path(__file__).resolve().parent.parent / '实验记录' / '20261108_score_confirmation'


def fetch(kind, suffix):
    stage = kind + '_attempt1'
    out = LOCAL / (stage + suffix)
    if out.exists():
        raise ValueError('fresh retrieval directory required: ' + str(out))
    out.mkdir(parents=True, exist_ok=False)
    seal_name = 'prediction_seal.json' if kind == 'full' else 'evaluation_seal.json'
    if kind == 'evaluate':
        names = ['evaluation.json', 'confusion.npz', seal_name, 'summary.json']
    else:
        baseline_seal = LOCAL / 'full_attempt1' / seal_name
        seal = json.loads(baseline_seal.read_text(encoding='utf-8'))
        names = [name for name in seal['files'] if not name.startswith('probabilities_')]
        names += [seal_name, 'summary.json']
    if any(not re.fullmatch(r'[A-Za-z0-9_.-]+', name) for name in names):
        raise ValueError('unsafe remote archive member')
    command = 'tar -czf - -C ' + shlex.quote(REMOTE + '/runs/' + stage) + ' ' + ' '.join(shlex.quote(name) for name in names)
    transport = out / 'bundle.tar.gz'
    for attempt in range(1, 11):
        with transport.open('wb') as stream:
            result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', 'a800', command],
                                    stdout=stream, stderr=subprocess.PIPE, timeout=120)
        if result.returncode == 0:
            break
        print('[回传] SSH连接未恢复，重试{}/10；60秒后再连'.format(attempt), flush=True)
        (out / ('transport_error_' + str(attempt) + '.txt')).write_bytes(result.stderr)
        if attempt == 10:
            raise RuntimeError('transport retries exhausted; remote experiment retained')
        time.sleep(60)
    with tarfile.open(transport, 'r:gz') as bundle:
        members = bundle.getmembers()
        names = [x.name for x in members]
        if len(names) != len(set(names)) or any(not x.isfile() or not re.fullmatch(r'[A-Za-z0-9_.-]+', x.name)
                or x.size > 100_000_000 for x in members) or sum(x.size for x in members) > 200_000_000:
            raise ValueError('unsafe artifact archive')
        raw = bundle.extractfile(seal_name).read()
        seal = json.loads(raw)
        selected = {name: digest for name, digest in seal['files'].items() if not name.startswith('probabilities_')}
        if set(names) != set(selected) | {seal_name, 'summary.json'}:
            raise ValueError('archive inventory mismatch')
        extracted = out / 'artifacts'
        extracted.mkdir(exist_ok=False)
        for name in names:
            data = bundle.extractfile(name).read()
            if name in selected and hashlib.sha256(data).hexdigest() != selected[name]:
                raise ValueError('artifact SHA mismatch: ' + name)
            (extracted / name).write_bytes(data)
    info = dict(stage=stage, seal_sha256=hashlib.sha256(raw).hexdigest(),
                local_sealed_members_verified=len(selected), remote_sealed_member_count=len(seal['files']),
                full_probabilities_local=False if kind == 'full' else None,
                query_gt_read_by_fetch=False, remote_experiment_restarted=False)
    (out / 'download.json').write_text(json.dumps(info, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('[回传] ' + json.dumps(info, ensure_ascii=False), flush=True)
    if kind == 'evaluate':
        e = json.loads((extracted / 'evaluation.json').read_text(encoding='utf-8'))
        print(json.dumps({'summary':json.loads((extracted / 'summary.json').read_text(encoding='utf-8')),
                          'aggregate':e['aggregate'], 'target_present':e['target_present']}, ensure_ascii=False), flush=True)
    return extracted


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('kind', choices=('full', 'evaluate'))
    parser.add_argument('--suffix', default='_fetch2')
    args = parser.parse_args()
    fetch(args.kind, args.suffix)


if __name__ == '__main__':
    main()
