#!/usr/bin/env python3
"""Fetch one completed registration 3-5 stage with an explicit external seal root."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_regis345_validation_20261108'
SEALS = {'support': 'support_seal.json', 'select': 'selection_seal.json',
         'prediction': 'prediction_seal.json', 'evaluation': 'evaluation_seal.json'}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--regis', required=True, type=int, choices=(3, 4, 5))
    parser.add_argument('--kind', required=True, choices=tuple(SEALS))
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--seal-sha256', required=True)
    parser.add_argument('--out-dir', required=True)
    args = parser.parse_args()
    need(re.fullmatch(r'regis{}_[A-Za-z0-9_-]+'.format(args.regis), args.run_name) is not None, 'invalid run name')
    need(re.fullmatch(r'[0-9a-f]{64}', args.seal_sha256) is not None, 'explicit seal SHA required')
    out = Path(args.out_dir).absolute()
    need(not out.exists(), 'fresh archive directory required')
    out.mkdir(parents=True, exist_ok=False)
    bundle = out / 'bundle.tar.gz'
    with bundle.open('xb') as stream:
        result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', 'a800',
            'tar -czf - -C ' + ROOT + '/runs ' + args.run_name], stdout=stream, stderr=subprocess.PIPE, timeout=180)
    if result.returncode:
        (out / 'transport_error.txt').write_bytes(result.stderr)
        raise RuntimeError('transport failed; partial archive retained')
    need(bundle.stat().st_size <= 1_000_000_000, 'compressed archive exceeds bound')
    with tarfile.open(bundle, 'r:gz') as archive:
        members = {}
        for item in archive.getmembers():
            name = item.name.rstrip('/')
            if item.isdir() and name == args.run_name:
                continue
            parts = name.split('/')
            need(item.isfile() and len(parts) == 2 and parts[0] == args.run_name
                 and re.fullmatch(r'[A-Za-z0-9_.-]+', parts[1]) is not None
                 and parts[1] not in members and item.size <= 150_000_000, 'unsafe archive member')
            members[parts[1]] = item
        need(len(members) <= 2000 and sum(item.size for item in members.values()) <= 1_500_000_000,
             'archive inventory exceeds bound')
        seal_name = SEALS[args.kind]
        need(seal_name in members and 'summary.json' in members, 'missing completion metadata')
        raw = archive.extractfile(members[seal_name]).read()
        need(hashlib.sha256(raw).hexdigest() == args.seal_sha256, 'seal differs from external expected SHA')
        seal = json.loads(raw)
        summary = json.loads(archive.extractfile(members['summary.json']).read())
        need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed'
             and summary.get('status') == 'completed' and summary.get('completed') is True
             and summary.get('regis') == args.regis, 'stage completion or registration differs')
        if args.kind == 'evaluation':
            need(seal.get('regis') == args.regis and seal.get('stage') == 'regis{}_full_inference_rng2'.format(args.regis),
                 'evaluation registration differs')
        else:
            need(seal['inputs'].get('regis') == args.regis, 'sealed source registration differs')
        files = seal['files']
        mutable = {seal_name, 'summary.json'}
        if args.kind != 'evaluation':
            mutable.update(('run.json', 'progress.json'))
        need(set(members) == set(files) | mutable, 'unexpected completed stage inventory')
        key = {'support': 'support_seal_sha256', 'select': 'selection_seal_sha256',
               'prediction': 'prediction_seal_sha256', 'evaluation': 'evaluation_seal_sha256'}[args.kind]
        need(summary.get(key) == args.seal_sha256, 'summary seal pointer differs')
        target = out / 'artifacts'
        target.mkdir(exist_ok=False)
        for name in sorted(members):
            data = archive.extractfile(members[name]).read()
            if name in files:
                need(hashlib.sha256(data).hexdigest() == files[name], 'sealed member SHA differs: ' + name)
            with (target / name).open('xb') as stream:
                stream.write(data)
    info = dict(regis=args.regis, kind=args.kind, run_name=args.run_name, seal_sha256=args.seal_sha256,
                sealed_member_count=len(files), all_members_sha256_verified=True,
                query_labels_read_by_download=False, model_forward_executed_by_download=False,
                fit_count_by_download=0, full_probability_reconstruction_performed=False)
    with (out / 'download.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(info, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps(info, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
