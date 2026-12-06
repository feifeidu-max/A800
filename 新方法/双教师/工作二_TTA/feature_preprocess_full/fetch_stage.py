#!/usr/bin/env python3
"""Fetch one completed full-validation stage with an external expected seal."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_feature_preprocess_full_20261108'
SEALS = {'prediction': 'prediction_seal.json', 'evaluation': 'evaluation_seal.json'}


def need(value, message):
    if not value:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind', required=True, choices=tuple(SEALS))
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--seal-sha256', required=True)
    parser.add_argument('--out-dir', required=True)
    args = parser.parse_args()
    pattern = r'(?:smoke|full)_seed2026110[67]_attempt[1-9][0-9]*' if args.kind == 'prediction' else r'evaluate(?:_seed20261106)?_attempt[1-9][0-9]*'
    need(re.fullmatch(pattern, args.run_name), 'unexpected run name')
    need(re.fullmatch(r'[0-9a-f]{64}', args.seal_sha256), 'external expected seal SHA required')
    out = Path(args.out_dir).absolute()
    need(not out.exists(), 'fresh archive output required')
    out.mkdir(parents=True, exist_ok=False)
    bundle = out / 'bundle.tar.gz'
    with bundle.open('xb') as stream:
        result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', 'a800',
                                 'tar -czf - -C ' + ROOT + '/runs ' + args.run_name],
                                stdout=stream, stderr=subprocess.PIPE, timeout=180)
    if result.returncode:
        (out / 'transport_error.txt').write_bytes(result.stderr)
        raise RuntimeError('transport failed; partial output retained')
    need(bundle.stat().st_size <= 1_000_000_000, 'compressed archive exceeds bound')
    with tarfile.open(bundle, 'r:gz') as archive:
        members = {}
        for item in archive.getmembers():
            name = item.name.rstrip('/')
            if item.isdir() and name == args.run_name:
                continue
            parts = name.split('/')
            need(item.isfile() and len(parts) == 2 and parts[0] == args.run_name
                 and re.fullmatch(r'[A-Za-z0-9_.-]+', parts[1]) and parts[1] not in members
                 and item.size <= 150_000_000, 'unsafe archive member')
            members[parts[1]] = item
        need(len(members) <= 2000 and sum(item.size for item in members.values()) <= 1_500_000_000,
             'archive inventory exceeds bound')
        seal_name = SEALS[args.kind]
        need(seal_name in members and 'summary.json' in members, 'completion files missing')
        raw = archive.extractfile(members[seal_name]).read()
        need(hashlib.sha256(raw).hexdigest() == args.seal_sha256, 'external seal differs')
        seal = json.loads(raw)
        summary = json.loads(archive.extractfile(members['summary.json']).read())
        need(seal.get('schema_version') == 1 and seal.get('status') == 'sealed'
             and summary.get('status') == 'completed' and summary.get('completed') is True
             and summary.get('engineering_passed') is True
             and summary.get(seal_name.replace('.json', '_sha256')) == args.seal_sha256,
             'completion or seal pointer differs')
        if args.kind == 'prediction':
            need(seal.get('query_labels_read') is False and seal.get('evaluation_performed') is False
                 and summary.get('fit_count') == summary.get('temperature_fit_count') == 0
                 and summary.get('source_model_forward_executed') is True, 'prediction execution identity')
        else:
            need(seal.get('stage') == 'feature_preprocess_full_inference_rng2', 'evaluation identity')
        files = seal['files']
        need(set(files) <= set(members) and set(members) <= set(files) | {seal_name, 'summary.json', 'run.json', 'progress.json'},
             'unexpected archive inventory')
        target = out / 'artifacts'
        target.mkdir(exist_ok=False)
        for name in sorted(members):
            data = archive.extractfile(members[name]).read()
            if name in files:
                need(hashlib.sha256(data).hexdigest() == files[name], 'member SHA differs: ' + name)
            with (target / name).open('xb') as stream:
                stream.write(data)
    info = dict(kind=args.kind, run_name=args.run_name, seal_sha256=args.seal_sha256,
                sealed_member_count=len(files), all_members_sha256_verified=True,
                query_labels_read_by_download=False, model_forward_executed_by_download=False,
                full_probability_reconstruction_performed=False)
    with (out / 'download.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(info, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps(info, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
