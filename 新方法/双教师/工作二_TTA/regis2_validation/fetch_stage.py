#!/usr/bin/env python3
"""Archive one completed registration-two stage, rooted in an explicit seal hash."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_regis2_validation_20261108'
SEALS = {'support': 'support_seal.json', 'select': 'selection_seal.json',
         'prediction': 'prediction_seal.json', 'evaluation': 'evaluation_seal.json'}


def require(value, message):
    if not value:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--kind', choices=tuple(SEALS), required=True)
    parser.add_argument('--run-name', required=True)
    parser.add_argument('--seal-sha256', required=True)
    parser.add_argument('--out-dir', required=True)
    args = parser.parse_args()
    require(re.fullmatch(r'[A-Za-z0-9_-]+', args.run_name) is not None, 'invalid fixed run name')
    require(re.fullmatch(r'[0-9a-f]{64}', args.seal_sha256) is not None, 'explicit expected SHA required')
    out = Path(args.out_dir).absolute()
    require(not out.exists(), 'fresh archive directory required')
    out.mkdir(parents=True, exist_ok=False)
    bundle = out / 'bundle.tar.gz'
    command = 'tar -czf - -C ' + ROOT + '/runs ' + args.run_name
    with bundle.open('xb') as stream:
        result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', 'a800', command],
                                stdout=stream, stderr=subprocess.PIPE, timeout=180)
    if result.returncode:
        (out / 'transport_error.txt').write_bytes(result.stderr)
        raise RuntimeError('artifact transport failed; partial archive retained')
    require(bundle.stat().st_size <= 1_000_000_000, 'compressed archive exceeds bound')
    with tarfile.open(bundle, 'r:gz') as archive:
        members = {}
        for member in archive.getmembers():
            name = member.name.rstrip('/')
            if member.isdir() and name == args.run_name:
                continue
            parts = name.split('/')
            require(member.isfile() and len(parts) == 2 and parts[0] == args.run_name
                    and re.fullmatch(r'[A-Za-z0-9_.-]+', parts[1]) is not None
                    and parts[1] not in members and member.size <= 150_000_000,
                    'unsafe artifact member')
            members[parts[1]] = member
        require(len(members) <= 2000 and sum(member.size for member in members.values()) <= 1_500_000_000,
                'archive inventory exceeds bound')
        seal_name = SEALS[args.kind]
        require(seal_name in members and 'summary.json' in members, 'completed stage inventory missing')
        raw_seal = archive.extractfile(members[seal_name]).read()
        require(hashlib.sha256(raw_seal).hexdigest() == args.seal_sha256, 'stage seal differs from explicit binding')
        seal = json.loads(raw_seal)
        summary = json.loads(archive.extractfile(members['summary.json']).read())
        require(seal.get('status') == 'sealed' and seal.get('schema_version') == 1
                and summary.get('completed') is True and summary.get('status') == 'completed', 'stage did not complete')
        sealed = seal.get('files')
        require(isinstance(sealed, dict) and sealed and all(name in members for name in sealed), 'sealed files missing')
        mutable = {seal_name, 'summary.json'}
        if args.kind != 'evaluation':
            mutable.update(('run.json', 'progress.json'))
        require(set(members) == set(sealed) | mutable,
                'unexpected completed artifact inventory')
        require(all(re.fullmatch(r'[0-9a-f]{64}', digest) is not None for digest in sealed.values()), 'invalid member SHA')
        key = dict(support='support_seal_sha256', select='selection_seal_sha256',
                   prediction='prediction_seal_sha256', evaluation='evaluation_seal_sha256')[args.kind]
        require(summary.get(key) == args.seal_sha256, 'summary does not point to expected stage seal')
        target = out / 'artifacts'
        target.mkdir(exist_ok=False)
        for name in sorted(members):
            data = archive.extractfile(members[name]).read()
            if name in sealed:
                require(hashlib.sha256(data).hexdigest() == sealed[name], 'artifact SHA mismatch: ' + name)
            with (target / name).open('xb') as stream:
                stream.write(data)
    info = dict(run_name=args.run_name, kind=args.kind, seal_sha256=args.seal_sha256,
                sealed_member_count=len(sealed), all_members_sha256_verified=True,
                query_labels_read=False, model_forward_executed=False, fit_count=0,
                full_probability_reconstruction_performed=False)
    with (out / 'download.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(info, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps(info, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
