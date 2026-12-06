#!/usr/bin/env python3
"""Fetch the ten fixed V2 cost runs and verify each completed seal locally."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_score_cost_v2_20261108'
DEST = Path(__file__).resolve().parent.parent / '实验记录' / '20261108_score_cost_v2'
ARMS = ('source_probability', 'source_with_features', 'linear', 'random_linear', 'random_relu')
ORDER = [(1, arm) for arm in ARMS] + [(2, arm) for arm in reversed(ARMS)]


def main():
    if DEST.exists():
        raise ValueError('fresh cost archive directory required')
    DEST.mkdir(parents=True, exist_ok=False)
    names = ['cost_v2_round{}_{}_attempt1'.format(round_no, arm) for round_no, arm in ORDER]
    command = 'tar -czf - -C ' + ROOT + '/runs ' + ' '.join(names)
    bundle = DEST / 'bundle.tar.gz'
    with bundle.open('xb') as stream:
        result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', 'a800', command],
                                stdout=stream, stderr=subprocess.PIPE, timeout=120)
    if result.returncode:
        (DEST / 'transport_error.txt').write_bytes(result.stderr)
        raise RuntimeError('cost artifact transport failed')
    with tarfile.open(bundle, 'r:gz') as archive:
        members = {}
        for member in archive.getmembers():
            path = member.name.rstrip('/')
            if member.isdir() and path in names:
                continue
            parts = path.split('/')
            if (not member.isfile() or len(parts) != 2 or parts[0] not in names
                    or not re.fullmatch(r'[A-Za-z0-9_.-]+', parts[1]) or path in members or member.size > 10_000_000):
                raise ValueError('unsafe cost artifact member')
            members[path] = member
        if sum(x.size for x in members.values()) > 200_000_000:
            raise ValueError('cost artifact size exceeds bound')
        extracted = DEST / 'runs'
        extracted.mkdir(exist_ok=False)
        verified = {}
        for round_no, arm in ORDER:
            name = 'cost_v2_round{}_{}_attempt1'.format(round_no, arm)
            prefix = name + '/'
            raw_seal = archive.extractfile(members[prefix + 'cost_seal.json']).read()
            raw_summary = archive.extractfile(members[prefix + 'summary.json']).read()
            seal, summary = json.loads(raw_seal), json.loads(raw_summary)
            digest = hashlib.sha256(raw_seal).hexdigest()
            if not (seal.get('status') == 'sealed' and seal.get('round') == round_no and seal.get('arm') == arm
                    and summary.get('completed') is True and summary.get('engineering_passed') is True
                    and summary.get('query_labels_read') is False and summary.get('cost_seal_sha256') == digest):
                raise ValueError('cost completion or seal mismatch: ' + name)
            inventory = {path[len(prefix):] for path in members if path.startswith(prefix)}
            if inventory != set(seal['files']) | {'cost_seal.json', 'summary.json', 'run.json', 'progress.json'}:
                raise ValueError('cost member inventory mismatch: ' + name)
            target = extracted / name
            target.mkdir(exist_ok=False)
            for member in inventory:
                data = archive.extractfile(members[prefix + member]).read()
                if member in seal['files'] and hashlib.sha256(data).hexdigest() != seal['files'][member]:
                    raise ValueError('cost artifact SHA mismatch: ' + prefix + member)
                (target / member).write_bytes(data)
            verified[name] = dict(seal_sha256=digest, sealed_member_count=len(seal['files']),
                                  elapsed_seconds=summary['elapsed_seconds'])
    info = dict(runs=verified, completed_run_count=len(verified), query_gt_read=False,
                same_protocol_only=True, v1_failed_cost_excluded=True)
    (DEST / 'download.json').write_text(json.dumps(info, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(info, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
