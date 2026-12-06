#!/usr/bin/env python3
"""Archive the failed cost run using hashes from a separate read-only inspection."""
import argparse
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile

ROOT = '/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_feature_preprocess_cost_20261108/runs'
NAME = 'cost_round2_raw_attempt1'


def need(value, message):
    if not value:
        raise ValueError(message)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inspection-json', type=Path, required=True)
    parser.add_argument('--out-dir', type=Path, required=True)
    args = parser.parse_args()
    inspection_raw = args.inspection_json.read_bytes()
    capture = json.loads(inspection_raw)
    need(capture.get('returncode') == 0, 'successful independent inspection required')
    inspected = json.loads(capture['stdout'])
    need(inspected.get('status') == 'failed_cost_inspected' and inspected.get('run_name') == NAME
         and inspected.get('cost_seal_present') is False and inspected.get('query_labels_read') is False,
         'failed owned run inspection required')
    expected = inspected['files']
    need(set(expected) == {'input_identity.json', 'progress.json', 'predictions_scene0552_01.npz',
                          'failure_cost.json', 'summary.json', 'run.json'}, 'unexpected failure inventory')
    need(all(re.fullmatch(r'[0-9a-f]{64}', x.get('sha256', '')) and type(x.get('bytes')) is int
             and 0 <= x['bytes'] <= 50_000_000 for x in expected.values()), 'invalid independent file inventory')
    out = args.out_dir.absolute()
    need(not out.exists(), 'fresh failure archive required')
    out.mkdir(parents=True, exist_ok=False)
    bundle = out / 'bundle.tar.gz'
    with bundle.open('xb') as stream:
        result = subprocess.run(['ssh', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', 'a800',
                                 'tar -czf - -C ' + ROOT + ' ' + NAME], stdout=stream,
                                stderr=subprocess.PIPE, timeout=60)
    if result.returncode:
        (out / 'transport_error.txt').write_bytes(result.stderr)
        raise RuntimeError('failure transport failed; partial output preserved')
    need(bundle.stat().st_size < 50_000_000, 'failure archive exceeds bound')
    with tarfile.open(bundle, 'r:gz') as archive:
        members = {}
        for item in archive.getmembers():
            name = item.name.rstrip('/')
            if item.isdir() and name == NAME:
                continue
            parts = name.split('/')
            need(item.isfile() and len(parts) == 2 and parts[0] == NAME and parts[1] in expected
                 and parts[1] not in members and item.size == expected[parts[1]]['bytes'], 'unsafe failure member')
            members[parts[1]] = item
        need(set(members) == set(expected), 'failure archive differs from inspected inventory')
        target = out / 'artifacts'
        target.mkdir(exist_ok=False)
        for name, member in members.items():
            data = archive.extractfile(member).read()
            need(hashlib.sha256(data).hexdigest() == expected[name]['sha256'], 'failure member changed: ' + name)
            with (target / name).open('xb') as stream:
                stream.write(data)
    info = dict(run_name=NAME, artifact_member_count=len(expected), inspection_sha256=hashlib.sha256(inspection_raw).hexdigest(),
                all_members_match_independent_inspection=True, cost_seal_present=False, valid_cost_result=False,
                prediction_mismatch_count=inspected['prediction_mismatch_count'], query_labels_read=False,
                new_forward_executed=False, restart_performed=False)
    with (out / 'download.json').open('x', encoding='utf-8', newline='\n') as stream:
        json.dump(info, stream, ensure_ascii=False, indent=2)
        stream.write('\n')
    print(json.dumps(info, ensure_ascii=False))


if __name__ == '__main__':
    main()
