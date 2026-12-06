#!/usr/bin/env python
"""Validate local archives without extracting or executing any archive member."""
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import tarfile


def file_sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--decision-archive', required=True)
    parser.add_argument('--development-archive', required=True)
    parser.add_argument('--out', required=True)
    args = parser.parse_args()
    out = Path(args.out)
    if out.exists():
        raise FileExistsError(str(out))
    all_hashes, loaded, inventory = {}, {}, []
    for path in (Path(args.decision_archive), Path(args.development_archive)):
        count = 0
        with tarfile.open(path, 'r|gz') as archive:
            for member in archive:
                p = PurePosixPath(member.name)
                assert not p.is_absolute() and '..' not in p.parts
                if member.isdir():
                    continue
                assert member.isfile(), 'Unexpected special archive entry'
                assert member.name not in all_hashes, 'Duplicate member'
                data = archive.extractfile(member).read()
                all_hashes[member.name] = hashlib.sha256(data).hexdigest()
                if member.name.endswith('.json'):
                    loaded[member.name] = json.loads(data)
                count += 1
        inventory.append(dict(path=path.name, bytes=path.stat().st_size, sha256=file_sha(path), files=count))
    summary = loaded['selection/summary.json']
    run = loaded['dev/run.json']
    audit = loaded['execution_audit.json']
    bank = loaded['bank/manifest.json']
    assert audit['status'] == 'passed' and all(audit['checks'].values())
    assert summary['decision'] == 'stop_no_eligible_candidate'
    assert not summary['unlock_locked_validation'] and 'selection/frozen.json' not in all_hashes
    for path, value in summary['prediction_sha256'].items():
        assert all_hashes['selection/' + path] == value, path
    for kind in ('control', 'coverage', 'legacy'):
        assert all_hashes['bank/' + kind + '_memory.npz'] == bank[kind + '_memory_sha256']
    omitted = []
    verified_cache_files = 0
    for scene, value in run['scene_commit_sha256'].items():
        prefix = 'dev/scenes/' + scene + '/'
        assert all_hashes[prefix + 'commit.json'] == value
        commit = loaded[prefix + 'commit.json']
        for path, digest in commit['files'].items():
            member = prefix + path
            if path == 'query.npz':
                assert member not in all_hashes
                omitted.append(dict(path=member, sha256=digest, location='remote source retained'))
            else:
                assert all_hashes[member] == digest
                verified_cache_files += 1
        for path, digest in commit['evaluator_files'].items():
            assert all_hashes['dev/' + path] == digest
            verified_cache_files += 1
    result = dict(status='passed', archives=inventory, total_files=len(all_hashes),
                  verified_decision_predictions=len(summary['prediction_sha256']),
                  verified_dev_files_excluding_large_query=verified_cache_files,
                  all_three_bank_hashes=True, stop_without_freeze=True,
                  omitted_large_query_files=omitted, extracted_or_executed=False,
                  selection_summary_sha256=all_hashes['selection/summary.json'],
                  remote_complete_query_root='/duqifei/duqifei/fewshot/HOP3D/dual_teacher_v4/work2_selective_20261106/runs/dev/scenes')
    out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({k: v for k, v in result.items() if k != 'omitted_large_query_files'}, indent=2))


if __name__ == '__main__':
    main()
