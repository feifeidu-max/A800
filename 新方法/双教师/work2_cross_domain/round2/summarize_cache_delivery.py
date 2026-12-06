"""Verify downloaded cache metadata against remote audit and summarize costs."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--archive', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    root = Path(args.archive).resolve()
    audit_path = root / 'audits/trial_cache_delivery_v1.json'
    expected = {
        audit_path: 'aff89a29889ee3d9cc95a69bb51735a8f875f67cde3664cd5340b33b940fb996',
        root/'cache/status.json': '06c3b439852cd432c401973aec680b3497b21ec30fc9ad4e101b5cfde2d6a4c6',
        root/'cache/progress.json': '12636c1bf173281db09d445fcaaaa94dcba2f00d7d115a9e4107673d5a2fd088',
    }
    read = lambda p: json.loads(p.read_text(encoding='utf-8'))
    audit = read(audit_path)
    assert audit['status'] == 'passed' and all(c['status'] == 'passed' for c in audit['checks'])
    for row in audit['trials']:
        expected[root/'cache'/row['experiment']/'manifest.json'] = row['manifest_file_sha256']
    for path, sha in expected.items():
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha, str(path)
    status = read(root/'cache/status.json')
    progress = read(root/'cache/progress.json')
    assert status['status'] == 'completed' and status['returncode'] == 0
    assert progress['status'] == 'complete' and progress['completed_unique_pairs'] == 496
    unique, new, rows = {}, {}, []
    for trial in audit['trials']:
        directory = root/'cache'/trial['experiment']
        manifest = read(directory/'manifest.json')
        assert manifest['status'] == 'complete' and digest(manifest['identity']) == manifest['cache_identity_sha256']
        assert manifest['source_frozen_before'] == manifest['source_frozen_after']
        entries = manifest['entries']
        assert len(entries) == trial['entries']
        for entry in entries:
            key = (entry['entry_id'], entry['raw_class_id'])
            if key in unique:
                assert unique[key]['entry_sha256'] == entry['entry_sha256']
            unique[key] = entry
            if 'reused_from' not in entry:
                assert key not in new
                new[key] = entry
        rows.append(dict(experiment=trial['experiment'], entries=len(entries),
            parent_scenes=len({e['parent_scene'] for e in entries}),
            reused_entries=sum('reused_from' in e for e in entries),
            cached_positive_points=sum(e['statistics']['budget']['cached_positive_points'] for e in entries),
            cached_unlabelled_points=sum(e['statistics']['budget']['cached_unlabelled_points'] for e in entries),
            manifest_file_sha256=trial['manifest_file_sha256']))
    assert len(unique) == 496 and len(new) == 406 and sum(r['entries'] for r in rows) == 540
    report = dict(schema='round2_cache_download_verification_v1', passed=True,
        remote_file_sha256_matches=len(expected), verified_files={str(p): sha for p, sha in expected.items()},
        checks_passed=len(audit['checks']), registered_entries=540, unique_pairs=496,
        existing_pairs=90, newly_extracted_pairs=406, reuse_edges=134,
        stage_wall_seconds=status['elapsed_seconds'],
        new_entry_extraction_seconds=sum(e['statistics']['elapsed_seconds'] for e in new.values()),
        new_fragment_forwards=sum(e['statistics']['fragment_count'] for e in new.values()),
        trials=rows,
        scope=['Only downloaded metadata was rechecked locally; all NPZ payloads were audited on server.',
               'Expansion wall time includes copy and validation; excludes original 90-entry cache construction.',
               'Per-entry time is summed only for 406 new extraction roots; copied historical statistics are not double counted.'])
    report['report_sha256'] = digest(report)
    with Path(args.out).open('x', encoding='utf-8') as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps({k: report[k] for k in ('passed', 'remote_file_sha256_matches', 'checks_passed',
        'registered_entries', 'unique_pairs', 'newly_extracted_pairs', 'stage_wall_seconds',
        'new_entry_extraction_seconds', 'new_fragment_forwards')}, ensure_ascii=False))


if __name__ == '__main__':
    main()
