"""Verify a downloaded training bundle by its registry and per-run SHA256s."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath


def canonical(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text(encoding='utf-8'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--folder', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    root = Path(args.folder).resolve()
    summary, registry, progress, status = [read(root/name) for name in
        ('training_summary.json', 'models.json', 'progress.json', 'status.json')]
    for value, field in [(summary, 'summary_sha256'), (registry, 'manifest_sha256')]:
        assert value[field] == canonical({k: v for k, v in value.items() if k != field})
    assert summary['status'] == registry['status'] == progress['status'] == 'complete'
    assert status['status'] == 'completed' and status['returncode'] == 0
    assert all(summary['checks'].values())
    assert summary['models_file_sha256'] == file_hash(root/'models.json')
    assert summary['models_manifest_sha256'] == registry['manifest_sha256']
    models = {r['id']: r for r in registry['models']}
    runs = {r['id']: r for r in summary['runs']}
    assert len(models) == len(runs) == summary['total'] == summary['completed'] == progress['total'] == progress['completed']
    assert set(models) == set(runs)
    wanted = set()
    bytes_total = 0
    for mid, row in models.items():
        checkpoint = root / PurePosixPath(row['checkpoint']).name
        assert checkpoint.name == 'head_' + mid + '.pth'
        assert file_hash(checkpoint) == row['checkpoint_sha256'] == runs[mid]['checkpoint_sha256']
        result_path = root / runs[mid]['result']
        assert result_path.name == 'result_' + mid + '.json' and result_path.parent == root
        result = read(result_path)
        assert result['result_sha256'] == canonical({k: v for k, v in result.items() if k != 'result_sha256'})
        assert result['result_sha256'] == runs[mid]['result_sha256']
        assert result['checkpoint_sha256'] == row['checkpoint_sha256']
        assert all(runs[mid]['checks'].values()) and row['steps'] == 180 * row['shot']
        wanted.update((checkpoint.name, result_path.name))
        bytes_total += checkpoint.stat().st_size + result_path.stat().st_size
    assert {p.name for p in root.glob('head_*.pth')} | {p.name for p in root.glob('result_*.json')} == wanted
    report = dict(schema='cross_domain_downloaded_training_v1', passed=True,
        models=len(models), checkpoints_and_results=len(wanted), payload_bytes=bytes_total,
        summary_file_sha256=file_hash(root/'training_summary.json'), registry_file_sha256=file_hash(root/'models.json'),
        summary_sha256=summary['summary_sha256'], registry_manifest_sha256=registry['manifest_sha256'],
        stage_wall_seconds=status['elapsed_seconds'], optimizer_steps=progress['completed_steps'],
        scope='Downloaded bytes and JSON integrity only; full tensor/sampling audit runs independently on server.')
    report['report_sha256'] = canonical(report)
    with Path(args.out).open('x', encoding='utf-8') as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    print(json.dumps(report, ensure_ascii=False))


if __name__ == '__main__':
    main()
