"""Print bounded integration/experiment evidence without large per-fragment arrays."""
from __future__ import annotations
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('path')
    args = parser.parse_args()
    value = json.loads(Path(args.path).read_text(encoding='utf-8'))
    if 'gate_pass' in value:
        expected = value.get('report_sha256')
        other = {k: v for k, v in value.items() if k != 'report_sha256'}
        actual = hashlib.sha256(json.dumps(other, sort_keys=True, ensure_ascii=False,
                                           separators=(',', ':')).encode()).hexdigest()
        summary = {k: value.get(k) for k in ('gate_pass', 'real_official_preparation_verified',
                   'query_gt_loaded', 'head_one_step', 'gpu_memory', 'aggregation', 'error')}
        summary.update(report_hash_valid=expected == actual, checks=len(value.get('checks', {})),
            failed_checks=[k for k, v in value.get('checks', {}).items() if v is not True],
            elapsed_seconds=value.get('finished_unix', 0)-value.get('started_unix', 0),
            query_fragments=value.get('query_preparation', {}).get('fragment_count'),
            support_parts=value.get('live_fragments', {}).get('support', {}).get('parts'))
    else:
        summary = value
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
